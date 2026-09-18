"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-19 15:46:06
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-24 13:39:37
FilePath: /code/projects/robot_learning/robot_learning/policy/transporter_net/non_equi_transporter.py
Description:
"""

import time
import numpy as np
import torch
from policy_learning.transporter_net.non_equi_transport import Transport
from policy_learning.transporter_net.utils import utils
from policy_learning.transporter_net.non_equi_attention import Attention
# from robot_common.utils.fused_heightmap import get_fused_heightmap

import os
import sys

file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)
sys.path.append("..")


def pose_to_matrix(pose):
    """Convert a 6D pose [x, y, z, roll, pitch, yaw] to a 4x4 transformation matrix"""
    x, y, z, roll, pitch, yaw = pose[:6]

    # Create rotation matrix from Euler angles
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
    )

    Ry = np.array(
        [
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)],
        ]
    )

    Rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )

    # Combine rotations
    R = np.dot(Rz, np.dot(Ry, Rx))

    # Create transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]

    return T


class TransporterAgent:
    """Agent that uses Transporter Networks."""

    def __init__(
        self,
        name,
        task,
        root_dir,
        device=1,
        n_rotations=36,
        load=False,
        dataset_stats=None,
    ):
        self.name = name
        self.task = task
        self.total_steps = 0
        self.crop_size = 64
        self.n_rotations = n_rotations
        self.pix_size = 0.001083

        self.in_shape = (400, 240, 6)
        self.models_dir = os.path.join(root_dir, self.name)
        print("models_dir", self.models_dir)
        self.bounds = np.array([[0.240, 0.500], [-0.205, 0.228], [0.0, 0.5]])

        if device == 1:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device("cpu")

        self.device = device

        # Store dataset statistics
        self.dataset_stats = dataset_stats

        # Create custom preprocess function based on dataset statistics
        if dataset_stats is not None:
            print("Using custom dataset statistics for preprocessing:")
            print(
                f"Color - Mean: {dataset_stats['color_mean']:.8f}, Std: {dataset_stats['color_std']:.8f}"
            )
            print(
                f"Depth - Mean: {dataset_stats['depth_mean']:.8f}, Std: {dataset_stats['depth_std']:.8f}"
            )

            # Create a custom preprocess function with dataset statistics
            def custom_preprocess(img):
                return utils.preprocess_with_stats(img, dataset_stats)

            preprocess_func = custom_preprocess
        else:
            print("Using default simulation statistics for preprocessing")
            preprocess_func = utils.preprocess

        self.attention = Attention(
            in_shape=self.in_shape,
            n_rotations=self.n_rotations,
            preprocess=preprocess_func,
            device=self.device,
        )

        self.transport = Transport(
            in_shape=self.in_shape,
            n_rotations=self.n_rotations,
            crop_size=self.crop_size,
            preprocess=preprocess_func,
            device=self.device,
        )

        if load:
            self.load(load)
            self.total_steps = load

    def get_sample_from_real(self, dataset, augment=False):
        """
        Get a sample from real data.
        Args:
            dataset: a ravens.Dataset
            augment: if True, perform data augmentation.
        Returns:
            img, p0, p0_theta, p1, p1_theta
        """
        (obs, act, _, _) = dataset.sample()
        cmap = obs["color"]
        hmap = obs["depth"]
        hmap = (hmap / 255.0) * (self.bounds[2, 1] - self.bounds[2, 0]) + self.bounds[
            2, 0
        ]
        img = np.concatenate(
            (cmap, hmap[Ellipsis, None], hmap[Ellipsis, None], hmap[Ellipsis, None]),
            axis=2,
        )
        # print('img',img.shape)
        # Get training labels from data sample.
        p0_xyz, p0_euler = act["pose0"]
        p1_xyz, p1_euler = act["pose1"]
        p0_xyz = np.array(p0_xyz) / 1000
        p1_xyz = np.array(p1_xyz) / 1000
        # p0 theta is the global angle
        p0 = utils.xyz_to_pix(p0_xyz, self.bounds, self.pix_size)
        p0_theta = np.float32(p0_euler[2])
        p0_theta = (2 * np.pi + p0_theta) % (2 * np.pi)

        # p1 theta is the difference (no change during transform)
        p1 = utils.xyz_to_pix(p1_xyz, self.bounds, self.pix_size)
        p1_theta = np.float32(p1_euler[2])
        p1_theta = (2 * np.pi + p1_theta) % (2 * np.pi)

        # Data augmentation.
        if augment:
            img, _, (p0, p1), (theta, trans, pivot) = utils.perturb(img, [p0, p1])
            p0_theta = p0_theta - theta
        # print('input',img.shape)
        # print('label,p0,p0_theta,p1,p1_theta',p0, p0_theta, p1, p1_theta)
        return img, p0, p0_theta, p1, p1_theta

    def train(self, dataset, writer=None):
        """Train on a dataset sample for 1 iteration.

        Args:
          dataset: a ravens.Dataset.
          writer: a TF summary writer (for tensorboard).
        """
        time_0 = time.time()
        # img, p0, p0_theta, p1, p1_theta = self.get_sample(dataset)
        img, p0, p0_theta, p1, p1_theta = self.get_sample_from_real(dataset)
        # print("p0", p0)
        # print("p0_theta", p0_theta)
        # print("p1", p1)
        # print("p1_theta", p1_theta)
        # Get training losses.
        step = self.total_steps + 1
        loss0 = self.attention.train(img, p0, p0_theta)
        loss1 = self.transport.train(img, p0, p1, p1_theta)
        # # TODO by Haojie, ADD THE WRITER
        # if writer != None:
        #     with writer.as_default():
        #         sc = tf.summary.scalar
        #         sc('train_loss/attention', loss0, step)
        #         sc('train_loss/transport', loss1, step)
        time_0 = time.time() - time_0
        print(f"Train Iter: {step} Loss: {loss0:.4f} {loss1:.8f} time: {time_0:.4f}")
        self.total_steps = step
        torch.cuda.empty_cache()

    def validate(self, dataset, writer=None):  # pylint: disable=unused-argument
        """Test on a validation dataset for 10 iterations."""
        print("Skipping validation.")
        # tf.keras.backend.set_learning_phase(0)
        # n_iter = 10
        # loss0, loss1 = 0, 0
        # for i in range(n_iter):
        #   img, p0, p0_theta, p1, p1_theta = self.get_sample(dataset, False)

        #   # Get validation losses. Do not backpropagate.
        #   loss0 += self.attention.train(img, p0, p0_theta, backprop=False)
        #   if isinstance(self.transport, Attention):
        #     loss1 += self.transport.train(img, p1, p1_theta, backprop=False)
        #   else:
        #     loss1 += self.transport.train(img, p0, p1, p1_theta, backprop=False)
        # loss0 /= n_iter
        # loss1 /= n_iter
        # with writer.as_default():
        #   sc = tf.summary.scalar
        #   sc('test_loss/attention', loss0, self.total_steps)
        #   sc('test_loss/transport', loss1, self.total_steps)
        # print(f'Validation Loss: {loss0:.4f} {loss1:.4f}')

    def act(self, cmap, hmap, info=None, goal=None):  # pylint: disable=unused-argument
        """Run inference and return best action given visual observations."""
        # Get concatenated image
        print("cmap", cmap.shape)
        print("hmap", hmap.shape)
        img = np.concatenate(
            (cmap, hmap[..., None], hmap[..., None], hmap[..., None]), axis=2
        )  # [400, 240, 6]
        print("img", img.shape)

        # Attention model forward pass.
        pick_conf = self.attention.forward(img, train=False)
        print("pick_conf", pick_conf.shape)

        argmax = np.argmax(pick_conf)
        print("argmax", argmax)
        argmax = np.unravel_index(argmax, shape=pick_conf.shape)
        print("argmax", argmax)
        p0_pix = argmax[:2]
        p0_theta = argmax[2] * (2 * np.pi / self.n_rotations)
        print("n_rotations", self.n_rotations)
        print("pick theta index", p0_pix)
        print("pick location", p0_pix, p0_theta)
        # Transport model forward pass.
        place_conf = self.transport.forward(img, p0_pix, train=False)
        argmax = np.argmax(place_conf)
        argmax = np.unravel_index(argmax, shape=place_conf.shape)
        p1_pix = argmax[:2]
        p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])
        print("place theta index", p1_pix)
        print("place location and theta", p1_pix, p1_theta)

        # Pixels to end effector poses.
        hmap = img[:, :, 3]
        p0_xyz = utils.pix_to_xyz(p0_pix, hmap, self.bounds, self.pix_size)
        print("bounds", self.bounds)
        print("pix_size", self.pix_size)
        p1_xyz = utils.pix_to_xyz(p1_pix, hmap, self.bounds, self.pix_size)
        # Todo change z value for block-insertion
        p0_xyz = list(p0_xyz)
        # p0_xyz[2] = 0.03 + 0.04  # cube is 0.08X0.03 X 0.04
        p0_xyz = tuple(p0_xyz)
        p1_xyz = list(p1_xyz)
        # p1_xyz[2] = 0.03 + 0.04  # cube is 0.08X0.03 X 0.04
        p1_xyz = tuple(p1_xyz)
        p0_euler = (3.1415926, 0, p0_theta)
        p1_euler = (3.1415926, 0, p1_theta)
        return {
            "pose0": (np.asarray(p0_xyz), np.asarray(p0_euler)),
            "pose1": (np.asarray(p1_xyz), np.asarray(p1_euler)),
        }

    def load(self, n_iter):
        """Load pre-trained models."""
        print(f"Loading pre-trained model at {n_iter} iterations.")
        attention_fname = "attention-ckpt-%d.pt" % n_iter
        transport_fname1 = "transport-ckpt1-%d.pt" % n_iter
        transport_fname2 = "transport-ckpt2-%d.pt" % n_iter
        attention_fname = os.path.join(self.models_dir, attention_fname)
        transport_fname1 = os.path.join(self.models_dir, transport_fname1)
        transport_fname2 = os.path.join(self.models_dir, transport_fname2)
        print(attention_fname)
        print(transport_fname1)
        print(transport_fname2)
        self.attention.load(attention_fname)
        self.transport.load(transport_fname1, transport_fname2)
        self.total_steps = n_iter

    def save(self):
        """Save models."""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
        attention_fname = "attention-ckpt-%d.pt" % self.total_steps
        transport_fname1 = "transport-ckpt1-%d.pt" % self.total_steps
        transport_fname2 = "transport-ckpt2-%d.pt" % self.total_steps
        attention_fname = os.path.join(self.models_dir, attention_fname)
        transport_fname1 = os.path.join(self.models_dir, transport_fname1)
        transport_fname2 = os.path.join(self.models_dir, transport_fname2)
        self.attention.save(attention_fname)
        self.transport.save(transport_fname1, transport_fname2)
        print("save the snapshot to {}".format(self.models_dir))
