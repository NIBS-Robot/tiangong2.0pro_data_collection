"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-26 10:56:21
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-26 11:02:56
FilePath: /code/projects/robot_learning/robot_learning/policy/transporter_net/utils/evl.py
Description:
"""

import os
import numpy as np
from robot_learning.dataset.transporter_net_dataset import Dataset
import argparse
import torch
import torch.backends.cudnn as cudnn
from policy_learning.transporter_net.utils import utils
from policy_learning.transporter_net.utils.dataset_stats import load_stats
from policy_learning.transporter_net.equivariant_transporter import (
    TransporterAgent as equ_agent,
)
from policy_learning.transporter_net.non_equi_transporter import (
    TransporterAgent as non_equi_agent,
)
import cv2
import math

parser = argparse.ArgumentParser(description="ravens_test")
parser.add_argument("--root_dir", type=str, default=".")
parser.add_argument("--data_dir", type=str, default=".")
parser.add_argument("--model_dir", type=str, default=".")
parser.add_argument("--assets_root", type=str, default="./raven/assets")
parser.add_argument("--task", type=str, default="block-insertion")
parser.add_argument("--n_demos", type=int, default=22)  # the demo used for testing
parser.add_argument("--n_episodes", type=int, default=5)  # the demo used for testing
parser.add_argument("--n_steps", type=int, default=50000)  # the train steps per epoch
parser.add_argument("--n_runs", type=int, default=1)
parser.add_argument("--gpu", type=int, default=1)
parser.add_argument("--disp", action="store_true", default=False)
parser.add_argument("--equ", action="store_true", default=False)
parser.add_argument("--lite", action="store_true", default=False)
parser.add_argument("--angle_lite", action="store_true", default=False)
parser.add_argument("--continuous", action="store_true", default=False)
parser.add_argument("--entire", action="store_true", default=False)
parser.add_argument("--femi", action="store_true", default=False)
parser.add_argument("--semi", action="store_true", default=False)
parser.add_argument("--non", action="store_true", default=False)
parser.add_argument("--tail", action="store_true", default=False)
args = parser.parse_args()

"""
python eval.py \
--data_dir /home/qtus/transporter_net_xyz_rpy \
--non \
--n_steps 3000
"""


def main(args):
    # Load test dataset.
    dataset = Dataset(os.path.join(args.data_dir))
    for train_run in range(args.n_runs):
        np.random.seed(train_run + 1)
        torch.set_num_threads(train_run + 1)
        torch.manual_seed(train_run + 1)
        cudnn.benchmark = False
        cudnn.deterministic = True
        dataset_stats = load_stats(
            "/home/qtus/code/projects/robot_learning/robot_learning/script/dataset_stats.npy"
        )
        if args.equ:
            print("equi agent")
            agent = equ_agent(
                name="pick_and_place_equ",
                task="",
                root_dir=args.data_dir,
                dataset_stats=dataset_stats,
            )
        if args.non:
            print("no equivariant agent")
            agent = non_equi_agent(
                name="pick_and_place_non",
                task="",
                root_dir=args.data_dir,
                dataset_stats=dataset_stats,
            )

        n_steps = [args.n_steps]

        for test_step in n_steps:
            agent.load(test_step)
            # load specific episode
            episode_id = args.n_episodes
            episode, _ = dataset.load_original(episode_id)
            # load
            obs, gt_act, _, _ = episode[0]
            cmap = obs["color"]
            hmap = obs["depth"]

            # cmap = cv2.imread("/home/qtus/code/projects/robot_learning/robot_learning/deployment/node/policy/fused_colormap_20250626_200258.png")
            # hmap = cv2.imread("/home/qtus/code/projects/robot_learning/robot_learning/deployment/node/policy/fused_heightmap_20250626_200258.png")
            # hmap = hmap[..., 0]
            # hmap = hmap.astype(np.float32)

            # heightmap unnormalize
            hmap = (hmap / 255.0) * (
                agent.bounds[2, 1] - agent.bounds[2, 0]
            ) + agent.bounds[2, 0]
            print("hmap min max", np.min(hmap), np.max(hmap))

            # ground truth pixel points and angles
            p0_xyz, p0_rpy = gt_act["pose0"]
            p1_xyz, p1_rpy = gt_act["pose1"]
            gt_action = {
                "pose0": (np.asarray(p0_xyz) / 1000, np.asarray(p0_rpy)),
                "pose1": (np.asarray(p1_xyz) / 1000, np.asarray(p1_rpy)),
            }

            act = agent.act(cmap, hmap)

            # ====== visualize pick/place points and angles ======
            def draw_action_on_image(
                image,
                act,
                agent,
                color_pick=(0, 255, 0),
                color_place=(0, 0, 255),
                gt_act=None,
            ):
                img = image.copy().astype(np.uint8)
                # draw predicted action
                p0_xyz, p0_rpy = act["pose0"]
                p1_xyz, p1_rpy = act["pose1"]
                p0_pix = utils.xyz_to_pix(p0_xyz, agent.bounds, agent.pix_size)
                p1_pix = utils.xyz_to_pix(p1_xyz, agent.bounds, agent.pix_size)
                cv2.circle(img, (int(p0_pix[1]), int(p0_pix[0])), 4, color_pick, -1)
                cv2.circle(img, (int(p1_pix[1]), int(p1_pix[0])), 8, color_place, -1)
                p0_theta = p0_rpy[2]
                length = 30
                x2 = int(p0_pix[1] + length * math.cos(p0_theta))
                y2 = int(p0_pix[0] + length * math.sin(p0_theta))
                cv2.arrowedLine(
                    img,
                    (int(p0_pix[1]), int(p0_pix[0])),
                    (x2, y2),
                    color_pick,
                    2,
                    tipLength=0.3,
                )
                p1_theta = p1_rpy[2]
                x2 = int(p1_pix[1] + length * math.cos(p1_theta))
                y2 = int(p1_pix[0] + length * math.sin(p1_theta))
                print("p0_pix", p0_pix)
                print("p1_pix", p1_pix)
                print("p0_theta", p0_theta)
                print("p1_theta", p1_theta)
                cv2.arrowedLine(
                    img,
                    (int(p1_pix[1]), int(p1_pix[0])),
                    (x2, y2),
                    color_place,
                    2,
                    tipLength=0.3,
                )
                # draw ground truth
                if gt_act is not None:
                    gt_p0_xyz, gt_p0_rpy = gt_act["pose0"]
                    gt_p1_xyz, gt_p1_rpy = gt_act["pose1"]
                    gt_p0_pix = utils.xyz_to_pix(
                        gt_p0_xyz, agent.bounds, agent.pix_size
                    )
                    print("gt_p0_pix", gt_p0_pix)
                    gt_p1_pix = utils.xyz_to_pix(
                        gt_p1_xyz, agent.bounds, agent.pix_size
                    )
                    print("gt_p1_pix", gt_p1_pix)
                    cv2.circle(
                        img,
                        (int(gt_p0_pix[1]), int(gt_p0_pix[0])),
                        4,
                        (255, 255, 0),
                        -1,
                    )  # blue
                    cv2.circle(
                        img,
                        (int(gt_p1_pix[1]), int(gt_p1_pix[0])),
                        8,
                        (0, 255, 255),
                        -1,
                    )  # yellow
                    gt_p0_theta = gt_p0_rpy[2]
                    print("gt_p0_theta", gt_p0_theta)
                    x2 = int(gt_p0_pix[1] + length * math.cos(gt_p0_theta))
                    y2 = int(gt_p0_pix[0] + length * math.sin(gt_p0_theta))
                    cv2.arrowedLine(
                        img,
                        (int(gt_p0_pix[1]), int(gt_p0_pix[0])),
                        (x2, y2),
                        (255, 255, 0),
                        2,
                        tipLength=0.3,
                    )
                    gt_p1_theta = gt_p1_rpy[2]
                    print("gt_p1_theta", gt_p1_theta)
                    x2 = int(gt_p1_pix[1] + length * math.cos(gt_p1_theta))
                    y2 = int(gt_p1_pix[0] + length * math.sin(gt_p1_theta))
                    cv2.arrowedLine(
                        img,
                        (int(gt_p1_pix[1]), int(gt_p1_pix[0])),
                        (x2, y2),
                        (0, 255, 255),
                        2,
                        tipLength=0.3,
                    )
                return img

            img_with_act = draw_action_on_image(cmap, act, agent, gt_act=gt_action)
            cv2.imwrite("act_on_cmap.png", img_with_act)

            # # Save results.
            # if args.equ:
            #     if not os.path.exists(os.path.join(args.root_dir, 'test_equi')):
            #         os.makedirs(os.path.join(args.root_dir, 'test_equi'))
            #     with open(os.path.join(args.root_dir, 'test_equi', f'{name}-{test_step}.pkl'),'wb') as f:
            #         pickle.dump(act, f)

            # if args.non:
            #     if not os.path.exists(os.path.join(args.root_dir, 'test_non_equi')):
            #         os.makedirs(os.path.join(args.root_dir, 'test_non_equi'))
            #     with open(os.path.join(args.root_dir, 'test_non_equi', f'{name}-{test_step}.pkl'),'wb') as f:
            #         pickle.dump(results, f)

            # if args.femi:
            #     if not os.path.exists(os.path.join(args.root_dir, 'test_femi')):
            #         os.makedirs(os.path.join(args.root_dir, 'test_femi'))
            #     with open(os.path.join(args.root_dir, 'test_femi', f'{name}-{test_step}.pkl'),'wb') as f:
            #         pickle.dump(results, f)

            # if args.semi:
            #     if not os.path.exists(os.path.join(args.root_dir, 'test_semi')):
            #         os.makedirs(os.path.join(args.root_dir, 'test_semi'))
            #     with open(os.path.join(args.root_dir, 'test_semi', f'{name}-{test_step}.pkl'),'wb') as f:
            #         pickle.dump(act, f)
            # if args.tail:
            #     if not os.path.exists(os.path.join(args.root_dir, 'test_tail')):
            #         os.makedirs(os.path.join(args.root_dir, 'test_tail'))
            #     with open(os.path.join(args.root_dir, 'test_tail', f'{name}-{test_step}.pkl'),'wb') as f:
            #         pickle.dump(results, f)


if __name__ == "__main__":
    main(args)
