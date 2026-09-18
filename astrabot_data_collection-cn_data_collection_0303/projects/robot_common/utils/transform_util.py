"""
Author: I don't know
Date: 2025-01-06 13:33:09
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-02 22:03:23
FilePath: /rndcode/projects/robot_common/utils/transform_util.py
Description: Transform class for rigid spatial transform between coordinate systems in 3D space.
Change log:
    1. Add from_rep and to_rep methods, mainly added Euler angle support.
    2. support handling multiple transforms at once.
    3. add 6D rotation representation support.
"""

import torch
import numpy as np
from typing import Union, Dict, Tuple
from robot_common.data_types import RotationRepr
from scipy.spatial.transform import Rotation as R


_EULER_RPY_TO_SEQ_MAPPING = {
    "ZYX": np.array([2, 1, 0]),
    "XYZ": np.array([0, 1, 2]),
}


_EULER_SEQ_TO_RPY_MAPPING = {
    "ZYX": np.array([2, 1, 0]),
    "XYZ": np.array([0, 1, 2]),
}


def mtx_to_rot_6d(mtx):
    """Convert rotation matrix to rotation_6d.

    Args:
        mtx (np.ndarray): (n_action_steps, 3, 3) or (3, 3)
    Returns:
        np.ndarray: (n_action_steps, 6) or (6)
    """
    # TODO: Check if this is correct.
    return np.concatenate([mtx[..., 0, :], mtx[..., 1, :]], axis=-1)


def mtx_to_rot_6d_torch(mtx: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix to rotation_6d (torch version).

    Args:
        mtx (torch.Tensor): (n_action_steps, 4, 4) or (4, 4) or (n_action_steps, 3, 3) or (3, 3)
    Returns:
        torch.Tensor: (n_action_steps, 6) or (6)
    """
    # Take first two rows of rotation matrix
    return torch.cat([mtx[..., 0, :], mtx[..., 1, :]], dim=-1)


def rot_6d_to_mtx(rot_6d: np.ndarray) -> np.ndarray:
    """Convert rotation_6d to rotation matrix.

    Args:
        rot_6d (np.ndarray): (n_action_steps, 6) or (6)
    Returns:
        np.ndarray: (n_action_steps, 3, 3) or (3, 3)
    """
    # TODO: Check if this is correct.
    rot_6d = rot_6d[..., np.newaxis, :]
    row_1 = rot_6d[..., :3] / np.linalg.norm(rot_6d[..., :3], axis=-1, keepdims=True)
    row_3 = np.cross(row_1, rot_6d[..., 3:6], axis=-1)
    row_3 /= np.linalg.norm(row_3, axis=-1, keepdims=True)
    row_2 = np.cross(row_3, row_1, axis=-1)
    mtx = np.concatenate([row_1, row_2, row_3], axis=-2)
    return mtx


def rot_6d_to_mtx_torch(rot_6d: torch.Tensor) -> torch.Tensor:
    """Convert rotation_6d to rotation matrix (torch version).

    Args:
        rot_6d (torch.Tensor): (n_action_steps, 6) or (6)
    Returns:
        torch.Tensor: (n_action_steps, 3, 3) or (3, 3)
    """
    # Normalize first vector
    a1 = rot_6d[..., :3]
    a2 = rot_6d[..., 3:6]

    # Gram-Schmidt orthogonalization
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    # Stack to form rotation matrix (stack as rows to match numpy version)
    return torch.stack([b1, b2, b3], dim=-2)


def xyz_rot_6d_to_homogeneous(xyz_rot_6d, eps=1e-8):
    """
    Convert [x, y, z, 6D rotation] to a 4x4 homogeneous transformation matrix.
    Args:
        xyz_rot_6d: array-like with shape (..., 9) or (9,)
            Format: [x, y, z, a00, a01, a02, a10, a11, a12]
        eps: small value to avoid division by zero
    Returns:
        ndarray: (..., 4, 4) homogeneous transformation matrix (or (4,4) if input was single)
    """
    x = np.asarray(xyz_rot_6d, dtype=float)
    if x.shape[-1] != 9:
        raise ValueError("Last dimension must be 9 (xyz + 6D rotation)")

    orig_batch = x.shape[:-1]
    flat = x.reshape(-1, 9)
    t = flat[:, :3]
    a1 = flat[:, 3:6]
    a2 = flat[:, 6:9]

    # Gram–Schmidt to get orthonormal basis
    b1 = a1 / (np.linalg.norm(a1, axis=1, keepdims=True) + eps)
    proj = np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / (np.linalg.norm(b2, axis=1, keepdims=True) + eps)
    b3 = np.cross(b1, b2)

    # Rotation matrix: columns are [b1, b2, b3]
    R = np.stack([b1, b2, b3], axis=-1)  # (N,3,3)

    # Build homogeneous transform
    T = np.tile(np.eye(4)[None], (R.shape[0], 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = t

    T = T.reshape(*orig_batch, 4, 4)
    if T.shape[:-2] == ():
        return T[0]
    return T


def rotation_from_rep(
    rotations: R,
    from_rep: Union[str, RotationRepr],
    seq=None,
    degrees=None,
    euler_in_rpy=True,
):
    """mainly handles euler angles: preserve the order to be RPY.

    Args:
        rotations (np.ndarray):
            (n_action_steps, *rotation_shape) or (*rotation_shape)
            - euler: (n_action_steps, 6) or (6); (x, y, z, r, p, y) if euler_in_rpy is True.
            - quat: (n_action_steps, 7) or (7); (x, y, z, qx, qy, qz, qw)
            - matrix: (n_action_steps, 4, 4) or (4, 4)
        from_rep (str): "euler", "quat", "matrix"
        seq (str, optional): convention for euler angles.
            None for quat and matrix. Defaults to None.
        degrees (bool, optional): _description_. Defaults to None.
        euler_in_rpy (bool, optional): _description_. Defaults to True.

    Returns:
        R: Rotation object
    """
    match from_rep:
        case RotationRepr.EULER:
            if euler_in_rpy:
                return R.from_euler(
                    seq, rotations[..., _EULER_RPY_TO_SEQ_MAPPING[seq]], degrees=degrees
                )
            else:
                return R.from_euler(seq, rotations, degrees=degrees)
        case RotationRepr.QUAT:
            return R.from_quat(rotations)
        case RotationRepr.MATRIX:
            return R.from_matrix(rotations)
        case RotationRepr.ROTATION_6D:
            return R.from_matrix(rot_6d_to_mtx(rotations))
        case RotationRepr.ROT_VEC:
            return R.from_rotvec(rotations)
        case _:
            raise ValueError(
                f"Invalid from_rep: {from_rep}, \
                must be one of ['euler', 'quat', 'matrix']"
            )


def rotation_to_rep(
    rotations: R,
    to_rep: Union[str, RotationRepr],
    seq: str = None,
    degrees: bool = None,
    euler_in_rpy: bool = True,
):
    match to_rep:
        case RotationRepr.EULER:
            if euler_in_rpy:
                return rotations.as_euler(seq, degrees=degrees)[
                    ..., _EULER_SEQ_TO_RPY_MAPPING[seq]
                ]
            else:
                return rotations.as_euler(seq, degrees=degrees)
        case RotationRepr.QUAT:
            return rotations.as_quat()
        case RotationRepr.MATRIX:
            return rotations.as_matrix()
        case RotationRepr.ROTATION_6D:
            return mtx_to_rot_6d(rotations.as_matrix())
        case RotationRepr.ROT_VEC:
            return rotations.as_rotvec()
        case _:
            raise ValueError(f"Invalid to_rep: {to_rep}")


class Rotation(R):
    @classmethod
    def identity(cls):
        return cls.from_quat([0.0, 0.0, 0.0, 1.0])


class Transform(object):
    """
    Rigid spatial transform between coordinate systems in 3D space.

    Attr:
        rotation (R)
        translation (np.ndarray)
    """

    def __init__(
        self,
        rotation: R,
        translation: np.ndarray,
        batch_dims: Tuple[int, ...] | None = None
    ):
        """
        Initialize a Transform object.
        
        Args:
            rotation (R): The rotation of the transform.
            translation (np.ndarray): The translation of the transform.
            batch_dims (Tuple[int, ...] | None): The dimensions of the batch.
                If None, the transform is a transform without a batch dimension (Could include one dimension for the step).
                If not None, the transform is a transform with a batch dimension.
                The shape of the transform will be (*batch_dims, *rotation_shape).
        """
        self.rotation = rotation
        self.translation = np.asarray(translation, np.double)
        self.batch_dims = batch_dims

    @property
    def num_steps(self):
        """
        Get the number of steps in the transform.

        This is used in the interpolation of the transform
        """
        if self.batch_dims is not None:
            return self.batch_dims[-1]
        else:
            if self.rotation.single:
                return 0
            else:
                return len(self.rotation)

    def as_matrix(self):
        """Represent as a 4x4 matrix."""
        rot_matrix = self.rotation.as_matrix()
        if rot_matrix.ndim == 3:
            if self.batch_dims is not None:
                transform_matrix = np.zeros((*self.batch_dims, 4, 4), dtype=np.double)
                transform_matrix[..., :3, :3] = rot_matrix.reshape(*self.batch_dims, 3, 3)
                transform_matrix[..., :3, 3] = self.translation.reshape(*self.batch_dims, 3)
                transform_matrix[..., 3, 3] = 1.0
                return transform_matrix
            else:
                transform_matrix = np.zeros((rot_matrix.shape[0], 4, 4), dtype=np.double)
                transform_matrix[:, :3, :3] = rot_matrix
                transform_matrix[:, :3, 3] = self.translation
                transform_matrix[:, 3, 3] = 1.0
                return transform_matrix
        elif rot_matrix.ndim == 2:
            return np.vstack(
                (np.c_[rot_matrix, self.translation], [0.0, 0.0, 0.0, 1.0])
            )
        else:
            raise ValueError(f"Invalid rotation matrix shape: {rot_matrix.shape}")

    def __mul__(self, other: "Transform"):
        """Compose this transform with another."""
        rotation = self.rotation * other.rotation
        translation = self.rotation.apply(other.translation) + self.translation
        return self.__class__(rotation, translation, self.batch_dims)

    def transform_point(self, point):
        return self.rotation.apply(point) + self.translation

    def transform_vector(self, vector):
        return self.rotation.apply(vector)

    def inverse(self):
        """Compute the inverse of this transform."""
        rotation = self.rotation.inv()
        translation = -rotation.apply(self.translation)
        return self.__class__(rotation, translation, self.batch_dims)

    # @classmethod
    # def from_matrix(cls, m):
    #     """Initialize from a 4x4 matrix."""
    #     rotation = R.from_matrix(m[..., :3, :3])
    #     translation = m[..., :3, 3]
    #     return cls(rotation, translation)

    # ===== Avoid using these methods in data processing and policy learning
    # : order not compatible with our representation.====
    # @classmethod
    # def from_dict(cls, dictionary):
    #     """
    #     TODO: not maintained.
    #     """
    #     rotation = R.from_quat(dictionary["rotation"])
    #     translation = np.asarray(dictionary["translation"])
    #     return cls(rotation, translation)

    # @classmethod
    # def from_list(cls, list):
    #     """
    #     TODO: not maintained.
    #     """
    #     rotation = R.from_quat(list[:4])
    #     translation = list[4:]
    #     return cls(rotation, translation)

    # def to_dict(self):
    #     """
    #     TODO: not maintained.
    #     Serialize Transform object into a dictionary of quat and translation.
    #     {
    #         "rotation": [x, y, z, w],
    #         "translation": [x, y, z],
    #     }
    #     """
    #     return {
    #         "rotation": self.rotation.as_quat().tolist(),
    #         "translation": self.translation.tolist(),
    #     }

    # def to_list(self):
    #     """TODO: not maintained.

    #     Returns:
    #         _type_: _description_
    #     """
    #     return np.r_[self.rotation.as_quat(), self.translation]

    # =====================================================

    @classmethod
    def identity(cls):
        """Initialize with the identity transformation."""
        rotation = R.from_quat([0.0, 0.0, 0.0, 1.0])
        translation = np.array([0.0, 0.0, 0.0])
        return cls(rotation, translation)

    @classmethod
    def look_at(cls, eye, center, up):
        """Initialize with a LookAt matrix.
        Returns:
            T_eye_ref, the transform from camera to the reference frame, w.r.t.
            which the input arguments were defined.
        """
        eye = np.asarray(eye)
        center = np.asarray(center)

        forward = center - eye
        forward /= np.linalg.norm(forward)

        right = np.cross(forward, up)
        right /= np.linalg.norm(right)

        up = np.asarray(up) / np.linalg.norm(up)
        up = np.cross(right, forward)

        m = np.eye(4, 4)
        m[:3, 0] = right
        m[:3, 1] = -up
        m[:3, 2] = forward
        m[:3, 3] = eye

        return cls.from_matrix(m).inverse()

    @classmethod
    def look_at_ee(cls, ee_pos: np.ndarray, center: np.ndarray, y: np.ndarray):
        """This is experimental for 3_pts action repr.

        Args:
            ee (np.ndarray): (3,): ee translation point.
            center (np.ndarray): (3,): center point of the gripper. z axis determined by (center - ee).
            y (np.ndarray): (3,): y axis positive direction. Eg for aarm, it's (gripper right - gripper left).
        """
        # ee_pos = np.asarray(ee_pos)
        # center = np.asarray(center)
        forward = center - ee_pos
        forward /= np.linalg.norm(forward, axis=-1, keepdims=True)  # (N, 3)
        up = np.cross(y, forward, axis=-1)
        up /= np.linalg.norm(up, axis=-1, keepdims=True)  # (N, 3)
        y = np.cross(forward, up, axis=-1)
        y /= np.linalg.norm(y, axis=-1, keepdims=True)  # (N, 3)
        if ee_pos.ndim == 1:
            m = np.zeros((4, 4))
        else:
            m = np.zeros((ee_pos.shape[0], 4, 4))
        m[..., :3, 0] = up
        m[..., :3, 1] = y
        m[..., :3, 2] = forward
        m[..., :3, 3] = ee_pos
        return cls.from_matrix(m)

    @staticmethod
    def _flatten_non_rotation_dims(
        tf: np.ndarray | torch.Tensor, to_dim: int
    ) -> Tuple[np.ndarray | torch.Tensor, Tuple[int, ...]]:
        """
        Flatten the non-rotation dimensions of the transform.
        for example, if the tf is (a, b, c, 4, 4), and to_dim is 3,
        the output will be (a*b*c, 4, 4) and (a, b, c) for recovering the original shape.

        
        Args:
            tf (np.ndarray | torch.Tensor): The transform to flatten.
            to_dim (int): The dimension to flatten to.

        Returns:
            Tuple[np.ndarray | torch.Tensor, Tuple[int, ...]]: The flattened transform and the shape of the non-rotation dimensions.
        """

        ndim = tf.ndim
        if to_dim < 0:
            to_dim += ndim

        if not (0 <= to_dim <= ndim):
            raise ValueError(f"to_dim must be in [0, {ndim}], got {to_dim}")

        non_rotation_shape: Tuple[int, ...] = tuple(int(d) for d in tf.shape[:to_dim])
        # Nothing to flatten if there are no non-rotation dims
        if not non_rotation_shape:
            return tf, ()

        flattened_dim = int(np.prod(non_rotation_shape, dtype=int))
        remaining_shape = tuple(int(d) for d in tf.shape[to_dim:])

        if remaining_shape:
            new_shape = (flattened_dim, *remaining_shape)
        else:
            new_shape = (flattened_dim,)

        flattened_tf = tf.reshape(new_shape)

        return flattened_tf, non_rotation_shape

    @classmethod
    def from_rep(
        cls,
        tf: np.ndarray | torch.Tensor,
        *,
        from_rep: Union[str, RotationRepr],
        # seq: str=None,
        # degrees: bool=None,
        # euler_in_rpy: bool=True,
        **kwargs,
    ):
        """
        Supported representations:
            - euler: (n_action_steps, 6) or (6); (x, y, z, r, p, y) if euler_in_rpy is True.
            - quat: (n_action_steps, 7) or (7); (x, y, z, qx, qy, qz, qw)
            - matrix: (n_action_steps, 4, 4) or (4, 4)
            - axis_angle: (n_action_steps, 6) or (6); (x, y, z, rx, ry, rz)
            - rotation_6d: (n_action_steps, 9) or (9); (x, y, z, a00, a01, a02, a10, a11, a12)

        Args:
            tfs (np.ndarray): (n_action_steps, *tf_shape) or (*tf_shape)
            from_rep (str): "euler", "quat", "matrix"

            kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.

        Returns:
            Transform: Transform object
        """
        batch_dims = None
        match from_rep:
            case RotationRepr.EULER:
                assert tf.shape[-1] == 6, (
                    f"transform must be (n_action_steps, 6) for euler angles. Got: {tf.shape}"
                )
                
                if tf.ndim > 2:
                    tf, batch_dims = cls._flatten_non_rotation_dims(tf, to_dim=tf.ndim - 1)
                if kwargs["euler_in_rpy"]:
                    # Order of euler angles is rpy in the arr.
                    # Very common for the states we get from robot.
                    rot_array = tf[..., _EULER_RPY_TO_SEQ_MAPPING[kwargs["seq"]] + 3]
                else:
                    # Order of euler angles has been reordered
                    # to conform to the seq order.
                    rot_array = tf[..., :3]
                # Take care of the step dimension.
                rotation = R.from_euler(
                    kwargs["seq"],
                    rot_array,
                    degrees=kwargs["degrees"]
                )
                # print(len(rotation), batch_dims)
                return cls(rotation=rotation, translation=tf[..., :3], batch_dims=batch_dims)
            case RotationRepr.ROTATION_6D:
                assert tf.shape[-1] == 9, (
                    "action must be (n_action_steps, 9) for rotation_6d"
                )
                if tf.ndim > 2:
                    tf, batch_dims = cls._flatten_non_rotation_dims(tf, to_dim=tf.ndim - 1)
                rot_array = tf[..., 3:9]
                mtx = rot_6d_to_mtx(rot_array)
                return cls(rotation=R.from_matrix(mtx), translation=tf[..., :3], batch_dims=batch_dims)
            case RotationRepr.QUAT:
                assert tf.shape[-1] == 7, (
                    "action must be (n_action_steps, 7) for quaternion"
                )
                # assert action.shape[1] == 7, "action must be (n_action_steps, 7) for quaternion"
                # assert pose.shape[1] == 7, "pose must be (n_pose_steps, 7) for quaternion"
                if tf.ndim > 2:
                    tf, batch_dims = cls._flatten_non_rotation_dims(tf, to_dim=tf.ndim - 1)
                rot_array = tf[..., 3:7]
                return cls(rotation=R.from_quat(rot_array), translation=tf[..., :3], batch_dims=batch_dims)
            case RotationRepr.MATRIX:
                assert tf.shape[-2:] == (4, 4), "action must be (n_action_steps, 4, 4) for matrix"
                # assert action.shape[1:] == (4, 4), "action must be (n_action_steps, 4, 4) for matrix"
                # assert pose.shape[1:] == (4, 4), "pose must be (n_pose_steps, 4, 4) for matrix"
                if tf.ndim > 3:
                    tf, batch_dims = cls._flatten_non_rotation_dims(tf, to_dim=tf.ndim - 2)
                rot_array = tf[..., :3, :3]
                return cls(
                    rotation=R.from_matrix(rot_array), translation=tf[..., :3, 3], batch_dims=batch_dims
                )
            case RotationRepr.ROT_VEC:
                assert tf.shape[-1] == 6, (
                    f"action must be (n_action_steps, 6) for rotvec, got {tf.shape}"
                )
                if tf.ndim > 2:
                    tf, batch_dims = cls._flatten_non_rotation_dims(tf, to_dim=tf.ndim - 1)
                rot_array = tf[..., 3:6]
                return cls(
                    rotation=R.from_rotvec(rot_array), translation=tf[..., :3], batch_dims=batch_dims
                )
            case _:
                raise ValueError(
                    f"Invalid from_rep: {from_rep}, must be one of ['euler', 'quat', 'matrix']"
                )

    def to_rep(self, to_rep: Union[str, RotationRepr], **kwargs):
        """Currently support euler, rotation_6d, axis_angle, quat and matrix.

        Args:
            to_rep (str): "euler", "quat", "matrix", "rotation_6d", "axis_angle"
            kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
        """
        match to_rep:
            case RotationRepr.EULER:
                if kwargs["euler_in_rpy"]:
                    rotation = self.rotation.as_euler(
                        kwargs["seq"], degrees=kwargs["degrees"]
                    )[..., _EULER_SEQ_TO_RPY_MAPPING[kwargs["seq"]]]
                else:
                    rotation = self.rotation.as_euler(
                        kwargs["seq"], degrees=kwargs["degrees"]
                    )
                # return np.hstack([self.translation, rotation], dtype=np.float32)
            case RotationRepr.ROTATION_6D:
                rot_mtx = self.rotation.as_matrix()
                rotation = mtx_to_rot_6d(rot_mtx)
                # return np.hstack([self.translation, rot_6d], dtype=np.float32)
            case RotationRepr.QUAT:
                rotation = self.rotation.as_quat()
                # return np.hstack(
                #     [self.translation, self.rotation.as_quat()], dtype=np.float32
                # )
            case RotationRepr.ROT_VEC:
                # # TODO: Test this axis angle support.
                # raise NotImplementedError("Axis angle not supported yet.")
                rotation = self.rotation.as_rotvec()
                # return np.hstack(
                #     [self.translation, self.rotation.as_rotvec()], dtype=np.float32
                # )
            case RotationRepr.MATRIX:
                return self.as_matrix()
                # return self.as_matrix()
            case _:
                raise ValueError(
                    f"Invalid to_rep: {to_rep}, must be one of ['euler', 'quat', 'matrix', 'rotation_6d', 'axis_angle']"
                )
        tf_array = np.concatenate([self.translation, rotation], axis=-1)
        if self.batch_dims is not None:
            tf_array = tf_array.reshape(*self.batch_dims, -1)
        return tf_array

    @classmethod
    def convert(
        cls,
        tf: np.ndarray,
        *,
        from_rep: Union[str, RotationRepr],
        to_rep: Union[str, RotationRepr],
        from_kwargs: Dict = {},
        to_kwargs: Dict = {},
        **kwargs,
    ):
        """Class method to convert transform between different representations directly.

        Args:
            - tf (np.ndarray): tf in either:
                - homogeneous matrix (N, 4, 4)
                - pos + euler (N, 6)
                - pos + quat (N, 7)
                - pos + rotation_6d (N, 9)
                - pos + rot_vec (N, 6),
                where N = 0, 1, or multiple.
            - from_rep (str): "matrix", "euler", "quat", "rotation_6d", "rot_vec"
            - to_rep (str): "matrix", "euler", "quat", "rotation_6d", "rot_vec"
            - kwargs specific to RotationRepr.EULER:
                - seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                - degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                - euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                        E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
        """
        return cls.from_rep(tf=tf, from_rep=from_rep, **from_kwargs, **kwargs).to_rep(
            to_rep=to_rep, **to_kwargs, **kwargs
        )

    def to_relative(self, parent_transform: "Transform"):
        # assert self.parent_transform is None,\
        #     "Parent transform is already set."
        # self.parent_transform = parent_transform
        relative_transform = parent_transform.inverse() * self
        # relative_transform.parent_transform = parent_transform
        return relative_transform

    def to_absolute(self, parent_transform: "Transform"):
        return parent_transform * self

    # def interpolate(self, interpolation_num: int):
    #     """
    #     In-place interpolation of the transform.
    #     """


def geodesic_loss(
    R_pred: np.ndarray | torch.Tensor,
    R_target: np.ndarray | torch.Tensor,
    reduce: bool = True,
    eps: float = 1e-7,
    return_degrees: bool = False,
) -> float | np.ndarray | torch.Tensor:
    """
    Compute geodesic loss (rotation error) between predicted and target rotation matrices.

    Args:
        R_pred: (..., 3, 3) batch of predicted rotation matrices
        R_target: (..., 3, 3) batch of ground truth rotation matrices
        reduce: whether to reduce the loss by mean
        eps: epsilon to avoid numerical issues
        return_degrees: whether to return the loss in degrees

    Returns:
        loss: (...,) batch of geodesic loss values
    """
    # Compute relative rotation R_err = R_pred^T @ R_target
    if isinstance(R_pred, np.ndarray):
        R_pred = torch.from_numpy(R_pred)
    if isinstance(R_target, np.ndarray):
        R_target = torch.from_numpy(R_target)

    R_err = torch.matmul(torch.transpose(R_pred, -2, -1), R_target)

    # Compute trace of R_err
    trace = torch.diagonal(R_err, dim1=-2, dim2=-1).sum(-1)  # (B,)

    # Compute geodesic distance using arccos((trace - 1) / 2)
    # Clamp to avoid numerical issues: valid range for acos is [-1, 1]
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)

    loss = torch.acos(cos_theta)  # (B,)

    # Rescale to [0, 180] degrees if required
    if return_degrees:
        loss = loss / torch.pi * 180  # Normalize to [0, 180]

    if reduce:
        loss = loss.mean().item()
    return loss
