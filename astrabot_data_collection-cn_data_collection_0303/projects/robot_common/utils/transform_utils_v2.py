"""
Unified transform utilities supporting both NumPy and PyTorch backends.

This file merges the functionality previously split between:
- projects/robot_common/utils/transform_util.py (NumPy + SciPy based)
- projects/robot_common/utils/pytorch_transform_util.py (PyTorch based)

Usage examples
--------------
NumPy:
    from robot_common.utils.transform_utils_v2 import Transform, convert_rotation
    tf_np = Transform.from_rep(
        np.array([0.1, 0.2, 0.3, 0.0, 0.1, 0.2]),
        from_rep="euler",
        seq="XYZ",
        euler_in_rpy=False,
    )
    quat_np = tf_np.to_rep("quat")  # xyzw

PyTorch:
    euler_t = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    rot_mtx_t = convert_rotation(euler_t, from_rep="euler", to_rep="matrix", seq="XYZ", euler_in_rpy=False)
    tf_t = Transform.from_rep(
        torch.cat([torch.tensor([1.0, 0.0, 0.0]), euler_t]),
        from_rep="euler",
        seq="XYZ",
        euler_in_rpy=False,
    )
    rot6d_t = tf_t.to_rep("rotation_6d")

The goal is to expose a single set of conversion helpers and a Transform
class that operate on either ndarray or torch.Tensor inputs while keeping
the pose/rotation conventions used across the codebase (quat as xyzw).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Union

import numpy as np
import torch
import torch.nn.functional as F
from robot_common.data_types import RotationRepr
from scipy.spatial.transform import Rotation as ScipyRotation

ArrayLike = Union[np.ndarray, torch.Tensor]


# Euler ordering helpers: input is in rpy but seq may differ.
_EULER_RPY_TO_SEQ_MAPPING = {
    "ZYX": np.array([2, 1, 0]),
    "XYZ": np.array([0, 1, 2]),
}

_EULER_SEQ_TO_RPY_MAPPING = {
    "ZYX": np.array([2, 1, 0]),
    "XYZ": np.array([0, 1, 2]),
}


def _is_torch(x: ArrayLike) -> bool:
    return isinstance(x, torch.Tensor)


def _to_backend_array(
    x: ArrayLike, *, backend: str, dtype=None, device=None
) -> ArrayLike:
    if backend == "torch":
        if isinstance(x, torch.Tensor):
            return x.to(dtype=dtype, device=device)
        return torch.as_tensor(x, dtype=dtype, device=device)
    return np.asarray(x, dtype=dtype)


def _cat(items: Iterable[ArrayLike], dim: int, backend: str) -> ArrayLike:
    return (
        torch.cat(list(items), dim=dim)
        if backend == "torch"
        else np.concatenate(list(items), axis=dim)
    )


def _take_last_dim(x: ArrayLike, indices: np.ndarray, backend: str) -> ArrayLike:
    if backend == "torch":
        return x.index_select(-1, torch.as_tensor(indices, device=x.device))
    return x[..., indices]


def _transpose(matrix: ArrayLike, backend: str) -> ArrayLike:
    if backend == "torch":
        return matrix.transpose(-1, -2)
    return np.swapaxes(matrix, -1, -2)


def _matmul(a: ArrayLike, b: ArrayLike, backend: str) -> ArrayLike:
    return torch.matmul(a, b) if backend == "torch" else np.matmul(a, b)


# ==== 6D rotation conversions (Gram-Schmidt) ====
def mtx_to_rot_6d(mtx: ArrayLike) -> ArrayLike:
    """Convert rotation matrix to 6D rotation representation (first two rows)."""
    backend = "torch" if _is_torch(mtx) else "numpy"
    return _cat([mtx[..., 0, :], mtx[..., 1, :]], dim=-1, backend=backend)


def rot_6d_to_mtx(rot_6d: ArrayLike) -> ArrayLike:
    """Convert 6D rotation representation to rotation matrix."""
    backend = "torch" if _is_torch(rot_6d) else "numpy"
    if backend == "torch":
        a1, a2 = rot_6d[..., :3], rot_6d[..., 3:6]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-2)

    rot_6d = np.asarray(rot_6d)
    rot_6d = rot_6d[..., np.newaxis, :]
    row_1 = rot_6d[..., :3] / np.linalg.norm(rot_6d[..., :3], axis=-1, keepdims=True)
    row_3 = np.cross(row_1, rot_6d[..., 3:6], axis=-1)
    row_3 /= np.linalg.norm(row_3, axis=-1, keepdims=True)
    row_2 = np.cross(row_3, row_1, axis=-1)
    return np.concatenate([row_1, row_2, row_3], axis=-2)


# ==== Quaternion conversions (torch branch keeps real-part first; public API uses xyzw). ====
def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Quaternion (wxyz) to rotation matrix."""
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Rotation matrix to quaternion (wxyz)."""
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = torch.sqrt(
        torch.clamp(
            torch.stack(
                [
                    1.0 + m00 + m11 + m22,
                    1.0 + m00 - m11 - m22,
                    1.0 - m00 + m11 - m22,
                    1.0 - m00 - m11 + m22,
                ],
                dim=-1,
            ),
            min=0.0,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    indices = q_abs.argmax(dim=-1, keepdim=True)
    gather_indices = indices.unsqueeze(-1).expand(list(batch_dim) + [1, 4])
    out = torch.gather(quat_candidates, -2, gather_indices).squeeze(-2)
    return torch.where(out[..., 0:1] < 0, -out, out)


# ==== Axis-angle and Euler utilities (torch) ====
def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        r_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        r_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        r_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("axis must be X, Y or Z")
    return torch.stack(r_flat, -1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])


def _angle_from_tan(
    axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool
) -> torch.Tensor:
    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return torch.atan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return torch.atan2(-data[..., i2], data[..., i1])
    return torch.atan2(data[..., i2], -data[..., i1])


def _index_from_letter(letter: str) -> int:
    if letter == "X":
        return 0
    if letter == "Y":
        return 1
    if letter == "Z":
        return 2
    raise ValueError("letter must be either X, Y or Z.")


def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = torch.asin(
            torch.clamp(matrix[..., i0, i2], -1.0, 1.0)
            * (-1.0 if i0 - i2 in [-1, 2] else 1.0)
        )
    else:
        central_angle = torch.acos(torch.clamp(matrix[..., i0, i0], -1.0, 1.0))

    o = (
        _angle_from_tan(
            convention[0], convention[1], matrix[..., i2], False, tait_bryan
        ),
        central_angle,
        _angle_from_tan(
            convention[2], convention[1], matrix[..., i0, :], True, tait_bryan
        ),
    )
    return torch.stack(o, -1)


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    sin_half_angles_over_angles = 0.5 * torch.sinc(angles * 0.5 / torch.pi)
    return torch.cat(
        [torch.cos(angles * 0.5), axis_angle * sin_half_angles_over_angles], dim=-1
    )


def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    sin_half_angles_over_angles = 0.5 * torch.sinc(half_angles / torch.pi)
    return quaternions[..., 1:] / sin_half_angles_over_angles


# ==== Rotation representation conversion helpers ====
def rotation_from_rep(
    rotations: ArrayLike,
    from_rep: Union[str, RotationRepr],
    *,
    seq: str = "ZYX",
    degrees: bool = False,
    euler_in_rpy: bool = True,
    dtype=None,
    device=None,
) -> ArrayLike:
    """Convert a rotation representation to a rotation matrix."""
    backend = "torch" if _is_torch(rotations) else "numpy"
    rotations = _to_backend_array(
        rotations, backend=backend, dtype=dtype, device=device
    )
    from_rep = RotationRepr(from_rep)

    if from_rep == RotationRepr.EULER:
        if euler_in_rpy:
            rotations = _take_last_dim(
                rotations, _EULER_RPY_TO_SEQ_MAPPING[seq], backend
            )
        if backend == "torch":
            angles = torch.deg2rad(rotations) if degrees else rotations
            return euler_angles_to_matrix(angles, seq)
        rot_mtx = ScipyRotation.from_euler(seq, rotations, degrees=degrees).as_matrix()
        return rot_mtx.astype(dtype) if dtype is not None else rot_mtx

    if from_rep == RotationRepr.QUAT:
        if backend == "torch":
            if rotations.shape[-1] != 4:
                raise ValueError(
                    f"Quaternion must have shape (...,4), got {rotations.shape}"
                )
            # API expects xyzw; torch math expects wxyz.
            quat_wxyz = rotations[..., [3, 0, 1, 2]]
            return quaternion_to_matrix(quat_wxyz)
        rot_mtx = ScipyRotation.from_quat(rotations).as_matrix()
        return rot_mtx.astype(dtype) if dtype is not None else rot_mtx

    if from_rep == RotationRepr.MATRIX:
        return rotations[..., :3, :3]

    if from_rep == RotationRepr.ROTATION_6D:
        return rot_6d_to_mtx(rotations)

    if from_rep == RotationRepr.ROT_VEC:
        if backend == "torch":
            return axis_angle_to_matrix(rotations)
        rot_mtx = ScipyRotation.from_rotvec(rotations).as_matrix()
        return rot_mtx.astype(dtype) if dtype is not None else rot_mtx

    raise ValueError(f"Invalid from_rep: {from_rep}")


def rotation_to_rep(
    rotations: ArrayLike,
    to_rep: Union[str, RotationRepr],
    *,
    seq: str = "ZYX",
    degrees: bool = False,
    euler_in_rpy: bool = True,
    dtype=None,
    device=None,
) -> ArrayLike:
    """Convert a rotation matrix to a target representation."""
    backend = "torch" if _is_torch(rotations) else "numpy"
    rotations = _to_backend_array(
        rotations, backend=backend, dtype=dtype, device=device
    )
    to_rep = RotationRepr(to_rep)

    if to_rep == RotationRepr.EULER:
        if backend == "torch":
            euler = matrix_to_euler_angles(rotations, seq)
            if degrees:
                euler = torch.rad2deg(euler)
        else:
            euler = ScipyRotation.from_matrix(rotations).as_euler(seq, degrees=degrees)
        if euler_in_rpy:
            euler = _take_last_dim(euler, _EULER_SEQ_TO_RPY_MAPPING[seq], backend)
        if backend == "torch":
            return euler
        return euler.astype(dtype) if dtype is not None else euler

    if to_rep == RotationRepr.QUAT:
        if backend == "torch":
            quat_wxyz = matrix_to_quaternion(rotations)
            return quat_wxyz[..., [1, 2, 3, 0]]
        quat = ScipyRotation.from_matrix(rotations).as_quat()
        return quat.astype(dtype) if dtype is not None else quat

    if to_rep == RotationRepr.MATRIX:
        return rotations

    if to_rep == RotationRepr.ROTATION_6D:
        return mtx_to_rot_6d(rotations)

    if to_rep == RotationRepr.ROT_VEC:
        if backend == "torch":
            return matrix_to_axis_angle(rotations)
        rotvec = ScipyRotation.from_matrix(rotations).as_rotvec()
        return rotvec.astype(dtype) if dtype is not None else rotvec

    raise ValueError(f"Invalid to_rep: {to_rep}")


def xyz_rot_6d_to_homogeneous(xyz_rot_6d: ArrayLike, eps: float = 1e-8) -> ArrayLike:
    """
    Convert [x, y, z, 6D rotation] to a 4x4 homogeneous transformation matrix.
    Supports both torch and numpy.
    """
    backend = "torch" if _is_torch(xyz_rot_6d) else "numpy"
    x = _to_backend_array(
        xyz_rot_6d,
        backend=backend,
        dtype=None,
        device=xyz_rot_6d.device if _is_torch(xyz_rot_6d) else None,
    )
    if x.shape[-1] != 9:
        raise ValueError("Last dimension must be 9 (xyz + 6D rotation)")

    flat = x.reshape(-1, 9)
    t = flat[:, :3]
    a1 = flat[:, 3:6]
    a2 = flat[:, 6:9]

    if backend == "torch":
        b1 = F.normalize(a1, dim=1)
        proj = (b1 * a2).sum(1, keepdim=True) * b1
        b2 = F.normalize(a2 - proj, dim=1)
        b3 = torch.cross(b1, b2, dim=1)
        R_mtx = torch.stack([b1, b2, b3], dim=-1)
        eye = torch.eye(4, dtype=x.dtype, device=x.device)
        T = eye.unsqueeze(0).repeat(R_mtx.shape[0], 1, 1)
        T[:, :3, :3] = R_mtx
        T[:, :3, 3] = t
        return T.reshape(*x.shape[:-1], 4, 4)

    b1 = a1 / (np.linalg.norm(a1, axis=1, keepdims=True) + eps)
    proj = np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / (np.linalg.norm(b2, axis=1, keepdims=True) + eps)
    b3 = np.cross(b1, b2)
    R_mtx = np.stack([b1, b2, b3], axis=-1)

    T = np.tile(np.eye(4)[None], (R_mtx.shape[0], 1, 1))
    T[:, :3, :3] = R_mtx
    T[:, :3, 3] = t
    return T.reshape(*x.shape[:-1], 4, 4)


@dataclass
class Transform:
    """Rigid transform that keeps backend information (numpy or torch)."""

    rotation: ArrayLike  # (..., 3, 3)
    translation: ArrayLike  # (..., 3)

    def __post_init__(self) -> None:
        backend = (
            "torch"
            if _is_torch(self.rotation) or _is_torch(self.translation)
            else "numpy"
        )
        if backend == "torch":
            rot = _to_backend_array(self.rotation, backend="torch")
            trans = _to_backend_array(
                self.translation, backend="torch", dtype=rot.dtype, device=rot.device
            )
        else:
            rot = np.asarray(self.rotation, dtype=self.rotation.dtype)
            trans = np.asarray(self.translation, dtype=self.translation.dtype)
        self.rotation = rot
        self.translation = trans
        self.backend = backend  # type: ignore[attr-defined]

    @classmethod
    def identity(cls, backend: str = "numpy", device=None, dtype=None) -> "Transform":
        if backend == "torch":
            rot = torch.eye(3, device=device, dtype=dtype)
            trans = torch.zeros(3, device=device, dtype=dtype)
        else:
            rot = np.eye(3, dtype=np.double if dtype is None else dtype)
            trans = np.zeros(3, dtype=rot.dtype)
        return cls(rotation=rot, translation=trans)

    @property
    def num_steps(self) -> int:
        if self.rotation.ndim == 2:
            return 0
        return self.rotation.shape[0]

    def as_matrix(self) -> ArrayLike:
        rot = self.rotation
        trans = self.translation
        backend = self.backend
        batch_shape = rot.shape[:-2]

        if backend == "torch":
            eye = torch.eye(4, dtype=rot.dtype, device=rot.device)
            if batch_shape:
                eye = eye.expand(*batch_shape, 4, 4).clone()
            eye[..., :3, :3] = rot
            eye[..., :3, 3] = trans
            return eye

        transform_matrix = np.zeros((*batch_shape, 4, 4), dtype=rot.dtype)
        transform_matrix[..., :3, :3] = rot
        transform_matrix[..., :3, 3] = trans
        transform_matrix[..., 3, 3] = 1.0
        return transform_matrix

    def __mul__(self, other: "Transform") -> "Transform":
        if self.backend != other.backend:
            raise ValueError(
                f"Cannot compose transforms with different backends (lhs={self.backend}, rhs={other.backend})."
            )
        backend = self.backend
        rotation = _matmul(self.rotation, other.rotation, backend)
        rotated_translation = _matmul(
            self.rotation, other.translation[..., None], backend
        ).squeeze(-1)
        translation = rotated_translation + self.translation
        return Transform(rotation=rotation, translation=translation)

    def transform_point(self, point: ArrayLike) -> ArrayLike:
        rotated = _matmul(self.rotation, point[..., None], self.backend).squeeze(-1)
        return rotated + self.translation

    def transform_vector(self, vector: ArrayLike) -> ArrayLike:
        return _matmul(self.rotation, vector[..., None], self.backend).squeeze(-1)

    def inverse(self) -> "Transform":
        rot_inv = _transpose(self.rotation, self.backend)
        trans = -_matmul(rot_inv, self.translation[..., None], self.backend).squeeze(-1)
        return Transform(rotation=rot_inv, translation=trans)

    @classmethod
    def from_matrix(cls, matrix: ArrayLike) -> "Transform":
        return cls(rotation=matrix[..., :3, :3], translation=matrix[..., :3, 3])

    @classmethod
    def from_rep(
        cls,
        tf: ArrayLike,
        *,
        from_rep: Union[str, RotationRepr],
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        backend: str | None = None,
        dtype=None,
        device=None,
    ) -> "Transform":
        from_rep = RotationRepr(from_rep)
        backend = backend or ("torch" if _is_torch(tf) else "numpy")

        if from_rep == RotationRepr.MATRIX:
            rotation = _to_backend_array(
                tf[..., :3, :3], backend=backend, dtype=dtype, device=device
            )
            translation = _to_backend_array(
                tf[..., :3, 3],
                backend=backend,
                dtype=rotation.dtype,
                device=getattr(rotation, "device", None),
            )
            return cls(rotation=rotation, translation=translation)

        tf = _to_backend_array(tf, backend=backend, dtype=dtype, device=device)
        translation = tf[..., :3]
        rotation_part = tf[..., 3:]
        rotation = rotation_from_rep(
            rotation_part,
            from_rep=from_rep,
            seq=seq,
            degrees=degrees,
            euler_in_rpy=euler_in_rpy,
            dtype=dtype,
            device=device,
        )
        return cls(rotation=rotation, translation=translation)

    def to_rep(
        self,
        to_rep: Union[str, RotationRepr],
        *,
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        dtype=None,
        device=None,
    ) -> ArrayLike:
        to_rep = RotationRepr(to_rep)
        if to_rep == RotationRepr.MATRIX:
            return self.as_matrix()

        rotation_repr = rotation_to_rep(
            self.rotation,
            to_rep=to_rep,
            seq=seq,
            degrees=degrees,
            euler_in_rpy=euler_in_rpy,
            dtype=dtype,
            device=device,
        )
        backend = self.backend
        return _cat([self.translation, rotation_repr], dim=-1, backend=backend)

    @classmethod
    def convert(
        cls,
        tf: ArrayLike,
        *,
        from_rep: Union[str, RotationRepr],
        to_rep: Union[str, RotationRepr],
        from_kwargs: Dict | None = None,
        to_kwargs: Dict | None = None,
        seq: str = "ZYX",
        degrees: bool = False,
        euler_in_rpy: bool = True,
        dtype=None,
        device=None,
    ) -> ArrayLike:
        from_kwargs = from_kwargs or {}
        to_kwargs = to_kwargs or {}
        transform = cls.from_rep(
            tf=tf,
            from_rep=from_rep,
            seq=seq,
            degrees=degrees,
            euler_in_rpy=euler_in_rpy,
            dtype=dtype,
            device=device,
            **from_kwargs,
        )
        return transform.to_rep(
            to_rep=to_rep,
            seq=seq,
            degrees=degrees,
            euler_in_rpy=euler_in_rpy,
            dtype=dtype,
            device=device,
            **to_kwargs,
        )


def convert_rotation(
    rotation: ArrayLike,
    *,
    from_rep: Union[str, RotationRepr],
    to_rep: Union[str, RotationRepr],
    seq: str = "ZYX",
    degrees: bool = False,
    euler_in_rpy: bool = True,
    backend: str | None = None,
    dtype=None,
    device=None,
) -> ArrayLike:
    """Facade to convert rotation-only representations."""
    backend = backend or ("torch" if _is_torch(rotation) else "numpy")
    dtype = dtype or (
        rotation.dtype if isinstance(rotation, (np.ndarray, torch.Tensor)) else None
    )
    rotation = _to_backend_array(rotation, backend=backend, dtype=dtype, device=device)
    rot_mtx = rotation_from_rep(
        rotation,
        from_rep=from_rep,
        seq=seq,
        degrees=degrees,
        euler_in_rpy=euler_in_rpy,
        dtype=dtype,
        device=device,
    )
    return rotation_to_rep(
        rot_mtx,
        to_rep=to_rep,
        seq=seq,
        degrees=degrees,
        euler_in_rpy=euler_in_rpy,
        dtype=dtype,
        device=device,
    )


def convert_transform(
    tf: ArrayLike,
    *,
    from_rep: Union[str, RotationRepr],
    to_rep: Union[str, RotationRepr],
    seq: str = "ZYX",
    degrees: bool = False,
    euler_in_rpy: bool = True,
    backend: str | None = None,
    dtype=None,
    device=None,
) -> ArrayLike:
    """Facade to convert pose representations (translation + rotation)."""
    backend = backend or ("torch" if _is_torch(tf) else "numpy")
    dtype = dtype or (tf.dtype if isinstance(tf, (np.ndarray, torch.Tensor)) else None)
    tf = _to_backend_array(tf, backend=backend, dtype=dtype, device=device)
    return Transform.convert(
        tf,
        from_rep=from_rep,
        to_rep=to_rep,
        seq=seq,
        degrees=degrees,
        euler_in_rpy=euler_in_rpy,
        dtype=dtype,
        device=device,
    )


def _orthogonalize_rotation(R_mtx: torch.Tensor) -> torch.Tensor:
    """SVD-based projection to SO(3) for torch matrices."""
    u, _, v = torch.linalg.svd(R_mtx)
    det = torch.det(u @ v.transpose(-1, -2))
    diag = torch.stack([torch.ones_like(det), torch.ones_like(det), det], dim=-1)
    fix = torch.diag_embed(diag)
    return u @ fix @ v.transpose(-1, -2)


def geodesic_loss(
    R_pred: ArrayLike,
    R_target: ArrayLike,
    reduce: bool = True,
    eps: float = 1e-7,
    return_degrees: bool = False,
    orthogonalize: bool = False,
) -> Union[float, np.ndarray, torch.Tensor]:
    """
    Compute geodesic loss (rotation error) between predicted and target rotation matrices.
    Works for both torch and numpy inputs.
    """
    if isinstance(R_pred, np.ndarray):
        R_pred = torch.from_numpy(R_pred)
    if isinstance(R_target, np.ndarray):
        R_target = torch.from_numpy(R_target)

    if orthogonalize:
        R_pred = _orthogonalize_rotation(R_pred)
        R_target = _orthogonalize_rotation(R_target)

    R_err = torch.matmul(torch.transpose(R_pred, -2, -1), R_target)
    trace = torch.diagonal(R_err, dim1=-2, dim2=-1).sum(-1)
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)

    loss = torch.acos(cos_theta)
    if return_degrees:
        loss = loss / torch.pi * 180

    if reduce:
        return loss.mean().item()
    return loss
