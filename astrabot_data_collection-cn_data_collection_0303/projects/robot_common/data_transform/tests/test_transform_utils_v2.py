import numpy as np
import pytest
import torch

from robot_common.data_types import RotationRepr
from robot_common.utils.transform_utils_v2 import (
    Transform,
    convert_rotation,
    convert_transform,
    geodesic_loss,
)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_convert_rotation_roundtrip(backend: str):
    angles = np.array([0.2, -0.1, 0.3])
    euler = torch.tensor(angles, dtype=torch.float32) if backend == "torch" else angles

    rot_mtx = convert_rotation(
        euler,
        from_rep=RotationRepr.EULER,
        to_rep=RotationRepr.MATRIX,
        seq="XYZ",
        euler_in_rpy=False,
        backend=backend,
    )
    quat = convert_rotation(
        rot_mtx,
        from_rep=RotationRepr.MATRIX,
        to_rep=RotationRepr.QUAT,
        seq="XYZ",
        euler_in_rpy=False,
        backend=backend,
    )
    back = convert_rotation(
        quat,
        from_rep=RotationRepr.QUAT,
        to_rep=RotationRepr.EULER,
        seq="XYZ",
        euler_in_rpy=False,
        backend=backend,
    )
    back_np = back.detach().cpu().numpy() if isinstance(back, torch.Tensor) else back
    np.testing.assert_allclose(back_np, angles, atol=1e-5)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_transform_compose_and_inverse(backend: str):
    base = np.array([1.0, 2.0, 3.0, 0.05, -0.02, 0.01])
    tf_data = torch.tensor(base, dtype=torch.float32) if backend == "torch" else base

    tf = Transform.from_rep(
        tf_data,
        from_rep=RotationRepr.ROT_VEC,
        backend=backend,
    )
    inv_tf = tf.inverse()
    composed = (tf * inv_tf).as_matrix()

    if backend == "torch":
        composed_np = composed.detach().cpu().numpy()
    else:
        composed_np = composed
    np.testing.assert_allclose(composed_np, np.eye(4), atol=1e-5)


def test_convert_transform_and_dtype():
    tf_np = np.array([0.5, -0.4, 0.3, 0.0, 0.0, 0.2], dtype=np.float32)
    quat = convert_transform(
        tf_np,
        from_rep=RotationRepr.ROT_VEC,
        to_rep=RotationRepr.QUAT,
        seq="XYZ",
        euler_in_rpy=False,
    )
    assert quat.dtype == np.float32
    back = convert_transform(
        quat,
        from_rep=RotationRepr.QUAT,
        to_rep=RotationRepr.ROT_VEC,
        seq="XYZ",
        euler_in_rpy=False,
    )
    np.testing.assert_allclose(tf_np, back, atol=1e-5)


def test_geodesic_loss_orthogonalize():
    target = torch.eye(3)
    pred = target + 0.01 * torch.randn(3, 3)
    loss_raw = geodesic_loss(pred, target, reduce=False)
    loss_ortho = geodesic_loss(pred, target, reduce=False, orthogonalize=True)
    assert loss_raw.shape == loss_ortho.shape
    assert torch.isfinite(loss_raw).all()
    assert torch.isfinite(loss_ortho).all()
