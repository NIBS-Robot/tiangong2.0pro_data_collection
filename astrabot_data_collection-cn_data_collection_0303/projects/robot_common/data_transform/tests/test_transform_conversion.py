import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from robot_common.utils.transform_util import Transform, RotationRepr

def test_transform_conversion_basic():
    # Create a simple transform with known values
    translation = np.array([1.0, 2.0, 3.0])
    rotation = R.from_euler('XYZ', [30, 45, 60], degrees=True)
    transform = Transform(rotation, translation)

    # Test conversion to different representations
    # Matrix representation
    matrix = transform.to_rep(RotationRepr.MATRIX)
    assert matrix.shape == (4, 4)
    np.testing.assert_array_almost_equal(matrix[:3, 3], translation)

    # Quaternion representation
    quat = transform.to_rep(RotationRepr.QUAT)
    assert quat.shape == (7,)  # 3 for translation + 4 for quaternion
    np.testing.assert_array_almost_equal(quat[:3], translation)
    np.testing.assert_array_almost_equal(quat[3:], rotation.as_quat())

    # Euler representation
    euler = transform.to_rep(RotationRepr.EULER, seq='XYZ', degrees=True, euler_in_rpy=False)
    assert euler.shape == (6,)  # 3 for translation + 3 for euler angles
    np.testing.assert_array_almost_equal(euler[:3], translation)
    np.testing.assert_array_almost_equal(euler[3:], [30, 45, 60])

    # 6D rotation representation
    rot6d = transform.to_rep(RotationRepr.ROTATION_6D)
    assert rot6d.shape == (9,)  # 3 for translation + 6 for rotation

def test_transform_conversion_roundtrip():
    # Test conversion roundtrip for different representations
    original_translation = np.array([1.0, 2.0, 3.0])
    original_rotation = R.from_euler('XYZ', [30, 45, 60], degrees=True)
    original_transform = Transform(original_rotation, original_translation)

    # Matrix -> Matrix
    matrix = original_transform.to_rep(RotationRepr.MATRIX)
    reconstructed = Transform.from_rep(matrix, RotationRepr.MATRIX)
    np.testing.assert_array_almost_equal(reconstructed.as_matrix(), original_transform.as_matrix())

    # Quaternion -> Quaternion
    quat = original_transform.to_rep(RotationRepr.QUAT)
    reconstructed = Transform.from_rep(quat, RotationRepr.QUAT)
    np.testing.assert_array_almost_equal(reconstructed.as_matrix(), original_transform.as_matrix())

    # Euler -> Euler
    euler = original_transform.to_rep(RotationRepr.EULER, seq='XYZ', degrees=True, euler_in_rpy=True)
    reconstructed = Transform.from_rep(euler, RotationRepr.EULER, seq='XYZ', degrees=True, euler_in_rpy=True)
    np.testing.assert_array_almost_equal(reconstructed.as_matrix(), original_transform.as_matrix())

    # 6D rotation -> 6D rotation
    rot6d = original_transform.to_rep(RotationRepr.ROTATION_6D)
    reconstructed = Transform.from_rep(rot6d, RotationRepr.ROTATION_6D)
    np.testing.assert_array_almost_equal(reconstructed.as_matrix(), original_transform.as_matrix())

def test_transform_conversion_batch():
    # Test batch conversion with multiple transforms
    translations = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])
    rotations = R.from_euler('XYZ', [
        [30, 45, 60],
        [45, 60, 30]
    ], degrees=True)
    
    transforms = [Transform(R.from_euler('XYZ', rot, degrees=True), trans) 
                 for rot, trans in zip(rotations.as_euler('XYZ', degrees=True), translations)]
    
    # Convert first transform to different representations
    matrix = transforms[0].to_rep(RotationRepr.MATRIX)
    quat = transforms[0].to_rep(RotationRepr.QUAT)
    euler = transforms[0].to_rep(RotationRepr.EULER, seq='XYZ', degrees=True, euler_in_rpy=True)
    rot6d = transforms[0].to_rep(RotationRepr.ROTATION_6D)
    
    # Verify shapes
    assert matrix.shape == (4, 4)
    assert quat.shape == (7,)
    assert euler.shape == (6,)
    assert rot6d.shape == (9,)

def test_transform_conversion_between_representations():
    # Test direct conversion between different representations
    original_translation = np.array([1.0, 2.0, 3.0])
    original_rotation = R.from_euler('XYZ', [30, 45, 60], degrees=True)
    original_transform = Transform(original_rotation, original_translation)

    # Convert from euler to quaternion
    euler = original_transform.to_rep(RotationRepr.EULER, seq='XYZ', degrees=True, euler_in_rpy=True)
    converted_quat = Transform.convert(
        euler, 
        from_rep=RotationRepr.EULER, 
        to_rep=RotationRepr.QUAT, 
        seq='XYZ', 
        degrees=True,
        euler_in_rpy=True
    )
    
    # Convert back to euler
    converted_euler = Transform.convert(
        converted_quat,
        from_rep=RotationRepr.QUAT,
        to_rep=RotationRepr.EULER,
        seq='XYZ',
        degrees=True,
        euler_in_rpy=True
    )
    
    # Verify roundtrip conversion
    np.testing.assert_array_almost_equal(euler, converted_euler)

def test_rpy_order():
    # Test conversion with RPY order
    translation = np.array([1.0, 2.0, 3.0])
    rpy_angles = np.array([30, 45, 60])  # roll, pitch, yaw
    
    # Create transform with euler angles in RPY order
    transform_data = np.concatenate([translation, rpy_angles])
    transform = Transform.from_rep(
        transform_data,
        from_rep=RotationRepr.EULER,
        seq='ZYX',  # Note: Using ZYX sequence for RPY
        degrees=True,
        euler_in_rpy=True
    )
    
    # Convert back to RPY
    converted = transform.to_rep(
        RotationRepr.EULER,
        seq='ZYX',
        degrees=True,
        euler_in_rpy=True
    )
    
    # Verify the conversion preserved the RPY order
    np.testing.assert_array_almost_equal(transform_data, converted)

if __name__ == "__main__":
    pytest.main([__file__]) 