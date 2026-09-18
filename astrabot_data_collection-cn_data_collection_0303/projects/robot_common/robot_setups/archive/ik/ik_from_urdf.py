import numpy as np
import xml.etree.ElementTree as ET
#rom scipy import stats
import time

def parse_urdf(file_path):
    """Parse the URDF file to extract joint information."""
    tree = ET.parse(file_path)
    root = tree.getroot()

    joints = []
    for joint in root.findall('joint'):
        origin = joint.find('origin')
        axis = joint.find('axis')
        
        xyz = [float(x) for x in origin.get('xyz').split()]
        rpy = [float(r) for r in origin.get('rpy').split()]
        axis_xyz = [float(a) for a in axis.get('xyz').split()]

        joints.append({
            'name': joint.get('name'),
            'type': joint.get('type'),
            'origin': {'xyz': xyz, 'rpy': rpy},
            'axis': axis_xyz
        })
    
    return joints

def rpy_to_matrix(rpy):
    """Convert roll, pitch, yaw to a rotation matrix."""
    roll, pitch, yaw = rpy
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx

def rotation_matrix_to_rpy(R):
    """Convert a rotation matrix to roll, pitch, yaw."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0

    return roll, pitch, yaw

def forward_kinematics_urdf(joint_angles_deg, urdf_path, joints_info=None):
    """Optimized forward kinematics."""
    joint_angles = np.deg2rad(joint_angles_deg)
    
    if joints_info is None:
        joints_info = parse_urdf(urdf_path)
    
    T = np.eye(4)
    
    # Pre-compute transformations
    for i, joint in enumerate(joints_info):
        if joint['type'] == 'revolute':
            theta = joint_angles[i]
            axis = joint['axis']
            origin = joint['origin']
            
            # Combine transformations
            R = rpy_to_matrix(origin['rpy'])
            T_combined = np.eye(4)
            T_combined[:3, :3] = R @ rpy_to_matrix([axis[0] * theta, axis[1] * theta, axis[2] * theta])
            T_combined[:3, 3] = origin['xyz']
            
            T = T @ T_combined
    
    position = T[:3, 3]
    rpy = rotation_matrix_to_rpy(T[:3, :3])
    
    return position, rpy

def compute_jacobian(joint_angles, urdf_path, joints_info=None):
    """Optimized Jacobian computation using finite differences."""
    epsilon = 1e-6  # Adjusted epsilon
    if joints_info is None:
        joints_info = parse_urdf(urdf_path)
    
    # Get base position and orientation
    position, orientation = forward_kinematics_urdf(np.rad2deg(joint_angles), urdf_path, joints_info)
    J = np.zeros((6, len(joint_angles)))
    
    # Vectorized computation
    perturbed_angles = joint_angles[:, None] + epsilon * np.eye(len(joint_angles))
    perturbed_angles_deg = np.rad2deg(perturbed_angles)
    
    # Compute all perturbations at once
    positions = []
    orientations = []
    for angles in perturbed_angles_deg:
        pos, ori = forward_kinematics_urdf(angles, urdf_path, joints_info)
        positions.append(pos)
        orientations.append(ori)
    
    positions = np.array(positions)
    orientations = np.array(orientations)
    
    # Compute Jacobian columns efficiently
    J[:3] = ((positions - position) / epsilon).T
    J[3:] = ((orientations - orientation) / epsilon).T
    
    return J

def inverse_kinematics_differential(target_position, target_rpy, current_joints, urdf_path, 
                                  max_iterations=20, tolerance=1e-5, joints_info=None,
                                  position_weight=1.0, orientation_weight=0.3):
    """Optimized differential IK solver with improved convergence."""
    current_joints_rad = np.deg2rad(current_joints)
    target_pose = np.concatenate([target_position, target_rpy])
    
    if joints_info is None:
        joints_info = parse_urdf(urdf_path)
    
    # Pre-allocate arrays
    current_pose = np.zeros(6)
    
    # Tuned parameters
    base_damping = 0.005  # Reduced damping
    min_damping = 0.001
    max_damping = 0.05
    max_step = np.deg2rad(5.0)  # Increased step size
    
    # Joint limits
    joint_limits = np.array([
        [-180, 180],  # Joint 1
        [-90, 90],    # Joint 2 
        [-90, 90],    # Joint 3
        [-180, 180],  # Joint 4
        [-90, 90],    # Joint 5
        [-180, 180],  # Joint 6
        [-180, 180]   # Joint 7
    ])
    joint_limits_rad = np.deg2rad(joint_limits)
    
    # Weight matrices
    pos_weights = [1.0, 1.0, 1.0]
    ori_weights = [0.3, 0.3, 0.3]
    W = np.diag(pos_weights + ori_weights)
    
    # Maximum changes per iteration
    max_pos_change = 0.005  # 5mm per iteration
    max_ori_change = np.deg2rad(5.0)  # 5 degrees per iteration
    
    best_error = float('inf')
    best_solution = current_joints_rad.copy()
    
    for iteration in range(max_iterations):
        current_position, current_rpy = forward_kinematics_urdf(
            np.rad2deg(current_joints_rad), urdf_path, joints_info)
        
        current_pose[:3] = current_position
        current_pose[3:] = current_rpy
        
        pose_error = target_pose - current_pose
        
        # Calculate errors
        pos_error_mag = np.linalg.norm(pose_error[:3])
        ori_error_mag = np.linalg.norm(pose_error[3:])
        total_error = pos_error_mag + orientation_weight * ori_error_mag
        
        # Update best solution
        if total_error < best_error:
            best_error = total_error
            best_solution = current_joints_rad.copy()
        
        # Early termination
        if pos_error_mag < tolerance and ori_error_mag < np.deg2rad(0.5):
            break
        
        # Limit maximum changes
        if pos_error_mag > max_pos_change:
            pose_error[:3] *= max_pos_change / pos_error_mag
        if ori_error_mag > max_ori_change:
            pose_error[3:] *= max_ori_change / ori_error_mag
        
        weighted_error = W @ pose_error
        
        # Compute Jacobian
        J = compute_jacobian(current_joints_rad, urdf_path, joints_info)
        
        # Adaptive damping
        damping = base_damping * (1.0 + pos_error_mag / tolerance)
        damping = np.clip(damping, min_damping, max_damping)
        
        # Damped least squares with SVD
        U, S, Vh = np.linalg.svd(J, full_matrices=False)
        S_damped = S / (S * S + damping)
        
        # Compute delta theta
        delta_theta = (Vh.T * S_damped) @ (U.T @ weighted_error)
        
        # Limit step size
        step_magnitude = np.linalg.norm(delta_theta)
        if step_magnitude > max_step:
            delta_theta *= max_step / step_magnitude
        
        # Update joints with limits
        new_joints_rad = current_joints_rad + delta_theta
        new_joints_rad = np.clip(new_joints_rad, joint_limits_rad[:, 0], joint_limits_rad[:, 1])
        current_joints_rad = new_joints_rad
    
    # Return best solution
    solution = np.rad2deg(best_solution)
    solution = np.clip(solution, joint_limits[:, 0], joint_limits[:, 1])
    
    return solution

def normalize_angles(angles):
    """Normalize angles to [-180, 180] range."""
    return ((angles + 180) % 360) - 180

def angle_difference(angle1, angle2):
    """Compute the shortest angular difference between two angles in degrees."""
    diff = (angle1 - angle2) % 360
    if diff > 180:
        diff -= 360
    return abs(diff)

class RobotKinematics:
    def __init__(self, urdf_path):
        """Initialize the robot kinematics with URDF file."""
        self.urdf_path = urdf_path
        self.joints_info = parse_urdf(urdf_path)

    def forward_kinematics(self, joint_angles_deg):
        """Forward kinematics method."""
        return forward_kinematics_urdf(joint_angles_deg, self.urdf_path, self.joints_info)

    def inverse_kinematics(self, target_position, target_rpy, current_joints, 
                          max_iterations=100, tolerance=1e-6, 
                          position_weight=1.0, orientation_weight=0.5):
        """Inverse kinematics method."""
        return inverse_kinematics_differential(
            target_position, target_rpy, current_joints, 
            self.urdf_path, max_iterations, tolerance, self.joints_info,
            position_weight=position_weight, 
            orientation_weight=orientation_weight)

if __name__ == "__main__":
    # Test parameters
    n_samples = 100
    urdf_path = '/home/yjh/fk_tests/rm_75_b_description.urdf'
    
    # Define several initial configurations
    initial_configs = [
        np.array([66.8, 12.468, 36.724, 3.453, 21.55, 69.6, -0.242]),  # Original
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),                 # Home position
        np.array([45.0, -45.0, 45.0, -45.0, 45.0, -45.0, 0.0]),        # Alternating
        np.array([90.0, 30.0, -30.0, 45.0, -45.0, 30.0, 0.0]),        # Another pose
    ]
    
    # Initialize robot kinematics
    robot = RobotKinematics(urdf_path)
    
    scale = 0.01
    
    for config_idx, base_angles in enumerate(initial_configs):
        print(f"\n\nTesting with initial configuration {config_idx + 1}:")
        print(f"Base angles: {base_angles}")
        
        times_for_scale = []
        angle_differences = []
        pose_differences = []
        
        print(f"\nTesting with perturbation scale: {scale}")
        for i in range(n_samples):
            random_angles = base_angles + np.random.normal(0, scale, size=len(base_angles))
            current_position, current_rpy = robot.forward_kinematics(random_angles)
            
            target_position = current_position + np.random.normal(0, scale, size=3)
            target_rpy = current_rpy + np.random.normal(0, scale * 0.1, size=3)
            
            start_time = time.time()
            solution = robot.inverse_kinematics(
                target_position, target_rpy, random_angles)
            end_time = time.time()
            
            # Get final pose from solution
            final_position, final_rpy = robot.forward_kinematics(solution)
            
            # Calculate pose differences
            position_error = target_position - final_position
            orientation_error = np.array(target_rpy) - np.array(final_rpy)
            pose_error = np.concatenate([position_error, orientation_error])
            pose_differences.append(pose_error)
            
            execution_time = (end_time - start_time) * 1000
            times_for_scale.append(execution_time)
            
            # Calculate joint angle differences properly
            angle_diff = np.array([angle_difference(s, r) for s, r in zip(solution, random_angles)])
            angle_differences.append(angle_diff)
            
            if i % 10 == 0:
                print(f"\nSample {i}:")
                print(f"Execution time: {execution_time:.2f} ms")
                print(f"Initial angles: {random_angles}")
                print(f"Solution angles: {solution}")
                print(f"Joint differences (degrees): {angle_diff}")
                print(f"Position error magnitude: {np.linalg.norm(position_error):.8f} meters")
                print(f"Orientation error magnitude: {np.linalg.norm(orientation_error):.8f} radians")
        
        # Calculate statistics for this configuration
        times_array = np.array(times_for_scale)
        angle_differences_array = np.array(angle_differences)
        pose_differences_array = np.array(pose_differences)
        
        print(f"\nStatistics for configuration {config_idx + 1}:")
        print("\nTiming Statistics:")
        print(f"Mean execution time: {np.mean(times_array):.2f} ms")
        print(f"Median execution time: {np.median(times_array):.2f} ms")
        
        print("\nJoint Angle Difference Statistics:")
        print(f"Mean joint differences: {np.mean(angle_differences_array, axis=0)}")
        print(f"Max joint differences: {np.max(angle_differences_array, axis=0)}")
        print(f"Overall max difference: {np.max(angle_differences_array):.4f} degrees")
        
        print("\nPose Error Statistics:")
        print(f"Mean position error: {np.mean(np.linalg.norm(pose_differences_array[:, :3], axis=1)):.8f} meters")
        print(f"Mean orientation error: {np.mean(np.linalg.norm(pose_differences_array[:, 3:], axis=1)):.8f} radians")
        print(f"Max position error: {np.max(np.linalg.norm(pose_differences_array[:, :3], axis=1)):.8f} meters")
        print(f"Max orientation error: {np.max(np.linalg.norm(pose_differences_array[:, 3:], axis=1)):.8f} radians")