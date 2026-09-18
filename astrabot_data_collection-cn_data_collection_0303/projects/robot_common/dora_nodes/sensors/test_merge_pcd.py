'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-05 15:10:46
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-08 19:13:19
FilePath: /code/projects/robot_learning/robot_learning/dora_node/sensors/test_merge_pcd.py
Description: A Dora node that collects and merges point clouds from RealSense camera with real colors
'''

from dora import Node
import os
import open3d as o3d
import numpy as np

class PointCloudMerger:
    def __init__(self):
        self.save_dir = os.path.join(os.getcwd(), "saved_pcds")
        os.makedirs(self.save_dir, exist_ok=True)
        self.aligned_dir = os.path.join(os.getcwd(), "aligned_pcds")
        os.makedirs(self.aligned_dir, exist_ok=True)
        print(f"PCD save directory: {self.save_dir}")
        
        # Image resolution (same as in RealSense node)
        self.width = 640
        self.height = 480
        
        # Camera to end effector transformation
        self.camera_to_ee = None
        self.camera_to_base = None
        self.ee_to_base = None

        # should be a list of 4x4 transformation matrices
        self.all_extrinsics = []

        self.intrinsic_matrix = None
        self.distortion_coefficients = None
    
    def save_pcd(self, pcd_array, pcd_colors_array, num_pcd):
        # Save the point cloud and colors
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pcd_array)
        pcd.colors = o3d.utility.Vector3dVector(pcd_colors_array)
        print(f"- 有颜色: {pcd.has_colors()}")
        if not pcd.has_colors():
            print("try save pcd again")
            breakpoint()
        o3d.io.write_point_cloud(os.path.join(self.save_dir, f"pcd_{num_pcd}.ply"), pcd)
        print(f"Saved point cloud to {os.path.join(self.save_dir, f'pcd_{num_pcd}.ply')}")
        return True
    
    def merge_and_save(self, pcds_path):
        # read all pcds in the pcds_path
        pcds = []
        for file in os.listdir(pcds_path):
            if file.endswith(".ply"):
                pcd = o3d.io.read_point_cloud(os.path.join(pcds_path, file))
                pcds.append(pcd)
        ee_poses = [[500, 50, 400, 3.1415926, -0.4, 0, 0], [400, 50, 400, 3.1415926, -0.4, 0, 0]]

        for ee_pose in ee_poses:
            ee_pose = self._pose_to_matrix(ee_pose[:6])
            print(f"ee_pose: {ee_pose}")
            self.all_extrinsics.append(ee_pose @ self.camera_to_ee)
            
        print(f"self.all_extrinsics shape: {len(self.all_extrinsics)}")
        print(f"pcds shape: {len(pcds)}")
        R = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1]
        ]).astype(np.float32)
        # Convert from millimeter to meter (only for the translation part)
        for i in range(len(self.all_extrinsics)):
            # Only scale the translation part (fourth column, first three rows)
            self.all_extrinsics[i][:3, 3] = self.all_extrinsics[i][:3, 3] / 1000.0
            self.all_extrinsics[i][:3, :3] = self.all_extrinsics[i][:3, :3]
            print(f"self.all_extrinsics[i]: {self.all_extrinsics[i]}")
        
        # T_cam2_in_cam1 = np.linalg.inv(self.all_extrinsics[0]) @ self.all_extrinsics[1]
        # print(f"T_cam2_in_cam1: {T_cam2_in_cam1}")
        # pcds[1].transform(T_cam2_in_cam1)
        # merged_pcd = pcds[0] + pcds[1]
        # Apply transformations to each point cloud
        for i, pcd in enumerate(pcds):
            pcd.transform(R.T)
            pcd.transform(self.all_extrinsics[i])
            # 保存每个对齐后的 PCD 供 ICP 使用
            aligned_path = os.path.join(self.aligned_dir, f"aligned_{i:03d}.ply")
            o3d.io.write_point_cloud(aligned_path, pcd)

        merged_pcd = pcds[0]
        for pcd in pcds[1:]:
            merged_pcd += pcd

        o3d.visualization.draw_geometries([merged_pcd])

        o3d.io.write_point_cloud(os.path.join(self.save_dir, f"merged_pcd.ply"), merged_pcd)
        print(f"Saved merged point cloud to {os.path.join(self.save_dir, f'merged_pcd.ply')}")
        
    def merge_icp(self, 
                  pcds_path,
                  voxel_size=0.003):
        # read all pcds in the pcds_path
        pcd_list = []
        num_frames = 0
        for file in os.listdir(pcds_path):
            if file.endswith(".ply"):
                pcd = o3d.io.read_point_cloud(os.path.join(pcds_path, file))
                # downsample pcd to reduce computation
                pcd_down = pcd.voxel_down_sample(voxel_size)
                pcd_down.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
                )
                pcd_list.append(pcd_down)
                num_frames += 1

        # Compute pairwise transformations
        pairwise_transforms = np.zeros((num_frames, num_frames, 4, 4))
        for i in range(num_frames):
            for j in range(i+1, num_frames):
                source = pcd_list[i]
                target = pcd_list[j]
                
                # Multi-scale ICP
                current_transformation = np.eye(4)
                for scale in [4, 2, 1]:
                    iter_voxel_size = voxel_size * scale
                    distance_threshold = iter_voxel_size * 1.5
                    
                    result_icp = o3d.pipelines.registration.registration_icp(
                        source, target,
                        max_correspondence_distance=distance_threshold,
                        init=current_transformation,
                        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
                    )
                    current_transformation = result_icp.transformation
                
                pairwise_transforms[i, j] = current_transformation
                pairwise_transforms[j, i] = np.linalg.inv(current_transformation)

        # Global optimization using pose graph
        pose_graph = o3d.pipelines.registration.PoseGraph()
        for i in range(num_frames):
            pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))

        for i in range(num_frames):
            for j in range(i+1, num_frames):
                if np.linalg.norm(pairwise_transforms[i, j] - np.eye(4)) > 1e-6:
                    pose_graph.edges.append(
                        o3d.pipelines.registration.PoseGraphEdge(
                            i, j, pairwise_transforms[i, j],
                            np.eye(6) * 0.1,  # Information matrix
                            uncertain=False
                        )
                    )

        # Optimize pose graph
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=voxel_size * 1.5,
            edge_prune_threshold=0.55,
            reference_node=0
        )
        o3d.pipelines.registration.global_optimization(
            pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option
        )

        # Apply optimized transformations
        aligned_pcds = []
        for i in range(num_frames):
            pcd = pcd_list[i]
            pcd.transform(pose_graph.nodes[i].pose)
            aligned_pcds.append(pcd)

        # merge all pcds
        merged_pcd = aligned_pcds[0]
        for pcd in aligned_pcds[1:]:
            merged_pcd += pcd

        # downsample merged pcd to reduce computation
        merged_downsampled = merged_pcd.voxel_down_sample(voxel_size)

        # save merged pcd
        o3d.io.write_point_cloud(os.path.join(self.aligned_dir, f"merged_pcd_icp.ply"), merged_downsampled)
        print(f"Saved merged point cloud to 'merged_pcd.ply'")
        return merged_downsampled
    
    def _load_hand_eye_calibration(self, file_path):
        """Load hand-eye calibration from a file"""
        try:
            # Check if file exists
            if not os.path.exists(file_path):
                print(f"[CalibrationNode] Hand-eye calibration file not found: {file_path}")
                return False
                
            # Load calibration data
            import json
            with open(file_path, 'r') as f:
                hand_eye_data = json.load(f)
            
            # Set calibration parameters for JSON format
            try:
                # here the unit is meter
                self.camera_to_ee = np.array(hand_eye_data["transformation_matrix"])
                self.camera_to_ee[:3, 3] = self.camera_to_ee[:3, 3] * 1000 # convert to mm
                self.intrinsic_matrix = np.array(hand_eye_data["camera_matrix"])
                self.distortion_coefficients = np.array(hand_eye_data["distortion_coefficients"])
                print(f"[CalibrationNode] Camera to end-effector: {self.camera_to_ee}")
                print(f"[CalibrationNode] Intrinsic matrix: {self.intrinsic_matrix}")
                print(f"[CalibrationNode] Distortion coefficients: {self.distortion_coefficients}")
            except Exception as e:
                print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
                return False
                
            return True
            
        except Exception as e:
            print(f"[CalibrationNode] Error loading hand-eye calibration: {e}")
            return False

    def _pose_to_matrix(self, pose):
        """Convert a 6D pose [x, y, z, roll, pitch, yaw] to a 4x4 transformation matrix"""
        x, y, z, roll, pitch, yaw = pose[:6]
        
        # Create rotation matrix from Euler angles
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
        
        # Combine rotations
        R = np.dot(Rz, np.dot(Ry, Rx))
        
        # Create transformation matrix
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        
        return T

# Main node
if __name__ == "__main__":
    node = Node()
    pcd_merger = PointCloudMerger()
    num_pcd = 0

    hand_eye_calibration_file = str(os.getenv("HAND_EYE_CALIBRATION_PATH"))
    print(f"[CalibrationNode] Hand-eye calibration file: {hand_eye_calibration_file}")
        
    # Load hand-eye calibration if file exists
    camera_to_ee = None
    ee_to_base = None
    intrinsic_matrix = None
    distortion_coefficients = None
    if os.path.exists(hand_eye_calibration_file):
        pcd_merger._load_hand_eye_calibration(hand_eye_calibration_file)

    current_pcd = None
    current_colors = None
    current_image = None
    current_texture_coords = None
    
    for event in node:
        if event["id"] == "stop":
            break
        
        elif event["id"] == "image":
            # Get the image data
            image_array = event["value"].to_numpy(zero_copy_only=False)
            image_shape = event["metadata"]["shape"]
            current_image = image_array.reshape(image_shape)
        
        elif event["id"] == "pcd":
            # Get the point cloud data
            pcd_array = event["value"].to_numpy(zero_copy_only=False)
            
        elif event["id"] == "pcd_colors":
            # Get the point cloud colors data
            pcd_colors_array = event["value"].to_numpy(zero_copy_only=False)
        
        elif event["id"] == "ee_pose":
            # Get the end effector pose
            ee_pose_array = event["value"].to_numpy(zero_copy_only=False)

        elif event["id"] == "take_pcd":
            print("Received take_pcd event (space key pressed)")
            # Save the current point cloud when space is pressed
            if pcd_array is not None and pcd_colors_array is not None:
                try:
                    success = pcd_merger.save_pcd(pcd_array, pcd_colors_array, num_pcd)
                    if success:
                        num_pcd += 1
                        print(f"Successfully saved point cloud")
                    else:
                        print("Failed to save point cloud")
                except Exception as e:
                    print(f"Error saving point cloud: {e}")
            else:
                print("No point cloud data available to save")
        
        elif event["id"] == "save_extrinsics":
            # Save the extrinsics
            # convert the ee_pose_array to a 4x4 transformation matrix
            pcd_merger.ee_to_base = pcd_merger._pose_to_matrix(ee_pose_array)
            print(f"[CalibrationNode] ee_to_base: {pcd_merger.ee_to_base}")
            pcd_merger.camera_to_base = pcd_merger.ee_to_base @ pcd_merger.camera_to_ee
            pcd_merger.all_extrinsics.append(pcd_merger.camera_to_base)
        
        elif event["id"] == "merge_pcd":
            # Merge and save when ctrl_l is pressed
            pcds_path = pcd_merger.save_dir
            pcd_merger.merge_and_save(pcds_path)

        elif event["id"] == "merge_icp":
            # Merge and save when ctrl_l is pressed
            pcds_path = pcd_merger.aligned_dir
            result = pcd_merger.merge_icp(pcds_path)
