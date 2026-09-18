# from dora import Node
# import pyarrow as pa
import rerun as rr
import numpy as np
import os
from rerun_base import RerunBaseNode
from utils.rerun_urdf_logger import URDFLogger
import scipy.spatial.transform as st

class RerunURDFVisNode(RerunBaseNode):
    def __init__(self, name: str, source_topic: str, urdf_path: str):
        super().__init__(name, source_topic)
        self.urdf_logger = self.get_urdf_logger(urdf_path)
        
    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    data = event["value"]
                    self.log_data(self.idx, data, self.name)
                    self.idx += 1
            elif event["id"] == "stop":   
                print("[Server] Exit server dora node.")
                rr.shutdown()
                break
            
    def get_urdf_logger(config: dict):
        """Initialize Rerun with video, joint angles, and transformation matrix views"""
        # rr.init("Robot Visualization", spawn=False)
        
        # Initialize URDF logger
        urdf_path = config.get('urdf_path', None)  # Add this to your config file
        urdf_logger = URDFLogger(urdf_path, root_path="robot")
        urdf_logger.log()
        return urdf_logger
    
    def log_data(self, idx: int, data: np.ndarray, name: str):
        """Log robot state (joint angles and actions)"""
        # Set the time sequence for this frame
        rr.set_time_sequence("frame_idx", idx)
        data = np.array(data[0].as_py())
        if data is not None:
            # Keep track of accumulated transforms
            parent_transforms = {}
            
            for joint_idx, angle in enumerate(data):
                # Build the nested entity path
                if joint_idx == 0:
                    entity_path = "robotworld/xarm_link_base/xarm_link1"
                    parent_path = "robotworld/xarm_link_base"
                else:
                    entity_path = "robotworld/xarm_link_base"
                    for i in range(1, joint_idx + 2):
                        entity_path += f"/xarm_link{i}"
                    parent_path = "".join(entity_path.split("/")[:-1])
                
                # Get base transform from URDF
                start_translation, start_rotation_mat = self.urdf_logger.entity_to_transform[entity_path]
                
                # Get parent transform
                parent_translation = [0, 0, 0]
                parent_rotation = np.eye(3)
                if parent_path in parent_transforms:
                    parent_translation, parent_rotation = parent_transforms[parent_path]
                
                # Create rotation around Z axis by joint angle
                vec = np.array([0, 0, 1]) * angle
                rot = st.Rotation.from_rotvec(vec).as_matrix()
                
                # Combine transforms: parent * base * joint_rotation
                final_rotation = parent_rotation @ start_rotation_mat @ rot if start_rotation_mat is not None else parent_rotation @ rot
                final_translation = parent_translation + (parent_rotation @ start_translation if start_translation is not None else [0, 0, 0])
                
                # Store this transform for children
                parent_transforms[entity_path] = (final_translation, final_rotation)
                
                # Log the transform
                rr.log(
                    entity_path,
                    rr.Transform3D(
                        translation=final_translation,
                        mat3x3=final_rotation
                    ),
                    timeless=False
                )
                
                # Also log raw joint angle for debugging
                rr.log(f"joint_angles/joint_{joint_idx}", rr.Scalar(float(angle)))
            
    
if __name__ == "__main__":
    node = RerunURDFVisNode(name=os.getenv("URDF_NAME"), urdf_path=os.getenv("URDF_PATH"))
    node.run()