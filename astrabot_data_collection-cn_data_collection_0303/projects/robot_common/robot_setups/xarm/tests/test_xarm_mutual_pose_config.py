import torch
from robot_common.constants import (
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
)
from robot_common.data_transform.utils import keys_affected_after_transform
from robot_common.robot_setups.xarm.xarm_data_configs import XarmDualMutualRelativePoseDataCfg



def test_xarm_mutual_pose_config():
    config = XarmDualMutualRelativePoseDataCfg()
    
    dummy_batched_dataset_data = {
        f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": torch.randn(5, 2, 9),
        f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": torch.randn(5, 2, 9),
        f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": torch.randn(1, 2, 1),
        f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": torch.randn(1, 2, 1),
        # f"{ACTION}_{LEFT_SUFFIX}": torch.randn(50, 9),
        # f"{ACTION}_{RIGHT_SUFFIX}": torch.randn(50, 9),
    }
    
    transformed_dataset_data = config.dataset_postprocessor(dummy_batched_dataset_data)
    print("- Batched dataset data:")
    for key, value in transformed_dataset_data.items():
        print(f"{key}: {value.shape}")
    
    
    dummy_unbatched_dataset_data = {
        f"{OBS_STATE_POSE}_{LEFT_SUFFIX}": torch.randn(2, 9),
        f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}": torch.randn(2, 9),
        f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}": torch.randn(2, 1),
        f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}": torch.randn(2, 1),
        # f"{ACTION}_{LEFT_SUFFIX}": torch.randn(50, 9),
        # f"{ACTION}_{RIGHT_SUFFIX}": torch.randn(50, 9),
    }
    
    transformed_dataset_data = config.dataset_postprocessor(dummy_unbatched_dataset_data)
    print("- Unbatched dataset data:")
    for key, value in transformed_dataset_data.items():
        print(f"{key}: {value.shape}")
    
    keys_affected = keys_affected_after_transform(config.dataset_postprocessor)
    print("- Keys affected:")
    for key in keys_affected:
        print(f"{key}")
        
    from hashlib import sha256
    import draccus
            
    # Convert the self.dataset_postprocess to a hashable object.
    with draccus.config_type("json"):
        # print(draccus.dump(config.dataset_postprocessor))
        dataset_postprocess_hash = sha256(draccus.dump(config.dataset_postprocessor).encode()).hexdigest()
        print(f"- Dataset postprocess hash: {dataset_postprocess_hash}")


if __name__ == "__main__":
    test_xarm_mutual_pose_config()