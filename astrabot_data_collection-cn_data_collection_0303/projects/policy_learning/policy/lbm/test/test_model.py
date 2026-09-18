"""
Simple test script for LBM Policy - Forward and Inference only
"""

import torch
import logging
from policy_learning.policy.lbm.lbm_policy_config import LBMPolicyConfig
from policy_learning.policy.lbm.lbm_policy import LBMPolicy
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType
from robot_common.dataset.dataset_utils.utils import init_logging


def test_lbm_policy():
    """Simple test for LBM Policy forward and inference"""
    init_logging()
    logging.info("Testing LBM Policy...")

    # Create configuration
    config = LBMPolicyConfig()
    config.input_features = {
        "observation_images_left": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "observation_images_right": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "head_images": PolicyFeatureMeta(shape=(3, 224, 224), dtype=FeatureType.VISUAL),
        "chest_images": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "observation_states": PolicyFeatureMeta(shape=(34,), dtype=FeatureType.STATE),
    }
    config.output_features = {
        "action": PolicyFeatureMeta(shape=(20,), dtype=FeatureType.ACTION)
    }

    # Check GPU availability and set device
    device = torch.device("cuda:0")
    logging.info(f"Using device: {device}")
    config.device = device.type

    # Initialize policy
    logging.info("Creating LBM Policy...")
    policy = LBMPolicy(config)
    policy = policy.to(device)

    # For testing, fit normalizer with dummy data
    logging.info("Fitting normalizer with dummy data...")
    dummy_data = {
        "action": torch.randn(100, 20).to(device),
        "observation_states": torch.randn(100, 34).to(device),
    }
    policy.normalizer.fit(dummy_data)

    # Create test batch data
    batch_size = 2
    n_obs_steps = 2

    batch = {
        "observation_images_left": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(
            device
        ),
        "observation_images_right": torch.randn(
            batch_size, n_obs_steps, 3, 224, 224
        ).to(device),
        "head_images": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(device),
        "chest_images": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(device),
        "observation_states": torch.randn(batch_size, n_obs_steps, 34).to(device),
        "action": torch.randn(batch_size, 16, 20).to(device),  # chunk_size x action_dim
        "task": ["pick up the cup", "place the cup in the cupboard"],
    }

    # Test forward pass (training)
    logging.info("Testing forward pass...")
    try:
        policy.train()
        # Make a copy of batch since policy.forward() modifies it (pops the task key)
        training_batch = {k: v for k, v in batch.items()}
        loss, _ = policy(training_batch)
        logging.info(f"✅ Forward pass successful! Loss: {loss.item():.6f}")
    except Exception as e:
        logging.error(f"❌ Forward pass failed: {e}")
        return False

    # Test inference
    logging.info("Testing inference...")
    try:
        policy.eval()
        # Create inference batch (remove action but keep task)
        inference_batch = {
            "observation_images_left": batch["observation_images_left"],
            "observation_images_right": batch["observation_images_right"],
            "head_images": batch["head_images"],
            "chest_images": batch["chest_images"],
            "observation_states": batch["observation_states"],
            "task": [
                "pick up the cup",
                "place the cup in the cupboard",
            ],  # task key is still available since we used a copy for training
        }

        with torch.no_grad():
            result = policy.predict_action(inference_batch)

        logging.info(f"✅ Inference successful! Action shape: {result.action.shape}")
    except Exception as e:
        import traceback

        logging.error(f"❌ Inference failed: {e}")
        logging.error(f"Full traceback: {traceback.format_exc()}")
        return False

    logging.info("🎉 All tests passed!")
    return True


if __name__ == "__main__":
    test_lbm_policy()
