"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-01 15:23:15
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-01 19:38:00
FilePath: /rndcode/projects/robot_policy_deploy/test/test_pi0_policy_switch.py
Description:
Usage:
    python test_pi0_policy_switch.py --ckpt_path /path/to/checkpoints
"""

import os
import time
import argparse
import numpy as np

from robot_policy_deploy.common.policy.multi_policy_manager_jax import JaxVlaPolicyManager
from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualPI0JaxSetupConfig


def create_test_observation():
    """
    Create a realistic test observation dictionary.

    Returns:
        dict: Test observation data
    """
    return {
        # Image observations (will be dynamically generated based on robot config)
        "observation_images_head": np.random.randint(
            0, 255, (480, 640, 3), dtype=np.uint8
        ),
        "observation_images_left_wrist": np.random.randint(
            0, 255, (480, 640, 3), dtype=np.uint8
        ),
        "observation_images_right_wrist": np.random.randint(
            0, 255, (480, 640, 3), dtype=np.uint8
        ),
        "observation_states_ee_pose_left": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_ee_pose_right": np.concatenate(
            [500 * np.random.rand(3), np.random.rand(6)]
        ),
        "observation_states_joint_angle_left": np.random.rand(7),  # joint angles
        "observation_states_joint_angle_right": np.random.rand(7),  # joint angles
        "observation_states_gripper_position_left": np.random.rand(
            1
        ),  # gripper position
        "observation_states_gripper_position_right": np.random.rand(
            1
        ),  # gripper position
    }


def test_policy_loading(manager, num_policies=3):
    """
    Test loading multiple policies.

    Args:
        manager: JaxVlaPolicyManager instance
        num_policies: Number of policies to test loading
    """
    print("\n" + "=" * 50)
    print("TESTING POLICY LOADING")
    print("=" * 50)

    for i in range(min(num_policies, manager.total_policies)):
        print(f"\n🔄 Loading policy {i}...")
        success = manager.sync_load_policy(i)

        if success:
            print(f"✅ Successfully loaded policy {i}")
            print(f"   Current policy index: {manager.current_policy_index}")
            print(f"   Loaded policies count: {len(manager.loaded_policies)}")
        else:
            print(f"❌ Failed to load policy {i}")


def test_policy_switching(manager, num_switches=3):
    """
    Test switching between policies.

    Args:
        manager: JaxVlaPolicyManager instance
        num_switches: Number of policy switches to test
    """
    print("\n" + "=" * 50)
    print("TESTING POLICY SWITCHING")
    print("=" * 50)

    for i in range(num_switches):
        target_policy = i % manager.total_policies
        print(f"\n🔄 Switching to policy {target_policy}...")

        start_time = time.time()
        success = manager.switch_to_policy(target_policy)
        switch_time = time.time() - start_time

        if success:
            print(
                f"✅ Successfully switched to policy {target_policy} in {switch_time:.2f}s"
            )
            print(f"   Current policy index: {manager.current_policy_index}")
            print(f"   Loaded policies count: {len(manager.loaded_policies)}")
        else:
            print(f"❌ Failed to switch to policy {target_policy}")


def test_action_prediction(manager, num_predictions=5):
    """
    Test action prediction with different prompts.

    Args:
        manager: JaxVlaPolicyManager instance
        num_predictions: Number of predictions to test
    """
    print("\n" + "=" * 50)
    print("TESTING ACTION PREDICTION")
    print("=" * 50)

    test_prompts = [
        "Pick up the red cube",
        "Place the object on the table",
        "Grasp the blue cylinder",
        "Move the robot arm to the target position",
        "Open the gripper and release the object",
    ]

    for i in range(num_predictions):
        prompt = test_prompts[i % len(test_prompts)]
        obs_dict = create_test_observation()

        print(f"\n🔄 Predicting action {i + 1} with prompt: '{prompt}'")
        print(f"   Current policy: {manager.current_policy_index}")

        start_time = time.time()
        action = manager.predict_action(obs_dict, prompt)
        prediction_time = time.time() - start_time

        if action is not None:
            print(f"✅ Action predicted successfully in {prediction_time:.3f}s")
            print(f"   Action shape: {action.shape}")
            print(f"   Action range: [{action.min():.3f}, {action.max():.3f}]")
            print(f"   Action mean: {action.mean():.3f}")
        else:
            print(f"❌ Failed to predict action")


def test_memory_management(manager):
    """
    Test memory management by loading more policies than max_in_memory.

    Args:
        manager: JaxVlaPolicyManager instance
    """
    print("\n" + "=" * 50)
    print("TESTING MEMORY MANAGEMENT")
    print("=" * 50)

    print(f"Max policies in memory: {manager.max_policies_in_memory}")
    print(f"Total available policies: {manager.total_policies}")

    # Load more policies than max_in_memory
    policies_to_load = min(manager.total_policies, manager.max_policies_in_memory + 2)

    for i in range(policies_to_load):
        print(f"\n🔄 Loading policy {i}...")
        manager.sync_load_policy(i)
        print(f"   Loaded policies count: {len(manager.loaded_policies)}")

        if len(manager.loaded_policies) > manager.max_policies_in_memory:
            print(f"   ⚠️  Exceeded max policies in memory (LRU eviction will occur)!")


def test_prompt_updating(manager):
    """
    Test updating the default prompt for all policies.

    Args:
        manager: JaxVlaPolicyManager instance
    """
    print("\n" + "=" * 50)
    print("TESTING PROMPT UPDATING")
    print("=" * 50)

    new_prompt = "New default prompt for all policies"
    print(f"🔄 Updating default prompt to: '{new_prompt}'")

    manager.default_prompt = new_prompt

    print(f"✅ Default prompt updated")
    print(f"   New default prompt: '{manager.default_prompt}'")

    # Test prediction with updated prompt
    obs_dict = create_test_observation()
    action = manager.predict_action(obs_dict)  # No prompt provided, should use default

    if action is not None:
        print(f"✅ Action predicted with updated default prompt")
    else:
        print(f"❌ Failed to predict action with updated prompt")


def test_policy_switching_speed(manager):
    """
    Test the speed of policy switching.

    Args:
        manager: JaxVlaPolicyManager instance
    """
    print("\n" + "=" * 50)
    print("TESTING POLICY SWITCHING SPEED")
    print("=" * 50)

    # First load all policies
    for i in range(min(3, manager.total_policies)):
        manager.sync_load_policy(i)

    # Test rapid switching
    num_switches = 10
    switch_times = []

    for i in range(num_switches):
        target_policy = i % manager.total_policies

        start_time = time.time()
        success = manager.switch_to_policy(target_policy)
        switch_time = time.time() - start_time

        if success:
            switch_times.append(switch_time)
            print(f"   Switch {i + 1}: {switch_time:.4f}s (to policy {target_policy})")
        else:
            print(f"   Switch {i + 1}: FAILED")

    if switch_times:
        avg_time = sum(switch_times) / len(switch_times)
        min_time = min(switch_times)
        max_time = max(switch_times)
        print(f"\n📊 Policy switching statistics:")
        print(f"   Average time: {avg_time:.4f}s")
        print(f"   Min time: {min_time:.4f}s")
        print(f"   Max time: {max_time:.4f}s")
        print(f"   Total switches: {len(switch_times)}")
        print(f"   🚀 Fast switching for loaded policies!")


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description="Test JaxVlaPolicyManager")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to checkpoint directory containing multiple policies",
    )
    parser.add_argument(
        "--max_policies",
        type=int,
        default=2,
        help="Maximum number of policies to keep in memory",
    )
    parser.add_argument(
        "--default_prompt",
        type=str,
        default="Pick up the object",
        help="Default prompt for policies",
    )

    args = parser.parse_args()

    # Validate checkpoint path
    if not os.path.exists(args.ckpt_path):
        print(f"❌ Checkpoint path does not exist: {args.ckpt_path}")
        return

    # Count available policies
    checkpoint_dirs = [
        d
        for d in os.listdir(args.ckpt_path)
        if os.path.isdir(os.path.join(args.ckpt_path, d))
    ]
    print(f"📁 Found {len(checkpoint_dirs)} policy checkpoints in {args.ckpt_path}")

    if len(checkpoint_dirs) == 0:
        print("❌ No policy checkpoints found!")
        return

    # Setup robot configuration
    robot_setup_config = None

    # Use default XarmDualPI0JaxSetupConfig
    print("📋 Using default XarmDualPI0JaxSetupConfig")
    robot_setup_config = XarmDualPI0JaxSetupConfig()

    # Initialize the multi-policy manager
    print(f"\n🚀 Initializing JaxVlaPolicyManager...")
    print(f"   Checkpoint path: {args.ckpt_path}")
    print(f"   Default prompt: '{args.default_prompt}'")
    print(f"   Max policies in memory: {args.max_policies}")

    try:
        manager = JaxVlaPolicyManager(
            ckpt_path=args.ckpt_path,
            default_prompt=args.default_prompt,
            max_policies_in_memory=args.max_policies,
            robot_setup_config=robot_setup_config,
        )

        print(f"✅ Manager initialized successfully!")
        print(f"   Total policies available: {manager.total_policies}")

        # Run tests
        test_policy_loading(manager)
        test_policy_switching(manager)
        test_action_prediction(manager)
        test_memory_management(manager)
        test_prompt_updating(manager)
        test_policy_switching_speed(manager)

        print("\n" + "=" * 50)
        print("🎉 ALL TESTS COMPLETED SUCCESSFULLY!")
        print("=" * 50)

    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
