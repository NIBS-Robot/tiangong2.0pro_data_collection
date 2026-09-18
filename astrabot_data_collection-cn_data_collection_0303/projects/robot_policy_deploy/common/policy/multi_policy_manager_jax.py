"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-07-28 18:41:07
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-07-28 18:42:14
FilePath: /code/projects/robot_policy_deploy/common/multi_policy_manager_jax.py
Description: Multi-policy manager for JAX-based Pi0 policies using efficient wrapper management.
This module provides a manager for loading and switching between multiple Pi0 JAX policies,
using efficient memory management and fast switching.
"""

import os
import pathlib
import time
import threading
import numpy as np
from typing import Dict, Any, Optional

from robot_policy_deploy.common.policy.deploy_policy_pi0 import Pi0DeployPolicyWrapper
from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
from robot_common.data_types import FeatureType

# Import JAX for memory management
try:
    import jax

    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    print("Warning: JAX not available, memory cleanup will be limited")


def clear_gpu_memory():
    """Clear both JAX and CUDA GPU memory."""
    import gc

    # Force garbage collection multiple times
    for _ in range(3):
        gc.collect()

    # Clear JAX memory
    if JAX_AVAILABLE:
        try:
            jax.clear_caches()
            print("🧹 Cleared JAX memory cache")
        except Exception as e:
            print(f"⚠️  Failed to clear JAX memory: {e}")

    # Clear CUDA memory if available
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("🧹 Cleared CUDA memory cache")
    except ImportError:
        pass


def get_gpu_memory_info():
    """Get GPU memory information."""
    try:
        import torch

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved() / (1024**3)  # GB
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            available = total - allocated
            return {
                "allocated_gb": allocated,
                "reserved_gb": reserved,
                "available_gb": available,
                "total_gb": total,
            }
    except ImportError:
        pass
    return None


class JaxVlaPolicyManager:
    """
    Multi-policy manager for JAX-based Pi0 policies using efficient wrapper management.

    This class manages multiple Pi0 JAX policies by:
    - Loading Pi0DeployPolicyWrapper instances on demand
    - Using LRU caching to manage memory usage
    - Fast switching between loaded policies
    """

    def __init__(
        self,
        ckpt_path,
        default_prompt,
        max_policies_in_memory=2,  # Conservative default
        robot_setup_config=None,
    ):
        """
        Initialize the multi-policy manager.

        Args:
            ckpt_path: Path to checkpoint directory containing multiple policy checkpoints
            default_prompt: Default prompt for policies
            max_policies_in_memory: Maximum number of policies to keep in memory
            robot_setup_config: Robot setup configuration for data processing
        """
        self.ckpt_path = ckpt_path
        self.default_prompt = default_prompt
        self.max_policies_in_memory = max_policies_in_memory
        self.robot_setup_config = robot_setup_config

        # Get all checkpoint directories
        self.checkpoint_dirs = [
            d
            for d in os.listdir(ckpt_path)
            if os.path.isdir(os.path.join(ckpt_path, d))
        ]
        self.total_policies = len(self.checkpoint_dirs)

        # Policy management
        self.loaded_policies = {}  # {index: Pi0DeployPolicyWrapper}
        self.current_policy_index = None
        self.load_order = []  # Track loading order for LRU eviction

        # Thread safety
        self.policy_lock = threading.Lock()

        print(
            f"Found {self.total_policies} policies, max {max_policies_in_memory} policies in memory"
        )

        # Clear memory on initialization
        clear_gpu_memory()

    def _load_policy_wrapper(self, policy_index):
        """Load a Pi0DeployPolicyWrapper for the specified policy."""
        if policy_index in self.loaded_policies:
            return  # Already loaded

        print(f"🔄 Loading policy wrapper {policy_index}...")
        start_time = time.time()

        checkpoint_dir = (
            pathlib.Path(self.ckpt_path) / self.checkpoint_dirs[policy_index]
        )

        try:
            # Create the policy wrapper directly
            wrapper = Pi0DeployPolicyWrapper(
                cfg=Pi0JaxConfig(),
                checkpoint_dir=checkpoint_dir,
                robot_setup_config=self.robot_setup_config,
                default_prompt=self.default_prompt,
            )

            # Warmup the wrapper to trigger JAX compilation
            self._warmup_wrapper(wrapper)

            # Store in cache
            self.loaded_policies[policy_index] = wrapper

            # Update load order for LRU
            if policy_index in self.load_order:
                self.load_order.remove(policy_index)
            self.load_order.append(policy_index)

            # Manage memory if needed
            self._manage_memory()

            load_time = time.time() - start_time
            print(f"✅ Loaded policy wrapper {policy_index} in {load_time:.2f}s")

        except Exception as e:
            print(f"❌ Failed to load policy wrapper {policy_index}: {e}")
            clear_gpu_memory()
            raise e

    def _warmup_wrapper(self, wrapper):
        """Warmup a wrapper to trigger JAX compilation."""
        print("🔥 Warming up policy wrapper...")
        start_time = time.time()

        # Create dynamic test observation based on robot config
        test_obs_dict = {
            "observation_states_ee_pose_left": np.concatenate(
                [500 * np.random.rand(3), np.random.rand(6)]
            ),
            "observation_states_ee_pose_right": np.concatenate(
                [500 * np.random.rand(3), np.random.rand(6)]
            ),
            "observation_states_joint_angle_left": np.random.rand(7),
            "observation_states_joint_angle_right": np.random.rand(7),
            "observation_states_gripper_position_left": np.random.rand(1),
            "observation_states_gripper_position_right": np.random.rand(1),
        }

        # Add dynamic image observations based on robot config
        if self.robot_setup_config and hasattr(self.robot_setup_config, "robot"):
            features = self.robot_setup_config.robot._obs_features
            for key, feature_info in features.items():
                if (
                    feature_info.dtype == FeatureType.VISUAL
                    or feature_info.dtype == FeatureType.IMAGE
                    or feature_info.dtype == FeatureType.VIDEO
                ):
                    test_obs_dict[key] = np.random.randint(
                        0, 255, (480, 640, 3), dtype=np.uint8
                    )

        # Run warmup prediction to trigger JAX compilation
        try:
            wrapper.predict_action(test_obs_dict, "warmup test")
            warmup_time = time.time() - start_time
            print(f"🔥 Wrapper warmed up in {warmup_time:.2f}s")
        except Exception as e:
            print(f"⚠️  Warmup failed: {e}")

    def _manage_memory(self):
        """Manage memory using LRU eviction."""
        while len(self.loaded_policies) > self.max_policies_in_memory:
            # Remove the least recently used policy
            lru_policy = self.load_order.pop(0)
            if lru_policy in self.loaded_policies:
                del self.loaded_policies[lru_policy]
                print(f"🗑️  Evicted policy {lru_policy} (LRU)")
                clear_gpu_memory()

    def sync_load_policy(self, policy_index):
        """Synchronously load and switch to a policy."""
        if policy_index >= self.total_policies:
            print(f"⚠️ Policy index {policy_index} out of range")
            return False

        print(f"🔄 Loading policy {policy_index}...")
        start_time = time.time()

        try:
            with self.policy_lock:
                # Load wrapper if not cached
                if policy_index not in self.loaded_policies:
                    self._load_policy_wrapper(policy_index)

                # Switch to this policy
                self.current_policy_index = policy_index

                # Update load order for LRU
                if policy_index in self.load_order:
                    self.load_order.remove(policy_index)
                self.load_order.append(policy_index)

            load_time = time.time() - start_time
            print(f"✅ Loaded policy {policy_index} in {load_time:.2f}s")

            return True

        except Exception as e:
            print(f"❌ Failed to load policy {policy_index}: {e}")
            clear_gpu_memory()
            return False

    def switch_to_policy(self, policy_index):
        """Switch to specified policy (fast if already loaded)."""
        if policy_index >= self.total_policies:
            print(f"⚠️ Policy index {policy_index} out of range")
            return False

        start_time = time.time()

        try:
            with self.policy_lock:
                # Load wrapper if not cached
                if policy_index not in self.loaded_policies:
                    self._load_policy_wrapper(policy_index)

                # Switch to this policy
                self.current_policy_index = policy_index

                # Update load order for LRU
                if policy_index in self.load_order:
                    self.load_order.remove(policy_index)
                self.load_order.append(policy_index)

            switch_time = time.time() - start_time
            print(f"✅ Switched to policy {policy_index} in {switch_time:.4f}s")

            return True

        except Exception as e:
            print(f"❌ Failed to switch to policy {policy_index}: {e}")
            return False

    def predict_action(self, obs_dict: Dict[str, Any], prompt: Optional[str] = None):
        """Predict action using current policy."""
        if self.current_policy_index is None:
            print("❌ No policy currently loaded")
            return None

        if self.current_policy_index not in self.loaded_policies:
            print("❌ Current policy not loaded")
            return None

        try:
            # Use the current wrapper's predict_action
            current_wrapper = self.loaded_policies[self.current_policy_index]
            return current_wrapper.predict_action(obs_dict, prompt)
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return None

    def get_current_policy(self):
        """Get current policy index."""
        return self.current_policy_index

    def clear_all_memory(self):
        """Clear all cached policies and memory."""
        print("🧹 Clearing all policies and memory...")

        with self.policy_lock:
            self.loaded_policies.clear()
            self.load_order.clear()
            self.current_policy_index = None

        clear_gpu_memory()
        print("✅ All memory cleared")

    def get_memory_info(self):
        """Get current memory usage information"""
        import psutil

        memory = psutil.virtual_memory()
        gpu_info = get_gpu_memory_info()

        info = {
            "system_memory_percent": memory.percent,
            "system_memory_available_gb": memory.available / (1024**3),
            "loaded_policies_count": len(self.loaded_policies),
            "current_policy_index": self.current_policy_index,
        }

        if gpu_info:
            info.update(gpu_info)

        return info

    def check_memory_safe(self):
        """Check if it's safe to load another policy."""
        memory_info = self.get_memory_info()

        if memory_info["system_memory_percent"] > 90:
            print(
                f"⚠️  High system memory usage: {memory_info['system_memory_percent']:.1f}%"
            )
            return False

        if len(self.loaded_policies) >= self.max_policies_in_memory:
            print(
                f"⚠️  At max policies limit: {len(self.loaded_policies)}/{self.max_policies_in_memory}"
            )
            # This is OK - we'll use LRU eviction

        return True

    @property
    def loaded_policies_count(self):
        """Get count of loaded policies."""
        return len(self.loaded_policies)
