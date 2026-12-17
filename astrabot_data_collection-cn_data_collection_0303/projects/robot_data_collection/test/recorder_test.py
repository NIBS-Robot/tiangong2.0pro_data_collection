"""
Test suite for LeRobotDatasetRecorder

This test suite covers:
1. Basic recorder initialization and configuration
2. Frame addition with random image and action data
3. Episode saving with different quality labels
4. Dataset creation and local structure verification
5. Resume from existing dataset functionality
6. Cleanup of test datasets

Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-09-23
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import Dict

# Import the recorder and related dependencies
from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder
from robot_common.data_types import (
    DatasetEpisodeQuality,
    FeatureType,
    ActionType,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)


def log(message: str):
    """Convenience function for logging messages."""
    logging.info(message)


class TestLeRobotDatasetRecorder(unittest.TestCase):
    """Test suite for LeRobotDatasetRecorder functionality."""

    def setUp(self):
        """Set up test environment before each test."""
        # Create temporary directories for testing
        self.old_cwd = os.getcwd()
        self.test_dir = tempfile.mkdtemp(prefix="recorder_test_")
        os.chdir(self.test_dir)
        self.dataset_root = os.path.join(self.test_dir, "test_dataset")
        self.skill_library_path = os.path.join(self.test_dir, "skill_library.yaml")
        self.skill_config_path = os.path.join(self.test_dir, "skill_config.yaml")

        # Create mock skill library
        self._create_mock_skill_library()

        # Create mock skill config
        self._create_mock_skill_config()

        # Test parameters
        self.robot_type = "tiangong2pro"  # Use the remaining robot configuration for testing
        self.task_id = "test_task"
        self.repo_id = "test/test_dataset"

        log(f"Test setup complete. Test directory: {self.test_dir}")

    def tearDown(self):
        """Clean up after each test."""
        os.chdir(self.old_cwd)
        # Clean up test directories
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        log(f"Test cleanup complete. Removed: {self.test_dir}")

    def _create_mock_skill_library(self):
        """Create a mock skill library directory with individual skill YAML files."""
        # Create skill library directory
        skill_lib_dir = Path(self.skill_library_path)
        skill_lib_dir.mkdir(parents=True, exist_ok=True)

        # Create individual skill files
        pick_skill = {
            "skill_id": "pick_object",
            "instruction": "Pick up an object",
            "description": "Pick up an object from the table",
            "parameters": {},
        }

        place_skill = {
            "skill_id": "place_object",
            "instruction": "Place an object",
            "description": "Place an object on the table",
            "parameters": {},
        }

        # Write individual skill files
        with open(skill_lib_dir / "pick_object.yaml", "w") as f:
            yaml.dump(pick_skill, f)

        with open(skill_lib_dir / "place_object.yaml", "w") as f:
            yaml.dump(place_skill, f)

    def _create_mock_skill_config(self):
        """Create a mock skill configuration YAML file."""
        skill_config = {
            "skill_ids": ["pick_object", "place_object"],
            "task_description": "Pick and place task",
        }

        with open(self.skill_config_path, "w") as f:
            yaml.dump(skill_config, f)

    def _generate_random_observation(
        self, recorder: LeRobotDatasetRecorder
    ) -> Dict[str, np.ndarray]:
        """Generate random observation data matching the robot configuration."""
        obs_dict = {}

        # Generate data for each feature in the robot configuration
        for feature_name, feature_meta in recorder.raw_features.items():
            if feature_meta.dtype == FeatureType.VISUAL:
                # Generate random image data
                obs_dict[feature_name] = np.random.randint(
                    0, 255, size=feature_meta.shape, dtype=np.uint8
                ).flatten()  # Flatten as expected by recorder
            elif feature_meta.dtype == FeatureType.STATE:
                # Generate random state data
                obs_dict[feature_name] = (
                    np.random.randn(*feature_meta.shape).astype(np.float32).flatten()
                )
            elif feature_meta.dtype in [ActionType.POSE_GRIPPER, ActionType.POSE]:
                # Generate random action data
                obs_dict[feature_name] = (
                    np.random.randn(*feature_meta.shape).astype(np.float32).flatten()
                )

        return obs_dict

    def test_recorder_initialization(self):
        """Test basic recorder initialization."""
        log("\n=== Testing Recorder Initialization ===")

        recorder = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,  # Create new dataset
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,  # Disable live upload for testing
            video_encode_method="cv2",  # Use cv2 as requested
            image_writer_threads=4,  # Ensure image writer is initialized
        )

        # Verify initialization
        self.assertEqual(recorder.robot_type, self.robot_type)
        self.assertEqual(recorder.task_id, self.task_id)
        self.assertEqual(recorder.episode_count, 0)
        self.assertEqual(recorder.episode_saved, 0)
        self.assertFalse(recorder.episode_start)
        self.assertFalse(recorder.pending_save_episode)

        # Verify skill configuration loaded
        self.assertEqual(recorder.skill_ids, ["pick_object", "place_object"])

        log("✓ Recorder initialization successful")

        # Cleanup
        recorder.cleanup()

    def test_add_frame_and_save_episode(self):
        """Test adding frames and saving episodes."""
        log("\n=== Testing Add Frame and Save Episode ===")

        recorder = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            # Set initial skill
            recorder.set_current_skill("pick_object", "Pick up the object")

            # Start recording
            recording_state = recorder.toggle_recording()
            self.assertTrue(recording_state)
            self.assertTrue(recorder.episode_start)
            self.assertEqual(recorder.episode_count, 1)

            # Add multiple frames
            num_frames = 10
            for i in range(num_frames):
                obs_dict = self._generate_random_observation(recorder)
                recorder.add_frame(obs_dict)
                log(f"  Added frame {i + 1}/{num_frames}")

            # Verify frame count
            self.assertEqual(recorder.episode_frame_count, num_frames)

            # Change skill mid-episode
            recorder.set_current_skill("place_object", "Place the object")

            # Add more frames
            for i in range(5):
                obs_dict = self._generate_random_observation(recorder)
                recorder.add_frame(obs_dict)

            self.assertEqual(recorder.episode_frame_count, num_frames + 5)

            # Stop recording
            recording_state = recorder.toggle_recording()
            self.assertFalse(recording_state)
            self.assertFalse(recorder.episode_start)
            self.assertTrue(recorder.pending_save_episode)

            # Save episode with quality label
            recorder.save_episode(DatasetEpisodeQuality.SMOOTH)

            # Verify episode saved
            self.assertEqual(recorder.episode_saved, 1)
            self.assertFalse(recorder.pending_save_episode)
            self.assertEqual(recorder.episode_frame_count, 0)

            log("✓ Add frame and save episode successful")

        finally:
            recorder.cleanup()

    def test_recorder_writes_only_pose_dataset(self):
        """Recorder should create one dataset with 10D pose actions."""
        log("\n=== Testing Pose-Action Recording ===")
        recorder = None

        try:
            recorder = LeRobotDatasetRecorder(
                robot_type="tiangong2pro",
                root=None,
                skill_config_path=self.skill_config_path,
                skill_library_path=self.skill_library_path,
                task_id=self.task_id,
                repo_id=self.repo_id,
                live_upload=False,
                video_encode_method="cv2",
                image_writer_threads=0,
            )

            self.assertTrue(str(recorder.dataset.root).endswith("_pose"))
            self.assertEqual(recorder.dataset.features["action_left"]["shape"], (10,))
            self.assertEqual(recorder.dataset.features["action_right"]["shape"], (10,))

            recorder.set_current_skill("pick_object", "Pose-action test")
            recorder.toggle_recording()
            recorder.add_frame(self._generate_random_observation(recorder))

            self.assertEqual(
                recorder.dataset.episode_buffer["action_left"][0].shape, (10,)
            )
            self.assertEqual(
                recorder.dataset.episode_buffer["action_right"][0].shape, (10,)
            )

            recorder.toggle_recording()
            recorder.save_episode(DatasetEpisodeQuality.SMOOTH)
            self.assertEqual(recorder.episode_saved, 1)
            self.assertFalse(recorder.pending_save_episode)
        finally:
            if recorder is not None:
                recorder.cleanup()

    def test_different_quality_labels(self):
        """Test saving episodes with different quality labels."""
        log("\n=== Testing Different Quality Labels ===")

        recorder = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            quality_labels = [
                DatasetEpisodeQuality.SMOOTH,
                DatasetEpisodeQuality.CORRECTED,
                DatasetEpisodeQuality.FAILED,
            ]

            for i, quality in enumerate(quality_labels):
                log(f"  Testing quality: {quality}")

                # Set skill and start recording
                recorder.set_current_skill("pick_object", f"Test episode {i + 1}")
                recorder.toggle_recording()

                # Add frames
                for _ in range(5):
                    obs_dict = self._generate_random_observation(recorder)
                    recorder.add_frame(obs_dict)

                # Stop recording and save with specific quality
                recorder.toggle_recording()
                recorder.save_episode(quality)

                # Verify save
                self.assertEqual(recorder.episode_saved, i + 1)

            log("✓ Different quality labels test successful")

        finally:
            recorder.cleanup()

    def test_abort_episode(self):
        """Test aborting an episode."""
        log("\n=== Testing Episode Abort ===")

        recorder = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            # Start and stop recording without adding frames
            recorder.set_current_skill("pick_object", "Test abort")
            recorder.toggle_recording()
            recorder.toggle_recording()  # Stop without frames

            # Should not have pending episode (auto-aborted)
            self.assertFalse(recorder.pending_save_episode)
            self.assertEqual(recorder.episode_count, 0)

            # Test explicit abort
            recorder.set_current_skill("pick_object", "Test explicit abort")
            recorder.toggle_recording()

            # Add some frames
            for _ in range(3):
                obs_dict = self._generate_random_observation(recorder)
                recorder.add_frame(obs_dict)

            recorder.toggle_recording()

            # Abort the episode
            recorder.save_episode(DatasetEpisodeQuality.ABORT)

            # Verify abort
            self.assertEqual(recorder.episode_saved, 0)
            self.assertFalse(recorder.pending_save_episode)

            log("✓ Episode abort test successful")

        finally:
            recorder.cleanup()

    def test_dataset_creation_and_structure(self):
        """Test dataset creation and verify local structure."""
        log("\n=== Testing Dataset Creation and Structure ===")

        recorder = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            # Record a complete episode
            recorder.set_current_skill("pick_object", "Test dataset structure")
            recorder.toggle_recording()

            # Add frames
            for _ in range(8):
                obs_dict = self._generate_random_observation(recorder)
                recorder.add_frame(obs_dict)

            recorder.toggle_recording()
            recorder.save_episode(DatasetEpisodeQuality.SMOOTH)

            # Verify dataset structure
            dataset_root = recorder.dataset.root
            log(f"  Dataset root: {dataset_root}")
            log(f"  Dataset root exists: {os.path.exists(dataset_root)}")

            if os.path.exists(dataset_root):
                log("  Contents of dataset root:")
                for item in os.listdir(dataset_root):
                    log(f"    - {item}")

            self.assertTrue(os.path.exists(dataset_root))

            # Check for essential files - meta.json might be in different location
            meta_file = os.path.join(dataset_root, "meta/episodes.jsonl")
            info_file = os.path.join(
                dataset_root, "meta/info.json"
            )  # Alternative location
            log(f"  Checking meta.json: {os.path.exists(meta_file)}")
            log(f"  Checking info.json: {os.path.exists(info_file)}")

            # Accept either meta.json or info.json as valid
            has_metadata = os.path.exists(meta_file) or os.path.exists(info_file)
            self.assertTrue(has_metadata, "meta.json or info.json should exist")

            # Check for data files
            data_dir = os.path.join(dataset_root, "data")
            if os.path.exists(data_dir):
                log(f"  Data directory exists: {data_dir}")
                # List contents for verification
                for item in os.listdir(data_dir):
                    log(f"    - {item}")

            skill_dir = os.path.join(dataset_root, "meta/skills")
            log(f"  Checking skill directory: {os.path.exists(skill_dir)}")

            # Assert skill directory exists and is not empty
            self.assertTrue(os.path.exists(skill_dir), "Skill directory should exist")
            self.assertTrue(
                os.path.isdir(skill_dir), "Skill path should be a directory"
            )

            skill_files = os.listdir(skill_dir) if os.path.exists(skill_dir) else []
            self.assertTrue(len(skill_files) > 0, "Skill directory should not be empty")

            log(f"  Contents of skill directory ({len(skill_files)} files):")
            for item in skill_files:
                log(f"    - {item}")
                # Assert that skill files are YAML files
                self.assertTrue(
                    item.endswith(".yaml"), f"Skill file {item} should be a .yaml file"
                )

            log("✓ Dataset creation and structure test successful")

        finally:
            recorder.cleanup()

    def test_resume_from_existing_dataset(self):
        """Test resuming from an existing dataset."""
        log("\n=== Testing Resume from Existing Dataset ===")

        # First, create a dataset with some episodes
        log("  Creating initial dataset...")
        recorder1 = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=None,
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            # Record first episode
            recorder1.set_current_skill("pick_object", "Initial episode")
            recorder1.toggle_recording()

            for _ in range(5):
                obs_dict = self._generate_random_observation(recorder1)
                recorder1.add_frame(obs_dict)

            recorder1.toggle_recording()
            recorder1.save_episode(DatasetEpisodeQuality.SMOOTH)

            # Get the dataset root path
            dataset_root = recorder1.dataset.root
            initial_episodes = recorder1.episode_saved

            log(f"  Initial dataset created with {initial_episodes} episodes")

        finally:
            recorder1.cleanup()

        # Now resume from the existing dataset
        log("  Resuming from existing dataset...")
        recorder2 = LeRobotDatasetRecorder(
            robot_type=self.robot_type,
            root=str(dataset_root),  # Resume from existing dataset
            skill_config_path=self.skill_config_path,
            skill_library_path=self.skill_library_path,
            task_id=self.task_id,
            repo_id=self.repo_id,
            live_upload=False,
            video_encode_method="cv2",
            image_writer_threads=4,
        )

        try:
            # Verify resumed state
            self.assertEqual(recorder2.episode_saved, initial_episodes)
            self.assertEqual(recorder2.episode_count, initial_episodes)

            # Add another episode
            recorder2.set_current_skill("place_object", "Resumed episode")
            recorder2.toggle_recording()

            for _ in range(3):
                obs_dict = self._generate_random_observation(recorder2)
                recorder2.add_frame(obs_dict)

            recorder2.toggle_recording()
            recorder2.save_episode(DatasetEpisodeQuality.CORRECTED)

            # Verify new episode added
            self.assertEqual(recorder2.episode_saved, initial_episodes + 1)

            log("✓ Resume from existing dataset test successful")

        finally:
            recorder2.cleanup()


def run_tests():
    """Run all tests with proper setup and cleanup."""
    log("Starting LeRobotDatasetRecorder Test Suite")
    log("=" * 50)

    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestLeRobotDatasetRecorder)

    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # log summary
    log("\n" + "=" * 50)
    if result.wasSuccessful():
        log("✅ All tests passed successfully!")
    else:
        log("❌ Some tests failed:")
        for failure in result.failures:
            log(f"  FAIL: {failure[0]}")
        for error in result.errors:
            log(f"  ERROR: {error[0]}")

    log(f"Tests run: {result.testsRun}")
    log(f"Failures: {len(result.failures)}")
    log(f"Errors: {len(result.errors)}")

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
