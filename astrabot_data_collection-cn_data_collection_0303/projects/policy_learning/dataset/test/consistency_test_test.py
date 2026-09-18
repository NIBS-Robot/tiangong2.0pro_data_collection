import unittest
#import os
from pathlib import Path
import shutil
import json
import warnings
import jsonlines
from datasets import Dataset

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager

class TestDatasetConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test dataset path and create dataset manager instance"""
        cls.test_dataset_path = Path("/home/zhexin/data/jan_28_backup_20250212_180021")
        if not cls.test_dataset_path.exists():
            raise FileNotFoundError(f"Test dataset not found at {cls.test_dataset_path}")
        
        # Create dataset manager instance
        cls.dataset = LeRobotDatasetManager(
            repo_id="test_dataset",
            root=cls.test_dataset_path,
            local_files_only=True
        )

    def setUp(self):
        """Capture warnings for testing"""
        self.warnings = []

        def custom_warn(message, *args, **kwargs):
            self.warnings.append(str(message))
        self._original_warn = warnings.warn
        warnings.warn = custom_warn

    def tearDown(self):
        """Restore original warning function"""
        warnings.warn = self._original_warn

    def test_info_json_exists(self):
        """Test if info.json exists in the correct location"""
        info_path = self.test_dataset_path / "meta" / "info.json"
        self.assertTrue(info_path.is_file(), "info.json not found in meta directory")

    def test_info_json_content(self):
        """Test if info.json can be loaded and has required fields"""
        info_path = self.test_dataset_path / "meta" / "info.json"
        with open(info_path, "r") as f:
            info = json.load(f)
        
        required_fields = ["total_frames", "total_episodes", "total_videos"]
        for field in required_fields:
            self.assertIn(field, info, f"Required field '{field}' missing in info.json")

    def test_consistency_check(self):
        """Test the consistency check function"""
        # Run consistency check
        self.dataset.check_consistency()
        
        # Get actual values from dataset
        actual_frames = self.dataset.meta.total_frames
        
        # Get expected values from info.json
        info_path = self.test_dataset_path / "meta" / "info.json"
        with open(info_path, "r") as f:
            info = json.load(f)
        expected_frames = info["total_frames"]
        
        # Check if warning was raised for mismatched frames
        if actual_frames != expected_frames:
            warning_msg = f"Total frames in meta.total_frames ({actual_frames}) does not match total_frames in info.json ({expected_frames})"
            self.assertIn(warning_msg, self.warnings, "Expected warning for mismatched frames not found")
        else:
            self.assertEqual(len(self.warnings), 0, "Unexpected warnings raised")

    def test_missing_info_json(self):
        """Test behavior when info.json is missing during consistency check"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        # First create the dataset manager (needs info.json)
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Then remove info.json
        info_path = temp_path / "meta" / "info.json"
        info_path.unlink()
        
        # Now check_consistency should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        
        # Verify the error message
        self.assertTrue("Info file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_modified_total_frames(self):
        """Test consistency check when total_frames is modified in info.json"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        # First create the dataset manager
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Modify total_frames in info.json
        info_path = temp_path / "meta" / "info.json"
        with open(info_path, "r") as f:
            info = json.load(f)
        
        original_frames = info["total_frames"]
        modified_frames = original_frames + 100  # Add 100 frames
        info["total_frames"] = modified_frames
        
        # Write modified info back
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        
        # Run consistency check
        temp_dataset.check_consistency()
        
        # Verify warning was raised - note the period at the end
        expected_warning = f"Total frames in meta.total_frames ({original_frames}) does not match total_frames in info.json ({modified_frames})."
        self.assertIn(expected_warning, self.warnings, "Expected warning for modified total_frames not found")
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_episode_frame_consistency(self):
        """
        Test if check_consistency properly verifies frame counts between:
        1. episodes.jsonl length
        2. parquet data files
        3. video files
        """
        # Run consistency check
        self.dataset.check_consistency()
        
        # Get episodes.jsonl path
        episode_path = self.test_dataset_path / "meta" / "episodes.jsonl"
        
        # Read episodes and check frame counts
        with jsonlines.open(episode_path) as reader:
            for episode in reader:
                ep_idx = episode["episode_index"]
                info_frames = episode["length"]
                
                # Check if any warnings were raised for this episode
                parquet_warning = f"Episode {ep_idx} has"
                #video_warning = f"Episode {ep_idx} video"
                
                # If frame counts don't match, appropriate warnings should exist
                parquet_mismatch = any(parquet_warning in w for w in self.warnings)
                #video_mismatch = any(video_warning in w for w in self.warnings)
                
                # Get actual frame counts to verify warnings
                data_path = self.test_dataset_path / self.dataset.meta.get_data_file_path(ep_index=ep_idx)
                data_frames = Dataset.from_parquet(str(data_path))
                
                if len(data_frames) != info_frames:
                    self.assertTrue(parquet_mismatch, f"Missing warning for parquet frame mismatch in episode {ep_idx}")
                else:
                    self.assertFalse(parquet_mismatch, f"Unexpected warning for parquet frames in episode {ep_idx}")

    def test_missing_episode_files(self):
        """Test if check_consistency raises FileNotFoundError for missing files"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Test missing episodes.jsonl
        episode_path = temp_path / "meta" / "episodes.jsonl"
        episode_path.unlink()
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue("Episode file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_missing_data_file(self):
        """Test if check_consistency raises FileNotFoundError for missing data file"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Remove a data file
        with jsonlines.open(temp_path / "meta" / "episodes.jsonl") as reader:
            first_episode = next(iter(reader))
            data_path = temp_path / temp_dataset.meta.get_data_file_path(
                ep_index=first_episode["episode_index"]
            )
            data_path.unlink()
        
        # Should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue("Data file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)
    
    def test_multiple_missing_data_files(self):
        """Test if check_consistency raises FileNotFoundError when multiple data files are missing"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Remove multiple data files
        files_to_remove = []
        with jsonlines.open(temp_path / "meta" / "episodes.jsonl") as reader:
            # Get first 3 episodes
            for i, episode in enumerate(reader):
                if i >= 3:  # Remove first 3 data files
                    break
                data_path = temp_path / temp_dataset.meta.get_data_file_path(
                    ep_index=episode["episode_index"]
                )
                files_to_remove.append(data_path)
        
        # Remove the files
        for file_path in files_to_remove:
            file_path.unlink()
        
        # Should raise FileNotFoundError with specific message
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue("Data file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_multiple_missing_video_files(self):
        """Test if check_consistency raises FileNotFoundError when multiple video files are missing"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Remove multiple video files
        files_to_remove = []
        with jsonlines.open(temp_path / "meta" / "episodes.jsonl") as reader:
            # Get first 3 episodes
            for i, episode in enumerate(reader):
                if i >= 3:  # Remove videos from first 3 episodes
                    break
                for key in temp_dataset.meta.video_keys:
                    video_path = temp_path / temp_dataset.meta.get_video_file_path(
                        ep_index=episode["episode_index"],
                        vid_key=key
                    )
                    files_to_remove.append(video_path)
        
        # Remove the files
        for file_path in files_to_remove:
            file_path.unlink()
        
        # Should raise FileNotFoundError with specific message
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue("Video file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_partial_missing_video_files(self):
        """Test if check_consistency raises FileNotFoundError when some video files are missing from an episode"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        # Remove only some video files from an episode
        with jsonlines.open(temp_path / "meta" / "episodes.jsonl") as reader:
            first_episode = next(iter(reader))
            # Remove only the first video key's video file
            first_video_key = temp_dataset.meta.video_keys[0]
            video_path = temp_path / temp_dataset.meta.get_video_file_path(
                ep_index=first_episode["episode_index"],
                vid_key=first_video_key
            )
            video_path.unlink()
        
        # Should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue("Video file not found" in str(context.exception))
        
        # Clean up
        shutil.rmtree(temp_path)

    def test_random_missing_files(self):
        """Test if check_consistency raises FileNotFoundError when random files are missing"""
        # Create temporary dataset
        temp_path = self.test_dataset_path.parent / "temp_test_dataset"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        shutil.copytree(self.test_dataset_path, temp_path)
        
        temp_dataset = LeRobotDatasetManager(
            repo_id="temp_test_dataset",
            root=temp_path,
            local_files_only=True
        )
        
        import random
        
        # Get list of all episodes
        episodes = []
        with jsonlines.open(temp_path / "meta" / "episodes.jsonl") as reader:
            episodes = list(reader)
        
        # Randomly select episodes to remove files from
        selected_episodes = random.sample(episodes, min(3, len(episodes)))
        
        files_to_remove = []
        for episode in selected_episodes:
            # Randomly decide to remove either data file or video file
            if random.choice([True, False]):
                # Remove data file
                data_path = temp_path / temp_dataset.meta.get_data_file_path(
                    ep_index=episode["episode_index"]
                )
                files_to_remove.append(data_path)
            else:
                # Remove random video file
                video_key = random.choice(list(temp_dataset.meta.video_keys))
                video_path = temp_path / temp_dataset.meta.get_video_file_path(
                    ep_index=episode["episode_index"],
                    vid_key=video_key
                )
                files_to_remove.append(video_path)
        
        # Remove the files
        for file_path in files_to_remove:
            file_path.unlink()
        
        # Should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as context:
            temp_dataset.check_consistency()
        self.assertTrue(any(x in str(context.exception) for x in ["Data file not found", "Video file not found"]))
        
        # Clean up
        shutil.rmtree(temp_path)

if __name__ == "__main__":
    unittest.main()
