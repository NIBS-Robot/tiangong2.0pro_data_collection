import unittest
import argparse
import random
from pathlib import Path
from robot_learning.dataset.dataset_sampler import SkillSegmentSampler
from robot_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset

class TestSkillSegmentSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Get the root path from the global variable set in main
        cls.root = Path(TestSkillSegmentSampler.dataset_root)
        cls.repo_id = "test_dataset"  # This can be any string as we're using local files
        
        # Create dataset
        cls.dataset = LeRobotSingleDataset(
            repo_id=cls.repo_id,
            root=cls.root,
            load_prompt=True,
            load_additional_info=True
        )

    def test_skill_segment_sampling(self):
        # Get a skill ID from the first episode's skill sequence
        first_episode = self.dataset.meta.episodes[0]
        target_skill_id = first_episode["skill_sequence"][1]  # Take second skill as example
        
        # Create sampler for this skill
        sampler = SkillSegmentSampler(
            dataset=self.dataset,
            target_skill_id=target_skill_id,
            acceptable_statuses=["success"]  # Include more statuses for testing
        )
        
        # Make sure sampler found some frames
        self.assertGreater(len(sampler), 0, "Sampler should have found frames for the target skill")
        
        # Sample 100 random frames (or less if sampler has fewer frames)
        num_samples = min(100, len(sampler))
        sampled_indices = random.sample(list(range(len(sampler))), num_samples)
        
        # Check each sampled frame
        for idx in sampled_indices:
            # Get the actual frame index from sampler
            frame_idx = sampler.sampled_indices[idx]
            
            # Get the frame data using dataset's __getitem__
            frame_data = self.dataset[frame_idx]
            #breakpoint()
            # Get episode index and local frame index
            local_skill_idx = frame_data["task"]
            target_skill_description = self.dataset.meta.get_skill_description(target_skill_id)
            #breakpoint()
            # Assert that the frame belongs to the target skill
            self.assertEqual(
                local_skill_idx,
                target_skill_description,
                f"Frame {frame_idx} belongs to skill {local_skill_idx}, expected {target_skill_description}"
            )

if __name__ == '__main__':
    # Parse arguments first
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help='Path to dataset root')
    args = parser.parse_args()
    
    # Store the root path in the test class
    TestSkillSegmentSampler.dataset_root = args.root
    
    # Run the tests
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
