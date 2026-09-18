import unittest
import argparse
import random
from pathlib import Path
import logging
from policy_learning.training.sampler.dataset_sampler import SkillTransitionSampler
from policy_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset


class TestSkillTransitionSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Get the root path from the global variable set in main
        cls.root = Path(TestSkillTransitionSampler.dataset_root)
        cls.repo_id = (
            "test_dataset"  # This can be any string as we're using local files
        )

        # Create dataset
        cls.dataset = LeRobotSingleDataset(
            repo_id=cls.repo_id,
            root=cls.root,
            load_prompt=True,
            load_additional_info=True,
        )

    def test_transition_sampling(self):
        # Create sampler
        sampler = SkillTransitionSampler(
            dataset=self.dataset,
            skill_sequence_key="skill_sequence",
            breakpoint_key="breakpoints",
            status_key="task_status",
            acceptable_statuses=["success"],
        )

        # Make sure sampler found some frames
        self.assertGreater(
            len(sampler), 0, "Sampler should have found frames at skill transitions"
        )

        # Sample 1000 random frames (or less if sampler has fewer frames)
        num_samples = min(1000, len(sampler))
        sampled_indices = random.sample(list(range(len(sampler))), num_samples)

        # Track statistics
        total_checked = 0
        valid_transitions = 0

        # Check each sampled frame
        for idx in sampled_indices:
            # Get the actual frame index from sampler
            frame_idx = sampler.sampled_indices[idx]

            # Get the current frame's task
            current_frame = self.dataset[frame_idx]
            current_task = current_frame["task"]

            # Check previous frame's task if not at start of dataset
            is_transition = False
            if frame_idx == 0:
                is_transition = True
            if frame_idx > 0:
                prev_frame = self.dataset[frame_idx - 1]
                if prev_frame["task"] != current_task:
                    is_transition = True

            # Check next frame's task if not at end of dataset
            if frame_idx < len(self.dataset) - 1:
                next_frame = self.dataset[frame_idx + 1]
                if next_frame["task"] != current_task:
                    is_transition = True

            if is_transition:
                valid_transitions += 1
            total_checked += 1

            # Assert this frame is at a transition point
            # breakpoint()
            _ = self.dataset.get_condition_check_item(frame_idx)
            # breakpoint()
            self.assertTrue(
                is_transition,
                f"Frame {frame_idx} is not at a skill transition. Current task: {current_task}",
            )

        logging.info(
            f"Checked {total_checked} frames, found {valid_transitions} valid transitions"
        )
        self.assertEqual(
            valid_transitions,
            total_checked,
            "All sampled frames should be at skill transitions",
        )


if __name__ == "__main__":
    # Parse arguments first
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="Path to dataset root")
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Store the root path in the test class
    TestSkillTransitionSampler.dataset_root = args.root

    # Run the tests
    unittest.main(argv=["first-arg-is-ignored"], exit=False)
