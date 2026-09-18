from policy_learning.training.train_utils import CheckpointManager


def test_checkpoint_manager():
    manager = CheckpointManager(
        max_save_checkpoints=10,
        output_dir="/scratch/hsy/code/projects/robot_learning/outputs/train/2025-04-30/10-20-57_pali_pasta0429",
        use_ema=True,
    )
    print(manager.saved_checkpoints)


if __name__ == "__main__":
    test_checkpoint_manager()
