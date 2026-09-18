"""
TODO(code): Deprecate this file.
"""
from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
import argparse
# import concurrent.futures
import logging
# import os

parser = argparse.ArgumentParser()
parser.add_argument("--path", type=str, help="Dataset path")
parser.add_argument("--threads", type=int, default=20, help="Maximum number of threads")
parser.add_argument("--batch_size", type=int, default=1280, help="Batch size for statistics calculation")
parser.add_argument("--workers", type=int, default=16, help="Number of workers for DataLoader")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DataSynthesis")


def process_dataset_parallel(path, num_threads=8, batch_size=32, num_workers=8):
    """
    Use multithreading to process and synthesize datasets
    """
    logger.info(f"Loading dataset: {path}")
    dataset = LeRobotDatasetManager(
        repo_id="astra/dataset",
        root=path,
        local_files_only=True,
        tolerance_s=1e-3,
    )
    logger.info(f"Number of dataset samples: {len(dataset.hf_dataset)}")
    # Use multithreading enhanced method for dataset consolidation
    dataset.consolidate_mt(
        run_compute_stats=True, 
        keep_image_files=True, 
        ignore_video_stats=True,
        max_workers=num_threads,
        batch_size=batch_size,
        num_workers=num_workers
    )


def process_dataset_single(path):
    dataset = LeRobotDatasetManager(
        repo_id="astra/dataset",
        root=path,
        local_files_only=True,
        tolerance_s=1e-3,
        # load_labels=["success", "recovered"]
    )
    logger.info(f"Number of dataset samples: {len(dataset.hf_dataset)}")
    dataset.consolidate(run_compute_stats=True, keep_image_files=True, ignore_video_stats=True)


if __name__ == "__main__":
    logger.info(f"Starting dataset processing, using {args.threads} threads")
    process_dataset_parallel(
        args.path, 
        num_threads=args.threads,
        batch_size=args.batch_size,
        num_workers=args.workers
    )
    # process_dataset_single(args.path)
    logger.info("Dataset processing completed!")