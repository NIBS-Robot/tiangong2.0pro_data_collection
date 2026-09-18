#!/usr/bin/env python3
"""
Dataset Upload Script for DigitalOcean Spaces

This script uploads robot learning datasets to DigitalOcean Spaces for backup,
sharing, and distributed access. It supports various upload options and provides
detailed progress tracking.

Author: Generated for LeRobot Dataset Management
"""

import argparse
import sys
import logging
from pathlib import Path
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


def setup_logging(verbose=False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Suppress boto3/botocore debug logging even in verbose mode
    logging.getLogger("boto3").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("s3transfer").setLevel(logging.WARNING)


def validate_arguments(args):
    """Validate command line arguments"""
    # Check dataset root exists
    dataset_path = Path(args.dataset_root)
    if not dataset_path.exists():
        raise ValueError(f"Dataset root does not exist: {dataset_path}")

    # Check if it looks like a valid dataset
    if not (dataset_path / "meta").exists():
        raise ValueError(
            f"Dataset root does not contain 'meta' directory. Invalid dataset: {dataset_path}"
        )

    # Validate region
    valid_regions = [
        "nyc1",
        "nyc3",
        "sfo2",
        "sfo3",
        "fra1",
        "sgp1",
        "lon1",
        "blr1",
        "ams3",
    ]
    if args.region not in valid_regions:
        logging.warning(
            f"Region '{args.region}' not in standard DigitalOcean regions: {valid_regions}"
        )

    # Validate chunk size
    if args.chunk_size < 5:
        raise ValueError(
            "Chunk size must be at least 5MB to avoid DigitalOcean Spaces multipart upload errors"
        )

    return True


def load_dataset(dataset_root, repo_id):
    """Load the dataset for uploading"""
    logging.info(f"Loading dataset from: {dataset_root}")

    try:
        dataset = LeRobotDatasetManager(
            repo_id=repo_id,
            root=str(dataset_root),
            local_files_only=True,
            debug_sampling=False,  # Disable debug for production
        )

        logging.info(f"Dataset loaded successfully:")
        logging.info(f"  - Repository ID: {dataset.repo_id}")
        logging.info(f"  - Episodes: {dataset.num_episodes}")
        logging.info(f"  - Frames: {dataset.num_frames}")
        logging.info(f"  - FPS: {dataset.fps}")
        logging.info(f"  - Features: {list(dataset.features.keys())}")
        logging.info(f"  - Video keys: {dataset.meta.video_keys}")
        logging.info(f"  - Consolidated: {dataset.consolidated}")

        if not dataset.consolidated:
            logging.warning(
                "Dataset is not consolidated. Consider running dataset.consolidate() first for optimal upload."
            )

        return dataset

    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        raise


def upload_dataset(dataset, args):
    """Upload the dataset to DigitalOcean Spaces"""
    logging.info(f"Starting upload to DigitalOcean Spaces...")
    logging.info(f"  - Space: {args.space_name}")
    logging.info(f"  - Region: {args.region}")
    logging.info(f"  - Prefix: {args.prefix}")
    logging.info(f"  - Workers: {args.max_workers}")
    logging.info(f"  - Chunk size: {args.chunk_size}MB")
    logging.info(f"  - Include images: {args.include_images}")
    logging.info(f"  - Include depth: {args.include_depth}")

    try:
        # Calculate chunk size in bytes
        chunk_size_bytes = args.chunk_size * 1024 * 1024

        success = dataset.upload_to_object_storage(
            space_name=args.space_name,
            access_key=args.access_key,
            secret_key=args.secret_key,
            region=args.region,
            endpoint_url=args.endpoint_url,
            prefix=args.prefix,
            max_workers=args.max_workers,
            include_images=args.include_images,
            include_depth=args.include_depth,
            chunk_size=chunk_size_bytes,
        )

        if success:
            logging.info("🎉 Upload completed successfully!")
            logging.info(f"Dataset is now available at:")
            logging.info(
                f"https://{args.space_name}.{args.region}.digitaloceanspaces.com/{args.prefix}"
            )
            return True
        else:
            logging.error("❌ Upload failed! Check the logs above for details.")
            return False

    except Exception as e:
        logging.error(f"Upload failed with exception: {e}")
        if args.verbose:
            import traceback

            logging.error(traceback.format_exc())
        return False


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Upload robot learning datasets to DigitalOcean Spaces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic upload
  python upload_dataset.py /path/to/dataset my-space DO123KEY secret123 nyc3

  # Upload with custom prefix and settings
  python upload_dataset.py /path/to/dataset my-space DO123KEY secret123 nyc3 \\
    --prefix "datasets/my_robot_v1/" --max-workers 8 --chunk-size 20

  # Upload without videos (faster)
  python upload_dataset.py /path/to/dataset my-space DO123KEY secret123 nyc3 \\
    --no-include-depth --max-workers 4

  # Verbose logging
  python upload_dataset.py /path/to/dataset my-space DO123KEY secret123 nyc3 --verbose
        """,
    )

    # Required arguments
    parser.add_argument("dataset_root", help="Path to the dataset root directory")
    parser.add_argument("space_name", help="DigitalOcean Space name")
    parser.add_argument("access_key", help="DigitalOcean Spaces access key")
    parser.add_argument("secret_key", help="DigitalOcean Spaces secret key")
    parser.add_argument("region", help="DigitalOcean region (e.g., nyc3, fra1, sgp1)")

    # Optional arguments
    parser.add_argument(
        "--repo-id",
        help="Repository ID for the dataset (default: inferred from dataset_root)",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Prefix for uploaded files (e.g., 'datasets/my_robot/')",
    )
    parser.add_argument(
        "--endpoint-url",
        help="Custom endpoint URL (default: auto-generated from region)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Number of parallel upload workers (default: 4)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10,
        help="Chunk size for multipart uploads in MB (default: 10, min: 5)",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Include raw image files in upload (default: False)",
    )
    parser.add_argument(
        "--no-include-depth",
        action="store_true",
        help="Exclude depth data from upload (default: include depth)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be uploaded without actually uploading",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Process arguments
    args.include_depth = not args.no_include_depth
    if not args.repo_id:
        args.repo_id = Path(args.dataset_root).name

    logging.info("🚀 Dataset Upload Script")
    logging.info("=" * 50)

    try:
        # Validate arguments
        validate_arguments(args)

        # Load dataset
        dataset = load_dataset(args.dataset_root, args.repo_id)

        # Dry run mode
        if args.dry_run:
            logging.info("🏃 DRY RUN MODE - No files will be uploaded")
            logging.info(f"Would upload dataset '{args.repo_id}' to:")
            logging.info(f"  Space: {args.space_name}")
            logging.info(f"  Region: {args.region}")
            logging.info(f"  Prefix: {args.prefix}")
            logging.info(f"  Episodes: {dataset.num_episodes}")
            logging.info(f"  Frames: {dataset.num_frames}")
            logging.info("Use --verbose to see more details")
            return 0

        # Upload dataset
        success = upload_dataset(dataset, args)

        return 0 if success else 1

    except KeyboardInterrupt:
        logging.info("\n⚠️ Upload interrupted by user")
        return 1
    except Exception as e:
        logging.error(f"Script failed: {e}")
        if args.verbose:
            import traceback

            logging.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
