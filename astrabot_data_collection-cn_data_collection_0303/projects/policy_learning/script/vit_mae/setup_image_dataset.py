'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-20 17:26:56
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 17:27:54
FilePath: /rndcode/projects/policy_learning/script/vit_mae/setup_image_dataset.py
Description: 
- Split an image folder to train and validation set.
'''
import os
import shutil
from pathlib import Path
import argparse
from tqdm import tqdm
import random


def organize_for_mae_training(
    input_dir,
    output_dir,
    max_images_per_folder=None,
    create_train_val_split=True,
    val_ratio=0.15,
):
    """
    Organize extracted image frames for MAE training.

    For MAE (self-supervised learning), we don't need class labels, but the imagefolder
    loader expects a folder structure like:

    dataset/
    ├── train/
    │   └── images/  (or any folder name)
    │       ├── image1.png
    │       ├── image2.png
    │       └── ...
    └── validation/
        └── images/
            ├── image1.png
            ├── image2.png
            └── ...

    Args:
        input_dir: Directory containing extracted frames (your frames/ folder)
        output_dir: Output directory for organized dataset
        max_images_per_folder: Maximum images to use (None for all)
        create_train_val_split: Whether to create train/validation split
        val_ratio: Ratio of images for validation
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Find all PNG files recursively
    all_images = list(input_path.rglob("*.png"))

    if not all_images:
        print(f"No PNG files found in {input_dir}")
        return

    print(f"Found {len(all_images)} PNG files")

    # Limit number of images if specified
    if max_images_per_folder and len(all_images) > max_images_per_folder:
        random.shuffle(all_images)
        all_images = all_images[:max_images_per_folder]
        print(f"Limited to {len(all_images)} images")

    # Create output directories
    if create_train_val_split:
        train_dir = output_path / "train" / "images"
        val_dir = output_path / "validation" / "images"
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        # Split images
        random.shuffle(all_images)
        split_idx = int(len(all_images) * (1 - val_ratio))
        train_images = all_images[:split_idx]
        val_images = all_images[split_idx:]

        print(f"Train images: {len(train_images)}")
        print(f"Validation images: {len(val_images)}")

        # Copy train images
        print("Copying training images...")
        for i, img_path in enumerate(tqdm(train_images, desc="Train")):
            new_name = f"train_{i:06d}.png"
            dst_path = train_dir / new_name
            shutil.copy2(img_path, dst_path)

        # Copy validation images
        print("Copying validation images...")
        for i, img_path in enumerate(tqdm(val_images, desc="Val")):
            new_name = f"val_{i:06d}.png"
            dst_path = val_dir / new_name
            shutil.copy2(img_path, dst_path)

    else:
        # Single folder (will auto-split during training)
        images_dir = output_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        print("Copying all images...")
        for i, img_path in enumerate(tqdm(all_images, desc="Copying")):
            new_name = f"image_{i:06d}.png"
            dst_path = images_dir / new_name
            shutil.copy2(img_path, dst_path)

    print(f"\nDataset organized in: {output_path}")
    print("\nYou can now use this with:")
    print(f"--dataset_name imagefolder --train_dir {output_path}")


def organize_by_camera_view(input_dir, output_dir, max_images_per_class=None):
    """
    Alternative organization: Create classes based on camera views.
    This creates a supervised dataset where each camera view is a class.

    Args:
        input_dir: Directory containing extracted frames
        output_dir: Output directory for organized dataset
        max_images_per_class: Maximum images per camera view
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Find all camera view folders
    camera_folders = [d for d in input_path.iterdir() if d.is_dir()]

    print(f"Found camera views: {[f.name for f in camera_folders]}")

    train_dir = output_path / "train"
    val_dir = output_path / "validation"

    for camera_folder in camera_folders:
        camera_name = camera_folder.name
        print(f"\nProcessing {camera_name}...")

        # Find all images for this camera
        images = list(camera_folder.rglob("*.png"))

        if max_images_per_class and len(images) > max_images_per_class:
            random.shuffle(images)
            images = images[:max_images_per_class]

        if not images:
            continue

        # Split train/val
        random.shuffle(images)
        split_idx = int(len(images) * 0.85)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # Create class directories
        train_class_dir = train_dir / camera_name
        val_class_dir = val_dir / camera_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        # Copy images
        for i, img_path in enumerate(train_images):
            new_name = f"{camera_name}_train_{i:06d}.png"
            shutil.copy2(img_path, train_class_dir / new_name)

        for i, img_path in enumerate(val_images):
            new_name = f"{camera_name}_val_{i:06d}.png"
            shutil.copy2(img_path, val_class_dir / new_name)

        print(f"  Train: {len(train_images)}, Val: {len(val_images)}")

    print(f"\nDataset organized by camera view in: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Organize extracted image frames for ViT-MAE training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic MAE dataset (self-supervised, no classes)
  python setup_image_dataset.py frames/ dataset/ --mae
  
  # Limit to 10000 images for faster training
  python setup_image_dataset.py frames/ dataset/ --mae --max-images 10000
  
  # Organize by camera view (supervised)
  python setup_image_dataset.py frames/ dataset/ --by-camera --max-per-class 2000
        """,
    )

    parser.add_argument("input_dir", help="Input directory containing extracted frames")
    parser.add_argument("output_dir", help="Output directory for organized dataset")

    parser.add_argument(
        "--mae",
        action="store_true",
        help="Organize for MAE training (single class, self-supervised)",
    )

    parser.add_argument(
        "--by-camera",
        action="store_true",
        help="Organize by camera view (each camera = one class)",
    )

    parser.add_argument(
        "--max-images", type=int, help="Maximum total images to use (for --mae)"
    )

    parser.add_argument(
        "--max-per-class",
        type=int,
        help="Maximum images per camera class (for --by-camera)",
    )

    parser.add_argument(
        "--no-val-split",
        action="store_true",
        help="Don't create validation split (will auto-split during training)",
    )

    parser.add_argument(
        "--val-ratio", type=float, default=0.15, help="Validation ratio (default: 0.15)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return 1

    if not args.mae and not args.by_camera:
        print("Error: Must specify either --mae or --by-camera")
        return 1

    if args.mae:
        organize_for_mae_training(
            args.input_dir,
            args.output_dir,
            max_images_per_folder=args.max_images,
            create_train_val_split=not args.no_val_split,
            val_ratio=args.val_ratio,
        )
    elif args.by_camera:
        organize_by_camera_view(
            args.input_dir, args.output_dir, max_images_per_class=args.max_per_class
        )

    return 0


if __name__ == "__main__":
    exit(main())
