#!/usr/bin/env python3
"""
Example: Validate dataset metadata using Pydantic schemas.

This script demonstrates how to use the dataset schemas to validate
and inspect dataset metadata files.
"""

from pathlib import Path
from robot_common.dataset import (
    validate_dataset_metadata,
    load_and_validate_info,
    load_and_validate_episodes,
)


def validate_single_dataset(dataset_path: Path):
    """Validate a single dataset's metadata files."""
    print(f"Validating dataset: {dataset_path.name}")
    print("=" * 80)

    try:
        # Load and validate all metadata files
        dataset_meta = validate_dataset_metadata(dataset_path)

        # Print summary
        print(f"✓ Dataset validation successful!")
        print(f"\nDataset Summary:")
        print(f"  Robot Type:      {dataset_meta.info.robot_type}")
        print(f"  Codebase Ver:    {dataset_meta.info.codebase_version}")
        print(f"  Total Episodes:  {dataset_meta.info.total_episodes}")
        print(f"  Total Frames:    {dataset_meta.info.total_frames}")
        print(f"  Total Tasks:     {dataset_meta.info.total_tasks}")
        print(f"  FPS:             {dataset_meta.info.fps}")
        print(f"  Features:        {len(dataset_meta.info.features)}")

        # Print episode info
        print(f"\nEpisodes:")
        for ep in dataset_meta.episodes[:5]:  # Show first 5
            skills_info = ""
            if ep.frame_labels and ep.frame_labels.skill:
                skills = ep.frame_labels.skill.skill_sequence
                skills_info = f" | Skills: {len(skills)}"
            print(
                f"  Episode {ep.episode_index}: {ep.length} frames | "
                f"Quality: {ep.quality}{skills_info}"
            )

        if len(dataset_meta.episodes) > 5:
            print(f"  ... and {len(dataset_meta.episodes) - 5} more episodes")

        # Print task info
        print(f"\nTasks:")
        for task_idx, task_desc in dataset_meta.tasks.items():
            print(f"  [{task_idx}] {task_desc}")

        # Print skills info
        if dataset_meta.skills:
            print(f"\nSkills: {len(dataset_meta.skills)}")
            for skill_id, skill in list(dataset_meta.skills.items())[:5]:
                grounded_marker = " (grounded)" if skill.grounded else ""
                print(f"  {skill_id}{grounded_marker}")
            if len(dataset_meta.skills) > 5:
                print(f"  ... and {len(dataset_meta.skills) - 5} more skills")

        # Print optional metadata
        if dataset_meta.stats:
            print(f"\nStats: Present")
        if dataset_meta.action_stats:
            print(f"Action Stats: Present")
        if dataset_meta.env_meta:
            print(f"Environment Metadata: {len(dataset_meta.env_meta)} env(s)")

        print("\n" + "=" * 80)
        return True

    except Exception as e:
        print(f"✗ Validation failed: {e}")
        import traceback

        traceback.print_exc()
        print("=" * 80)
        return False


def validate_info_only(dataset_path: Path):
    """Validate only the info.json file."""
    info_path = dataset_path / "meta" / "info.json"
    try:
        info = load_and_validate_info(info_path)
        print(f"✓ {info_path.name} is valid")
        print(
            f"  Robot: {info.robot_type}, Episodes: {info.total_episodes}, "
            f"Frames: {info.total_frames}"
        )
        return True
    except Exception as e:
        print(f"✗ {info_path.name} validation failed: {e}")
        return False


def validate_episodes_only(dataset_path: Path):
    """Validate only the episodes.jsonl file."""
    episodes_path = dataset_path / "meta" / "episodes.jsonl"
    try:
        episodes = load_and_validate_episodes(episodes_path)
        print(f"✓ {episodes_path.name} is valid ({len(episodes)} episodes)")
        return True
    except Exception as e:
        print(f"✗ {episodes_path.name} validation failed: {e}")
        return False


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        dataset_path = Path(sys.argv[1])
        if not dataset_path.exists():
            print(f"Error: Dataset path not found: {dataset_path}")
            sys.exit(1)

        validate_single_dataset(dataset_path)
    else:
        print("Usage: python validate_dataset.py <path_to_dataset>")
        print("\nExample:")
        print("  python validate_dataset.py /path/to/dataset_2025-07-23_18-53-17")
