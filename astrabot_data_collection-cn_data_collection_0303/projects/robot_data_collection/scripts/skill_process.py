#!/usr/bin/env python3
"""
Skill Processing Script

Purpose:
- Scan all LeRobot datasets under a given parent directory
- Extract skill statistics from each dataset
- Update each dataset's info.json with aggregated skill information

Output format added to info.json:
{
    "skills": {
        "Put <glasses> into <pink_glasses_box>": {
            "episode_nums": 151,        # COUNT of episodes containing this skill
            "num_of_frames": 91234      # Total frames across all episodes
        },
        ...
    }
}
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Union
import yaml
import jsonlines

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_datasets(parent_dir: Path) -> List[Path]:
    """
    Find all LeRobot datasets under parent_dir.

    Logic:
    - Walk through parent_dir
    - Identify dataset roots by presence of meta/info.json
    - Return list of dataset root paths

    Args:
        parent_dir: Parent directory to search

    Returns:
        List of dataset root paths
    """
    datasets = []

    for path in parent_dir.rglob("meta/info.json"):
        dataset_root = path.parent.parent
        datasets.append(dataset_root)
        logger.info(f"Found dataset: {dataset_root}")

    return sorted(datasets)


def load_skill_instructions(dataset_root: Path) -> Dict[str, str]:
    """
    Load skill_id -> instruction mapping from YAML files.

    Args:
        dataset_root: Path to dataset (contains meta/skills/)

    Returns:
        Dict mapping skill_id to instruction text
        e.g., {"xarm_dual.package_glasses_into_box_0fb520b9": "Put <glasses> into <pink_glasses_box>"}

    Logic:
    - Scan meta/skills/*.yaml files
    - Parse each YAML file
    - Extract skill_id and instruction fields
    - Build mapping dictionary
    """
    skill_map = {}
    skills_dir = dataset_root / "meta" / "skills"

    if not skills_dir.exists():
        logger.warning(f"Skills directory not found: {skills_dir}")
        return skill_map

    for yaml_file in skills_dir.glob("*.yaml"):
        try:
            with open(yaml_file, 'r') as f:
                skill_data = yaml.safe_load(f)

            skill_id = skill_data.get('skill_id')
            instruction = skill_data.get('instruction')

            if skill_id and instruction:
                skill_map[skill_id] = instruction
                logger.debug(f"Loaded skill: {skill_id} -> {instruction}")
            else:
                logger.warning(f"Missing skill_id or instruction in {yaml_file}")
        except Exception as e:
            logger.error(f"Error loading {yaml_file}: {e}")

    logger.info(f"Loaded {len(skill_map)} skills from {skills_dir}")
    return skill_map


def calculate_skill_frames(skill_sequence: List[str],
                          breakpoints: List[int],
                          episode_length: int) -> Dict[str, int]:
    """
    Calculate frame count for each skill in an episode.

    Args:
        skill_sequence: List of skill_ids in order
        breakpoints: List of frame indices where skills transition
        episode_length: Total frames in episode

    Returns:
        Dict mapping skill_id to frame count in this episode

    Logic:
    - Start with frame 0
    - For each skill:
        - If not last skill: frames = breakpoints[i] - start
        - If last skill: frames = episode_length - start
        - Update start to breakpoints[i]

    Example:
        skill_sequence = [skill1, skill2, skill3, skill4]
        breakpoints = [617, 786, 1003]
        episode_length = 1416

        Result:
        {
            skill1: 617,      # 0 to 617
            skill2: 169,      # 617 to 786
            skill3: 217,      # 786 to 1003
            skill4: 413       # 1003 to 1416
        }
    """
    skill_frames = {}

    if not skill_sequence:
        return skill_frames

    # Handle single skill case (no breakpoints)
    if len(skill_sequence) == 1:
        skill_frames[skill_sequence[0]] = episode_length
        return skill_frames

    # Calculate frames for each skill
    start_frame = 0
    for i, skill_id in enumerate(skill_sequence):
        if i < len(breakpoints):
            # Not the last skill
            end_frame = breakpoints[i]
        else:
            # Last skill goes to end of episode
            end_frame = episode_length

        frames = end_frame - start_frame
        skill_frames[skill_id] = frames
        start_frame = end_frame

    return skill_frames


def process_dataset(dataset_root: Path) -> Dict[str, Dict[str, int]]:
    """
    Process a single dataset and compute skill statistics.

    Returns:
        Dict with structure:
        {
            "instruction_text_1": {
                "episode_nums": 151,       # COUNT of episodes
                "num_of_frames": 12345     # Total frames
            },
            ...
        }

    Logic:
    1. Load skill_id -> instruction mapping
    2. Read episodes.jsonl line by line
    3. Initialize tracking structure
    4. For each episode:
        a. Extract skill_sequence, breakpoints, length, episode_index
        b. Calculate frames per skill using calculate_skill_frames()
        c. Map skill_ids to instructions
        d. For each skill in the episode:
            - Increment episode_count by 1
            - Add frames to total_frames
    5. Convert to final format with "episode_nums" (count) and "num_of_frames"
    6. Return aggregated statistics
    """
    logger.info(f"Processing dataset: {dataset_root}")

    # Load skill instructions
    skill_id_to_instruction = load_skill_instructions(dataset_root)

    if not skill_id_to_instruction:
        logger.warning(f"No skills found for dataset {dataset_root}")
        return {}

    # Initialize tracking structure
    # instruction -> {"episode_set": set(), "total_frames": 0}
    skill_tracking = {}

    # Read episodes.jsonl
    episodes_file = dataset_root / "meta" / "episodes.jsonl"

    if not episodes_file.exists():
        logger.error(f"Episodes file not found: {episodes_file}")
        return {}

    episode_count = 0
    with jsonlines.open(episodes_file) as reader:
        for episode in reader:
            episode_count += 1
            episode_index = episode.get('episode_index')
            episode_length = episode.get('length', 0)

            # Extract skill information
            frame_labels = episode.get('frame_labels', {})
            skill_info = frame_labels.get('skill', {})

            skill_sequence = skill_info.get('skill_sequence', [])
            breakpoints = skill_info.get('breakpoints', [])

            if not skill_sequence:
                logger.debug(f"Episode {episode_index} has no skills")
                continue

            # Calculate frames per skill
            skill_frames = calculate_skill_frames(skill_sequence, breakpoints, episode_length)

            # Aggregate statistics
            for skill_id, frames in skill_frames.items():
                # Get instruction text
                instruction = skill_id_to_instruction.get(skill_id)

                if not instruction:
                    logger.warning(f"No instruction found for skill_id: {skill_id}")
                    instruction = skill_id  # Fall back to skill_id

                # Initialize if first time seeing this instruction
                if instruction not in skill_tracking:
                    skill_tracking[instruction] = {
                        "episode_set": set(),
                        "total_frames": 0
                    }

                # Add episode to set (ensures we count each episode only once per skill)
                skill_tracking[instruction]["episode_set"].add(episode_index)
                # Add frames
                skill_tracking[instruction]["total_frames"] += frames

    logger.info(f"Processed {episode_count} episodes from {dataset_root}")

    # Convert to final format
    skill_stats = {}
    for instruction, data in skill_tracking.items():
        skill_stats[instruction] = {
            "episode_nums": len(data["episode_set"]),
            "num_of_frames": data["total_frames"]
        }

    # Log summary
    logger.info(f"Found {len(skill_stats)} unique skills in dataset")
    for instruction, stats in sorted(skill_stats.items()):
        logger.info(f"  {instruction}: {stats['episode_nums']} episodes, {stats['num_of_frames']} frames")

    return skill_stats


def update_info_json(dataset_root: Path, skill_stats: Dict[str, Dict[str, int]], dry_run: bool = False):
    """
    Update dataset's info.json with skill statistics.

    Logic:
    1. Load existing info.json
    2. Add/update "skills" field with skill_stats
    3. Write back to info.json
    4. Preserve existing fields and formatting

    Args:
        dataset_root: Path to dataset root
        skill_stats: Skill statistics to add
        dry_run: If True, don't actually write the file
    """
    info_path = dataset_root / "meta" / "info.json"

    if not info_path.exists():
        logger.error(f"Info file not found: {info_path}")
        return

    # Load existing info.json
    with open(info_path, 'r') as f:
        info_data = json.load(f)

    # Update with skill stats
    info_data['skills'] = skill_stats

    if dry_run:
        logger.info(f"[DRY RUN] Would update {info_path}")
        logger.info(f"[DRY RUN] Skills data: {json.dumps(skill_stats, indent=2)}")
    else:
        # Write back to info.json
        with open(info_path, 'w') as f:
            json.dump(info_data, f, indent=4)
        logger.info(f"Updated {info_path} with skill statistics")


def main(parent_dir: str, dry_run: bool = False):
    """
    Main execution function.

    Args:
        parent_dir: Parent directory containing datasets (grandparent level)
        dry_run: If True, don't modify files, just print stats

    Logic:
    1. Find all datasets under parent_dir
    2. For each dataset:
        a. Process episodes and compute skill stats
        b. Update info.json
        c. Print summary
    3. Print overall statistics
    """
    parent_path = Path(parent_dir).resolve()

    if not parent_path.exists():
        logger.error(f"Parent directory does not exist: {parent_path}")
        return

    logger.info(f"Scanning for datasets under: {parent_path}")

    # Find all datasets
    datasets = find_datasets(parent_path)

    if not datasets:
        logger.warning(f"No datasets found under {parent_path}")
        return

    logger.info(f"Found {len(datasets)} dataset(s)")

    # Process each dataset
    total_datasets_processed = 0
    total_skills_found = 0

    for dataset_root in datasets:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing: {dataset_root}")
        logger.info(f"{'='*80}")

        try:
            # Process dataset
            skill_stats = process_dataset(dataset_root)

            if skill_stats:
                # Update info.json
                update_info_json(dataset_root, skill_stats, dry_run)
                total_datasets_processed += 1
                total_skills_found += len(skill_stats)
            else:
                logger.warning(f"No skill statistics generated for {dataset_root}")

        except Exception as e:
            logger.error(f"Error processing {dataset_root}: {e}", exc_info=True)

    # Print overall summary
    logger.info(f"\n{'='*80}")
    logger.info(f"SUMMARY")
    logger.info(f"{'='*80}")
    logger.info(f"Total datasets found: {len(datasets)}")
    logger.info(f"Total datasets processed: {total_datasets_processed}")
    logger.info(f"Total unique skills found: {total_skills_found}")

    if dry_run:
        logger.info("\n[DRY RUN] No files were modified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process skill statistics for LeRobot datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all datasets under a directory
  python skill_process.py /scratch/zhexin/lakefs_skill/data

  # Dry run to see what would be changed
  python skill_process.py /scratch/zhexin/lakefs_skill/data --dry-run

  # Enable debug logging
  python skill_process.py /scratch/zhexin/lakefs_skill/data --verbose
        """
    )

    parser.add_argument(
        "parent_dir",
        help="Parent directory containing datasets"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't modify files, just print stats"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    main(args.parent_dir, dry_run=args.dry_run)
