"""
Config parser utility for building AstraHub datasets from robot data collection configs.

Author: Auto-generated
Date: 2025-01-XX
Description: Parses YAML config files and converts them to AstraHub dataset builder API calls.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional

from astra_hub import AstraHubClient
from astra_hub.managed_dataset import ManagedAstraDataset
from astra_hub.models import SkillMetadata
from robot_common.skills.skill_library import get_skill_library_path


def parse_config_to_builder(
    client: AstraHubClient,
    config_path: str,
    org_slug: str,
    dataset_slug: Optional[str] = None,
) -> ManagedAstraDataset:
    """Parse config YAML and build/load dataset.

    Args:
        client: AstraHub client instance
        config_path: Path to skill config YAML file
        org_slug: Organization slug
        dataset_slug: Optional dataset slug (if None, derived from task_id)

    Returns:
        AstraDataset instance (either loaded or newly created)
    """
    # Load config YAML
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Extract core config
    robot_type = config.get("robot_type")
    fps = config.get("fps", 30)
    features = config.get("features", {})
    skill_ids = config.get("skill_ids", [])
    task_id = config.get("task_id", "")

    # Determine dataset name
    if dataset_slug is None:
        if task_id:
            # Convert "xarm_dual:coffee_serve" -> "xarm_dual_coffee_serve"
            dataset_slug = task_id.replace(":", "_")
        else:
            dataset_slug = f"{robot_type}_dataset"

    # Create dataset using builder (handles existence check and validation internally)
    builder = client.dataset_builder(org_slug, dataset_slug)

    # Set core configuration
    if robot_type:
        builder.robot_type(robot_type)
    builder.fps(fps)

    # Set description from task_id
    if task_id:
        builder.description(f"Dataset for task: {task_id}")

    # Convert features to builder calls
    for feature_name, feature_config in features.items():
        dtype = feature_config.get("dtype")
        shape = feature_config.get("shape", [])
        names = feature_config.get("names")
        rep = feature_config.get("rep")

        if dtype == "video":
            # Video features: shape is [H, W, 3], convert to resolution=(W, H)
            if len(shape) >= 2:
                height, width = shape[0], shape[1]
                builder.add_video(feature_name, resolution=(width, height))
            else:
                raise ValueError(f"Invalid video shape for {feature_name}: {shape}")

        elif dtype == "float32":
            # Determine if action or observation based on name
            if feature_name.startswith("action"):
                builder.add_action(feature_name, shape=shape, names=names)
            elif feature_name.startswith("observation"):
                # Add observation with optional rep field
                feature_dict = {"dtype": dtype, "shape": shape}
                if names is not None:
                    feature_dict["names"] = names
                if rep is not None:
                    feature_dict["rep"] = rep
                builder.add_feature(feature_name, **feature_dict)
            else:
                # Generic float32 feature
                builder.add_observation(feature_name, shape=shape, names=names)

        elif dtype == "string":
            builder.add_string(feature_name)

        else:
            # Generic feature with custom dtype
            feature_dict = {"dtype": dtype, "shape": shape}
            if names is not None:
                feature_dict["names"] = names
            if rep is not None:
                feature_dict["rep"] = rep
            builder.add_feature(feature_name, **feature_dict)

    # Load skills from skill library
    astra_skills = load_skills_from_library(skill_ids)

    # Validate all skills in sequence are present
    if skill_ids:
        missing_skills = set(skill_ids) - set(astra_skills.keys())
        if missing_skills:
            raise ValueError(
                f"[astrahub_config_parser] Skills in sequence not found in skill library: {sorted(missing_skills)}. "
                f"Please ensure all skill files exist in {get_skill_library_path()}"
            )

    # Set skills if we have any
    if astra_skills:
        builder.skills(astra_skills)
        print(f"[astrahub_config_parser] Added {len(astra_skills)} skills to dataset")

    # Set skill sequence template
    if skill_ids:
        builder.skill_sequence_template(skill_ids)

    # Create dataset (builder handles existence check and validation)
    print(f"[astrahub_config_parser] Creating/loading dataset with {len(features)} features and {len(astra_skills)} skills")
    dataset = builder.create()
    print(f"[astrahub_config_parser] Dataset ready: {dataset.name}")

    return dataset


def load_skills_from_library(
    skill_ids: List[str]
) -> Dict[str, SkillMetadata]:
    """Load skills from skill library directory.

    Args:
        skill_ids: List of skill IDs to load

    Returns:
        Dictionary mapping skill_id to SkillMetadata
    """
    from robot_common.skills.skill_metadata import SkillMetadata as LocalSkillMetadata

    skills = {}
    skill_lib_path = get_skill_library_path()

    if not skill_lib_path.exists():
        print(f"[astrahub_config_parser] Warning: Skill library path does not exist: {skill_lib_path}")
        return skills

    for skill_id in skill_ids:
        # Extract robot_type from skill_id (format: robot_type.skill_name or robot_type:skill_name)
        if "." in skill_id:
            robot_type = skill_id.split(".", 1)[0]
        elif ":" in skill_id:
            robot_type = skill_id.split(":", 1)[0]
        else:
            print(f"[astrahub_config_parser] Warning: Invalid skill_id format (must contain '.' or ':'): {skill_id}")
            continue

        # Look in robot_type subdirectory
        robot_type_dir = skill_lib_path / robot_type
        if not robot_type_dir.exists():
            print(f"[astrahub_config_parser] Warning: Robot type directory not found: {robot_type_dir}")
            continue

        # Try both .yaml and .yml extensions
        skill_file = robot_type_dir / f"{skill_id}.yaml"
        if not skill_file.exists():
            skill_file = robot_type_dir / f"{skill_id}.yml"

        if not skill_file.exists():
            print(f"[astrahub_config_parser] Warning: Skill file not found: {skill_file}")
            continue

        try:
            # Load using SkillMetadata (which can parse the YAML format)
            skill_meta_dict = yaml.safe_load(skill_file.read_text())
            skill_meta = SkillMetadata.model_validate(skill_meta_dict)
            skills[skill_id] = skill_meta
            print(f"[astrahub_config_parser] Loaded skill: {skill_id} from {skill_file}")
        except Exception:
            import traceback
            print(f"[astrahub_config_parser] Error loading skill {skill_id} from {skill_file}: {traceback.format_exc()}")
            continue
    return skills
