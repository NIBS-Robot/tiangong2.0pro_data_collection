"""Performance analysis inspection handler."""

import json
import logging
from typing import Callable, Dict, Any
from collections import defaultdict

from ..config import get_storage

logger = logging.getLogger(__name__)


async def compute_performance_analysis(
    dataset_path: str, update_progress: Callable[[float, str], None]
) -> Dict[str, Any]:
    """
    Compute performance analysis grouped by model name.

    This function:
    1. Loads all episodes in the dataset
    2. Groups episodes by model_name (or "teleoperation" if not specified)
    3. Calculates quality statistics for episodes and skills
    4. Returns performance metrics for each model

    Args:
        dataset_path: Path to the dataset
        update_progress: Callback to update progress (0-100)

    Returns:
        Dictionary containing performance statistics grouped by model
    """
    try:
        update_progress(0, "Initializing performance analysis...")
        storage = get_storage()
        clean_path = dataset_path.strip("/")

        # Get dataset info
        update_progress(5, "Loading dataset information...")

        # Read dataset info.json
        info_content = await storage.read_file_content(f"{clean_path}/meta/info.json")
        if isinstance(info_content, bytes):
            info_content = info_content.decode("utf-8")
        info_meta = json.loads(info_content)

        total_episodes = info_meta.get("total_episodes", 0)
        if total_episodes == 0:
            raise ValueError("Dataset has no episodes")

        # Read episodes metadata
        update_progress(10, "Reading episode metadata...")
        episodes_content = await storage.read_file_content(
            f"{clean_path}/meta/episodes.jsonl"
        )
        if isinstance(episodes_content, bytes):
            episodes_content = episodes_content.decode("utf-8")

        episode_lines = [line for line in episodes_content.strip().split("\n") if line]

        # Initialize data structures for aggregation
        models_data = defaultdict(
            lambda: {
                "episode_count": 0,
                "episode_quality": defaultdict(int),
                "skill_quality": defaultdict(int),  # Overall skill quality
                "skill_quality_per_type": defaultdict(
                    lambda: defaultdict(int)
                ),  # Per-skill quality
                "skills_performed": set(),
                "episode_lengths": [],
            }
        )

        # Process each episode
        update_progress(20, "Analyzing episodes...")
        for idx, line in enumerate(episode_lines):
            if idx % 10 == 0:
                progress = 20 + (60 * idx / len(episode_lines))
                update_progress(
                    progress, f"Processing episode {idx}/{len(episode_lines)}..."
                )

            try:
                episode = json.loads(line)

                # Determine model name (use "teleoperation" if not specified)
                model_name = episode.get("model_name") or "teleoperation"

                # Update episode count
                models_data[model_name]["episode_count"] += 1

                # Track episode quality
                quality = episode.get("quality", "N/A")
                models_data[model_name]["episode_quality"][quality] += 1

                # Track episode length
                length = episode.get("length", 0)
                models_data[model_name]["episode_lengths"].append(length)

                # Process skill information if available
                frame_labels = episode.get("frame_labels", {})
                skill_info = frame_labels.get("skill", {})

                if skill_info:
                    # Track skill sequence and quality together
                    skill_sequence = skill_info.get("skill_sequence", [])
                    skill_qualities = skill_info.get("skill_quality", [])

                    # Ensure both lists exist and have the same length
                    if skill_sequence and skill_qualities:
                        for skill, quality in zip(skill_sequence, skill_qualities):
                            if skill and skill != "None":
                                models_data[model_name]["skills_performed"].add(skill)

                                if quality:
                                    # Track overall skill quality
                                    models_data[model_name]["skill_quality"][
                                        quality
                                    ] += 1

                                    # Track per-skill quality
                                    models_data[model_name]["skill_quality_per_type"][
                                        skill
                                    ][quality] += 1

            except json.JSONDecodeError:
                logger.warning(f"Failed to parse episode at line {idx}")
                continue
            except Exception as e:
                logger.warning(f"Error processing episode {idx}: {str(e)}")
                continue

        # Calculate statistics and prepare final results
        update_progress(80, "Calculating statistics...")

        results = {
            "models": {},
            "summary": {
                "total_episodes": len(episode_lines),
                "total_models": len(models_data),
                "model_names": [],
            },
        }

        best_success_rate = 0
        best_model = None

        for model_name, data in models_data.items():
            episode_count = data["episode_count"]

            # Calculate success rate (smooth + corrected episodes)
            successful_episodes = data["episode_quality"].get("smooth", 0) + data[
                "episode_quality"
            ].get("corrected", 0)
            success_rate = (
                successful_episodes / episode_count if episode_count > 0 else 0
            )

            # Calculate average episode length
            avg_length = (
                sum(data["episode_lengths"]) / len(data["episode_lengths"])
                if data["episode_lengths"]
                else 0
            )

            # Convert sets to lists for JSON serialization
            skills_list = sorted(list(data["skills_performed"]))

            # Convert defaultdicts to regular dicts
            episode_quality_dict = dict(data["episode_quality"])
            skill_quality_dict = dict(data["skill_quality"])

            # Convert per-skill quality data to regular dicts
            skill_quality_per_type_dict = {}
            for skill_name, qualities in data["skill_quality_per_type"].items():
                skill_quality_per_type_dict[skill_name] = dict(qualities)

            # Calculate skill success rate
            successful_skills = skill_quality_dict.get(
                "smooth", 0
            ) + skill_quality_dict.get("corrected", 0)
            total_skills = sum(skill_quality_dict.values())
            skill_success_rate = (
                successful_skills / total_skills if total_skills > 0 else 0
            )

            # Calculate per-skill success rates
            skill_success_rates = {}
            for skill_name, qualities in skill_quality_per_type_dict.items():
                successful = qualities.get("smooth", 0) + qualities.get("corrected", 0)
                total = sum(qualities.values())
                skill_success_rates[skill_name] = round(
                    successful / total if total > 0 else 0, 3
                )

            results["models"][model_name] = {
                "episode_count": episode_count,
                "episode_quality": episode_quality_dict,
                "skill_quality": skill_quality_dict,
                "skill_quality_per_type": skill_quality_per_type_dict,
                "success_rate": round(success_rate, 3),
                "skill_success_rate": round(skill_success_rate, 3),
                "skill_success_rates": skill_success_rates,
                "skills_performed": skills_list,
                "unique_skills_count": len(skills_list),
                "average_episode_length": round(avg_length, 1),
                "total_skills_executed": total_skills,
            }

            # Track best performing model
            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_model = model_name

        # Update summary
        results["summary"]["model_names"] = sorted(list(models_data.keys()))
        results["summary"]["best_performing_model"] = best_model
        results["summary"]["best_success_rate"] = round(best_success_rate, 3)

        # Add comparison statistics
        if "teleoperation" in results["models"] and len(results["models"]) > 1:
            teleoperation_rate = results["models"]["teleoperation"]["success_rate"]

            comparisons = {}
            for model_name, model_data in results["models"].items():
                if model_name != "teleoperation":
                    improvement = model_data["success_rate"] - teleoperation_rate
                    comparisons[model_name] = {
                        "improvement_over_teleoperation": round(improvement, 3),
                        "relative_improvement": round(
                            (improvement / teleoperation_rate * 100)
                            if teleoperation_rate > 0
                            else 0,
                            1,
                        ),
                    }

            results["comparisons"] = comparisons

        update_progress(100, "Performance analysis complete")

        return results

    except Exception as e:
        logger.error(f"Performance analysis failed: {str(e)}")
        raise ValueError(f"Performance analysis failed: {str(e)}")
