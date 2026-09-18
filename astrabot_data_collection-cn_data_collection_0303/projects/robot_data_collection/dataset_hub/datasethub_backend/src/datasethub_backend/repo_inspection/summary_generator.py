"""Dataset summary generation for repo-level inspection."""

import json
import logging
from typing import List, Optional
from collections import Counter

from ..config import get_storage, get_lakefs_storage
from ..models import (
    DatasetSummary,
    DatasetSummaryMeta,
    InfoMeta,
    EpisodeInfoMeta,
    SkillSummary,
)
from ..data_types import DatasetEpisodeQuality

logger = logging.getLogger(__name__)


class SummaryGenerationError(Exception):
    """Exception raised during summary generation."""

    pass


class DatasetSummaryGenerator:
    """Generates DatasetSummaryMeta for repo-level inspection."""

    def __init__(self):
        self.storage = get_storage()
        self.lakefs = get_lakefs_storage()

    async def generate_repo_summary(
        self, repo: str, branch: str, dataset_filter: Optional[str] = None
    ) -> DatasetSummaryMeta:
        """Generate summary for entire repo/branch."""
        try:
            # Discover datasets in the repo/branch
            datasets = await self._discover_datasets(repo, branch, dataset_filter)
            logger.info(f"Found {len(datasets)} datasets in {repo}/{branch}")

            # Generate summaries for each dataset and collect skills
            summaries = []
            all_dataset_info = []
            for dataset_path in datasets:
                try:
                    summary = await self._generate_dataset_summary(dataset_path)
                    summaries.append(summary)

                    # Read dataset info for skill collection
                    info_meta = await self._read_dataset_info(dataset_path)
                    all_dataset_info.append(info_meta)

                    logger.debug(f"Generated summary for dataset: {dataset_path}")
                except Exception as e:
                    logger.warning(
                        f"Failed to generate summary for dataset {dataset_path}: {e}"
                    )
                    # Continue with other datasets even if one fails
                    continue

            # Aggregate skills across all datasets
            aggregated_skills = self._aggregate_skills(all_dataset_info)

            # Get current commit ID from LakeFS
            commit_id = await self._get_current_commit(repo, branch)

            return DatasetSummaryMeta(
                datasets=summaries,
                repo_name=repo,
                branch=branch,
                commit=commit_id,
                skills=aggregated_skills,
            )

        except Exception as e:
            logger.error(f"Failed to generate repo summary for {repo}/{branch}: {e}")
            raise SummaryGenerationError(f"Failed to generate repo summary: {e}")

    async def _discover_datasets(
        self, repo: str, branch: str, dataset_filter: Optional[str] = None
    ) -> List[str]:
        """Discover all datasets in the repo/branch."""
        try:
            # Use the storage's list_datasets method
            branch_path = f"{repo}/{branch}"
            dataset_paths = await self.storage.list_datasets(branch_path)

            # Apply filter if provided
            if dataset_filter:
                import re

                pattern = re.compile(dataset_filter)
                dataset_paths = [path for path in dataset_paths if pattern.search(path)]

            return dataset_paths

        except Exception as e:
            logger.error(f"Failed to discover datasets in {repo}/{branch}: {e}")
            raise SummaryGenerationError(f"Failed to discover datasets: {e}")

    async def _generate_dataset_summary(self, dataset_path: str) -> DatasetSummary:
        """Generate summary for a single dataset."""
        try:
            # Read dataset info.json
            info_meta = await self._read_dataset_info(dataset_path)

            # Read episodes.jsonl for quality distribution
            episodes = await self._read_episodes_meta(dataset_path)

            # Calculate statistics
            total_episodes = len(episodes)
            reviewed_count = sum(1 for ep in episodes if ep.reviewer is not None)
            review_percentage = (
                (reviewed_count / total_episodes * 100) if total_episodes > 0 else 0.0
            )

            # Calculate quality distribution
            quality_counts = Counter(ep.quality for ep in episodes)
            quality_distribution = {
                quality: count for quality, count in quality_counts.items()
            }

            # Ensure all quality types are represented (with 0 if not present)
            for quality in DatasetEpisodeQuality:
                if quality not in quality_distribution:
                    quality_distribution[quality] = 0

            # Extract dataset name from path
            dataset_name = (
                dataset_path.split("/")[-1] if "/" in dataset_path else dataset_path
            )

            return DatasetSummary(
                name=dataset_name,
                path=dataset_path,
                total_episodes=total_episodes,
                total_frames=info_meta.total_frames,
                episode_review_percentage=review_percentage,
                episode_quality_distribution=quality_distribution,
            )

        except Exception as e:
            logger.error(f"Failed to generate summary for dataset {dataset_path}: {e}")
            raise SummaryGenerationError(f"Failed to generate dataset summary: {e}")

    async def _read_dataset_info(self, dataset_path: str) -> InfoMeta:
        """Read and parse dataset info.json."""
        try:
            info_path = f"{dataset_path.strip('/')}/meta/info.json"
            info_content = await self.storage.read_file_content(info_path)

            if isinstance(info_content, bytes):
                info_content = info_content.decode("utf-8")

            info_dict = json.loads(info_content)
            return InfoMeta.model_validate(info_dict)

        except Exception as e:
            logger.error(f"Failed to read dataset info for {dataset_path}: {e}")
            raise SummaryGenerationError(f"Failed to read dataset info: {e}")

    async def _read_episodes_meta(self, dataset_path: str) -> List[EpisodeInfoMeta]:
        """Read and parse dataset episodes.jsonl."""
        try:
            episodes_path = f"{dataset_path.strip('/')}/meta/episodes.jsonl"
            episodes_content = await self.storage.read_file_content(episodes_path)

            if isinstance(episodes_content, bytes):
                episodes_content = episodes_content.decode("utf-8")

            episodes = []
            for line_num, line in enumerate(episodes_content.strip().split("\n")):
                if line.strip():  # Skip empty lines
                    try:
                        episode_dict = json.loads(line)
                        episode_meta = EpisodeInfoMeta.model_validate(episode_dict)
                        episodes.append(episode_meta)
                    except Exception as e:
                        logger.warning(
                            f"Failed to parse episode {line_num} in {dataset_path}: {e}"
                        )
                        # Continue with other episodes
                        continue

            return episodes

        except Exception as e:
            logger.error(f"Failed to read episodes for {dataset_path}: {e}")
            raise SummaryGenerationError(f"Failed to read episodes: {e}")

    async def _get_current_commit(self, repo: str, branch: str) -> str:
        """Get current commit ID from LakeFS."""
        try:
            if self.lakefs:
                branch_info = self.lakefs.get_branch(repo_name=repo, branch_name=branch)
                return branch_info["commit_id"]
            else:
                # Fallback if LakeFS not available
                logger.warning("LakeFS not available, using placeholder commit ID")
                return "unknown"

        except Exception as e:
            logger.warning(f"Failed to get commit ID from LakeFS: {e}")
            return "unknown"

    async def validate_repo_branch(self, repo: str, branch: str) -> bool:
        """Validate that the repo and branch exist."""
        try:
            if self.lakefs:
                # Check if repo exists
                repos = self.lakefs.list_repositories()
                repo_exists = any(r["id"] == repo for r in repos)
                if not repo_exists:
                    return False

                # Check if branch exists
                branches = self.lakefs.list_branches(repo_name=repo)
                branch_exists = any(b["id"] == branch for b in branches)
                return branch_exists
            else:
                # If LakeFS not available, assume valid
                logger.warning("LakeFS not available, skipping repo/branch validation")
                return True

        except Exception as e:
            logger.error(f"Failed to validate repo/branch {repo}/{branch}: {e}")
            return False

    def _aggregate_skills(
        self, dataset_infos: List[InfoMeta]
    ) -> dict[str, SkillSummary]:
        """Aggregate skills across all datasets, merging skills with same keys."""
        aggregated = {}

        for info_meta in dataset_infos:
            # Skip if dataset has no skills
            if not info_meta.skills:
                continue

            # Iterate through each skill in the dataset
            for skill_name, skill_data in info_meta.skills.items():
                if skill_name in aggregated:
                    # Skill already exists, merge the data
                    aggregated[skill_name].episode_nums += skill_data.get(
                        "episode_nums", 0
                    )
                    aggregated[skill_name].num_of_frames += skill_data.get(
                        "num_of_frames", 0
                    )
                else:
                    # New skill, create entry
                    aggregated[skill_name] = SkillSummary(
                        episode_nums=skill_data.get("episode_nums", 0),
                        num_of_frames=skill_data.get("num_of_frames", 0),
                    )

        logger.info(f"Aggregated {len(aggregated)} unique skills across datasets")
        return aggregated
