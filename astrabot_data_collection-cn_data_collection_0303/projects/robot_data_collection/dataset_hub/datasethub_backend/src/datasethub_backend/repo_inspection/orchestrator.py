"""Orchestrator for coordinating repo-level inspections."""

import logging
from datetime import datetime, timezone
from typing import Dict, Any

from ..inspection.unified_job_info import UnifiedJobInfo
from .summary_generator import DatasetSummaryGenerator, SummaryGenerationError
from .storage import RepoInspectionStorage

logger = logging.getLogger(__name__)

# Keep old imports for backward compatibility
try:
    from .repo_job_manager import RepoJobInfo, RepoJobStatus
except ImportError:
    pass


class RepoInspectionOrchestrator:
    """Orchestrates repo-level inspections across multiple datasets."""

    def __init__(self, job_manager=None):
        self.job_manager = job_manager  # Optional for backward compatibility
        self.summary_generator = DatasetSummaryGenerator()
        self.storage = RepoInspectionStorage()

    async def run_inspection_unified(
        self, job: UnifiedJobInfo, repo: str, branch: str, inspection_type: str
    ):
        """
        Run a repo-level inspection using unified job manager.

        Args:
            job: UnifiedJobInfo instance
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection
        """
        try:
            logger.info(f"Starting repo inspection: {repo}/{branch}:{inspection_type}")

            # Route to appropriate inspection handler
            if inspection_type == "dataset_summary":
                await self._run_dataset_summary_inspection_unified(job, repo, branch)
            else:
                raise ValueError(f"Unknown inspection type: {inspection_type}")

        except Exception as e:
            logger.error(f"Repo inspection failed: {e}")
            job.mark_failed(str(e))
            raise

    async def run_inspection(self, job):
        """
        Run a repo-level inspection (backward compatibility).

        Supports both old RepoJobInfo and new UnifiedJobInfo.
        """
        # Check if it's the new unified job
        if isinstance(job, UnifiedJobInfo):
            # Extract repo/branch/inspection_type from metadata
            repo = job.metadata.get("repo")
            branch = job.metadata.get("branch")
            inspection_type = job.metadata.get("inspection_type")
            return await self.run_inspection_unified(job, repo, branch, inspection_type)

        # Old path for backward compatibility
        try:
            logger.info(f"Starting repo inspection (legacy): {job.job_key}")

            # Route to appropriate inspection handler
            if job.inspection_type == "dataset_summary":
                await self._run_dataset_summary_inspection(job)
            else:
                raise ValueError(f"Unknown inspection type: {job.inspection_type}")

        except Exception as e:
            logger.error(f"Repo inspection failed: {e}")
            job.status = RepoJobStatus.FAILED
            job.error = str(e)
            job.message = f"Inspection failed: {str(e)}"
            raise

    async def _run_dataset_summary_inspection_unified(
        self, job: UnifiedJobInfo, repo: str, branch: str
    ):
        """Run dataset summary inspection using unified job manager."""
        try:
            # Phase 1: Validate repo/branch
            job.update_status(
                progress=2.0, message="Validating repository and branch..."
            )

            is_valid = await self.summary_generator.validate_repo_branch(repo, branch)
            if not is_valid:
                raise ValueError(f"Repository {repo} or branch {branch} not found")

            # Phase 2: Generate summary
            job.update_status(
                progress=5.0, message="Discovering datasets and generating summary..."
            )

            result = await self.summary_generator.generate_repo_summary(repo, branch)

            # Phase 3: Store results
            job.update_status(progress=85.0, message="Storing results...")

            await self.storage.save_repo_result(
                repo=repo,
                branch=branch,
                inspection_type="dataset_summary",
                result=result.model_dump(),
                computation_time=job.elapsed_seconds,
            )

            # Phase 4: Complete
            job.mark_completed(result=result.model_dump())
            logger.info(f"Completed repo inspection: {repo}/{branch}:dataset_summary")

        except SummaryGenerationError as e:
            logger.error(f"Summary generation failed: {e}")
            job.mark_failed(str(e))
            raise

        except Exception as e:
            logger.error(f"Unexpected error in dataset summary inspection: {e}")
            job.mark_failed(str(e))
            raise

    async def _run_dataset_summary_inspection(self, job):
        """Run dataset summary inspection (backward compatibility)."""
        try:
            # Phase 1: Validate repo/branch
            job.status = RepoJobStatus.DISCOVERING_DATASETS
            job.message = "Validating repository and branch..."
            job.progress = 2.0

            is_valid = await self.summary_generator.validate_repo_branch(
                job.repo, job.branch
            )
            if not is_valid:
                raise ValueError(
                    f"Repository {job.repo} or branch {job.branch} not found"
                )

            # Phase 2: Generate summary
            job.message = "Discovering datasets and generating summary..."
            job.progress = 5.0

            result = await self.summary_generator.generate_repo_summary(
                job.repo, job.branch
            )

            # Phase 3: Store results
            job.status = RepoJobStatus.AGGREGATING_RESULTS
            job.message = "Storing results..."
            job.progress = 85.0

            await self.storage.save_repo_result(
                repo=job.repo,
                branch=job.branch,
                inspection_type=job.inspection_type,
                result=result.model_dump(),
                computation_time=job.elapsed_seconds,
            )

            # Phase 4: Complete
            job.status = RepoJobStatus.COMPLETED
            job.message = "Inspection completed successfully"
            job.progress = 100.0
            job.result = result.model_dump()
            job.completed_at = datetime.now(timezone.utc)

            logger.info(f"Completed repo inspection: {job.job_key}")

        except SummaryGenerationError as e:
            logger.error(f"Summary generation failed: {e}")
            job.status = RepoJobStatus.FAILED
            job.error = str(e)
            job.message = f"Summary generation failed: {str(e)}"
            raise

        except Exception as e:
            logger.error(f"Unexpected error in dataset summary inspection: {e}")
            job.status = RepoJobStatus.FAILED
            job.error = str(e)
            job.message = f"Unexpected error: {str(e)}"
            raise

    async def _run_future_inspection_type(self, job: RepoJobInfo):
        """Template for future inspection types (e.g., first_frame_variance_grid)."""
        try:
            # Phase 1: Discover datasets
            job.status = RepoJobStatus.DISCOVERING_DATASETS
            job.message = "Discovering datasets..."
            job.progress = 5.0

            # TODO: Implement dataset discovery and add to job.dataset_jobs
            # datasets = await self._discover_datasets(job.repo, job.branch)
            # for dataset_path in datasets:
            #     job.add_dataset_job(dataset_path)

            # Phase 2: Process datasets in parallel
            job.status = RepoJobStatus.PROCESSING_DATASETS
            job.message = "Processing datasets..."

            # TODO: Process each dataset using existing inspection handlers
            # await self._process_datasets_in_parallel(job)

            # Phase 3: Aggregate results
            job.status = RepoJobStatus.AGGREGATING_RESULTS
            job.message = "Aggregating results..."
            job.progress = 85.0

            # TODO: Aggregate individual dataset results into repo-level result
            # aggregated_result = await self._aggregate_dataset_results(job)

            # Phase 4: Store and complete
            # await self.storage.save_repo_result(...)
            job.status = RepoJobStatus.COMPLETED
            job.progress = 100.0

            logger.info(f"Completed repo inspection: {job.job_key}")

        except Exception as e:
            logger.error(f"Future inspection type failed: {e}")
            job.status = RepoJobStatus.FAILED
            job.error = str(e)
            job.message = f"Inspection failed: {str(e)}"
            raise

    async def _discover_datasets(self, repo: str, branch: str) -> list[str]:
        """Discover datasets in repo/branch for future inspection types."""
        # This would be used for inspection types that need to process individual datasets
        # For now, dataset_summary handles discovery internally
        pass

    async def _process_datasets_in_parallel(self, job: RepoJobInfo):
        """Process multiple datasets in parallel for future inspection types."""
        # This would coordinate parallel execution of dataset-level inspections
        # and update job progress based on completion
        pass

    async def _aggregate_dataset_results(self, job: RepoJobInfo) -> Dict[str, Any]:
        """Aggregate individual dataset results into repo-level result."""
        # This would collect results from all dataset jobs and create
        # an aggregated visualization or summary
        pass
