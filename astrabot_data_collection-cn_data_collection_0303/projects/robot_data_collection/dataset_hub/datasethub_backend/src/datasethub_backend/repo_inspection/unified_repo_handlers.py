"""Handlers for repo-level inspections using unified job manager."""

import logging
from ..inspection.unified_job_info import UnifiedJobInfo
from ..inspection.unified_job_manager import unified_job_manager

logger = logging.getLogger(__name__)


async def repo_inspection_handler(
    job: UnifiedJobInfo, repo: str, branch: str, inspection_type: str
):
    """
    Handler for repo-level inspections.

    This orchestrates the repo-level inspection (e.g., dataset_summary)
    using the appropriate orchestrator.

    Args:
        job: UnifiedJobInfo instance
        repo: Repository name
        branch: Branch name
        inspection_type: Type of repo inspection
    """
    try:
        # Import here to avoid circular imports
        from .orchestrator import RepoInspectionOrchestrator

        # Update metadata
        job.update_metadata(repo=repo, branch=branch, inspection_type=inspection_type)

        # Create orchestrator (it doesn't need the old job manager anymore)
        orchestrator = RepoInspectionOrchestrator(job_manager=None)

        # Run inspection - the orchestrator will update job progress
        await orchestrator.run_inspection_unified(job, repo, branch, inspection_type)

        logger.info(
            f"Repo inspection completed for {repo}/{branch}:{inspection_type} in {job.elapsed_seconds:.2f}s"
        )

    except Exception as e:
        logger.error(
            f"Repo inspection failed for {repo}/{branch}:{inspection_type}: {str(e)}",
            exc_info=True,
        )
        job.mark_failed(str(e))
        raise


def register_repo_inspection(inspection_type: str):
    """
    Register a repo inspection type with the unified job manager.

    Args:
        inspection_type: Type of repo inspection (e.g., "dataset_summary")
    """
    job_type = f"repo:{inspection_type}"

    async def handler(job: UnifiedJobInfo, repo: str, branch: str):
        await repo_inspection_handler(job, repo, branch, inspection_type)

    unified_job_manager.register_handler(job_type, handler)
    logger.info(f"Registered repo inspection: {inspection_type}")


# Auto-register known repo inspections
register_repo_inspection("dataset_summary")
