"""Backward-compatible repo job manager that delegates to UnifiedJobManager."""

from typing import Dict, Optional
import logging

from ..inspection.unified_job_manager import unified_job_manager
from ..inspection.unified_job_store import JobStatus

# Import handlers to register them
from .unified_repo_handlers import register_repo_inspection  # noqa: F401

logger = logging.getLogger(__name__)


class RepoJobStatus:
    """Backward-compatible status constants."""

    IDLE = JobStatus.IDLE
    DISCOVERING_DATASETS = JobStatus.RUNNING  # Map to RUNNING
    PROCESSING_DATASETS = JobStatus.RUNNING
    AGGREGATING_RESULTS = JobStatus.RUNNING
    COMPLETED = JobStatus.COMPLETED
    FAILED = JobStatus.FAILED


class RepoJobInfo:
    """Backward-compatible RepoJobInfo wrapper around UnifiedJobInfo."""

    def __init__(
        self, repo: str, branch: str, inspection_type: str, repo_job_store=None
    ):
        self.repo = repo
        self.branch = branch
        self.inspection_type = inspection_type
        self._job_key = unified_job_manager.make_job_key(
            "repo", repo, branch, inspection_type
        )
        self._unified_job = None
        self._repo_job_store = repo_job_store  # Ignored, for compatibility

    def _sync_from_unified(self):
        """Sync state from unified job manager."""
        self._unified_job = unified_job_manager.get_job_info(self._job_key)

    @property
    def job_key(self) -> str:
        return f"{self.repo}:{self.branch}:{self.inspection_type}"

    @property
    def status(self):
        self._sync_from_unified()
        if self._unified_job:
            # Map back to RepoJobStatus based on message
            if self._unified_job.status == JobStatus.RUNNING:
                if (
                    "Validating" in self._unified_job.message
                    or "Discovering" in self._unified_job.message
                ):
                    return RepoJobStatus.DISCOVERING_DATASETS
                elif "Storing" in self._unified_job.message:
                    return RepoJobStatus.AGGREGATING_RESULTS
                else:
                    return RepoJobStatus.PROCESSING_DATASETS
            return self._unified_job.status
        return JobStatus.IDLE

    @property
    def progress(self):
        self._sync_from_unified()
        return self._unified_job.progress if self._unified_job else 0.0

    @property
    def message(self):
        self._sync_from_unified()
        return self._unified_job.message if self._unified_job else ""

    @property
    def started_at(self):
        self._sync_from_unified()
        return self._unified_job.started_at if self._unified_job else None

    @property
    def completed_at(self):
        self._sync_from_unified()
        return self._unified_job.completed_at if self._unified_job else None

    @property
    def error(self):
        self._sync_from_unified()
        return self._unified_job.error if self._unified_job else None

    @property
    def result(self):
        self._sync_from_unified()
        return self._unified_job.result if self._unified_job else None

    @property
    def elapsed_seconds(self) -> float:
        self._sync_from_unified()
        return self._unified_job.elapsed_seconds if self._unified_job else 0.0

    # Compatibility properties for repo-specific fields
    @property
    def total_datasets(self):
        self._sync_from_unified()
        if self._unified_job:
            return self._unified_job.metadata.get("total_datasets", 0)
        return 0

    @property
    def completed_datasets(self):
        self._sync_from_unified()
        if self._unified_job:
            return self._unified_job.metadata.get("completed_datasets", 0)
        return 0

    @property
    def failed_datasets(self):
        self._sync_from_unified()
        if self._unified_job:
            return self._unified_job.metadata.get("failed_datasets", 0)
        return 0

    @property
    def dataset_jobs(self):
        """Return empty dict for compatibility."""
        return {}

    def to_dict(self) -> dict:
        self._sync_from_unified()
        if self._unified_job:
            base_dict = self._unified_job.to_dict()
            # Add backward-compatible fields
            base_dict["repo"] = self.repo
            base_dict["branch"] = self.branch
            base_dict["inspection_type"] = self.inspection_type
            base_dict["total_datasets"] = self.total_datasets
            base_dict["completed_datasets"] = self.completed_datasets
            base_dict["failed_datasets"] = self.failed_datasets
            base_dict["dataset_jobs"] = []
            return base_dict
        return {
            "repo": self.repo,
            "branch": self.branch,
            "inspection_type": self.inspection_type,
            "status": "idle",
            "progress": 0.0,
            "message": "",
            "started_at": None,
            "completed_at": None,
            "elapsed_seconds": 0.0,
            "error": None,
            "total_datasets": 0,
            "completed_datasets": 0,
            "failed_datasets": 0,
            "dataset_jobs": [],
        }


class RepoJobManager:
    """
    Backward-compatible wrapper around UnifiedJobManager for repo inspections.

    This maintains the old API while delegating to the unified manager.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True
        logger.info("RepoJobManager (backward-compatible wrapper) initialized")

    def get_job_info(
        self, repo: str, branch: str, inspection_type: str
    ) -> Optional[RepoJobInfo]:
        """Get information about a repo job."""
        job_key = unified_job_manager.make_job_key(
            "repo", repo, branch, inspection_type
        )
        unified_job = unified_job_manager.get_job_info(job_key)

        if unified_job is None:
            return None

        # Create backward-compatible RepoJobInfo
        return RepoJobInfo(repo, branch, inspection_type)

    def start_repo_inspection(
        self, repo: str, branch: str, inspection_type: str, force: bool = False
    ) -> dict:
        """Start or get status of a repo inspection job."""
        job_key = unified_job_manager.make_job_key(
            "repo", repo, branch, inspection_type
        )
        job_type = f"repo:{inspection_type}"

        return unified_job_manager.start_job(
            job_key=job_key, job_type=job_type, force=force, repo=repo, branch=branch
        )

    async def _run_repo_inspection(self, job: RepoJobInfo):
        """
        Run repo inspection in background (backward compatibility).

        This method is kept for compatibility but is not actually used
        since the unified manager handles execution.
        """
        logger.warning(
            "_run_repo_inspection called on backward-compatible wrapper (should not happen)"
        )

    def get_all_jobs(self) -> Dict[str, RepoJobInfo]:
        """Get all repo inspection jobs."""
        all_unified_jobs = unified_job_manager.get_jobs_by_prefix("repo:")

        jobs_dict = {}
        for unified_job in all_unified_jobs:
            # Parse job key: "repo:{repo}:{branch}:{inspection_type}"
            parts = unified_job.job_key.split(":", 3)
            if len(parts) >= 4:
                _, repo, branch, inspection_type = parts
                repo_job_info = RepoJobInfo(repo, branch, inspection_type)
                jobs_dict[repo_job_info.job_key] = repo_job_info

        return jobs_dict


# Global instance
repo_job_manager = RepoJobManager()
