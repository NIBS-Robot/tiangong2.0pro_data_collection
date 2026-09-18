"""Backward-compatible job manager that delegates to UnifiedJobManager."""

import logging
from typing import Dict, Optional
from .unified_job_manager import unified_job_manager
from .unified_job_store import JobStatus
from .unified_handlers import register_dataset_inspection

logger = logging.getLogger(__name__)


class JobInfo:
    """Backward-compatible JobInfo wrapper around UnifiedJobInfo."""

    def __init__(self, dataset_path: str, inspection_type: str):
        self.dataset_path = dataset_path
        self.inspection_type = inspection_type
        self._job_key = unified_job_manager.make_job_key(
            "dataset", dataset_path, inspection_type
        )
        self._unified_job = None

    def _sync_from_unified(self):
        """Sync state from unified job manager."""
        self._unified_job = unified_job_manager.get_job_info(self._job_key)

    @property
    def status(self):
        self._sync_from_unified()
        return self._unified_job.status if self._unified_job else JobStatus.IDLE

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
    def job_key(self) -> str:
        return f"{self.dataset_path}:{self.inspection_type}"

    @property
    def elapsed_seconds(self) -> float:
        self._sync_from_unified()
        return self._unified_job.elapsed_seconds if self._unified_job else 0.0

    def to_dict(self) -> dict:
        self._sync_from_unified()
        if self._unified_job:
            base_dict = self._unified_job.to_dict()
            # Add backward-compatible fields
            base_dict["dataset_path"] = self.dataset_path
            base_dict["inspection_type"] = self.inspection_type
            return base_dict
        return {
            "dataset_path": self.dataset_path,
            "inspection_type": self.inspection_type,
            "status": "idle",
            "progress": 0.0,
            "message": "",
            "started_at": None,
            "completed_at": None,
            "elapsed_seconds": 0.0,
            "error": None,
        }


class JobManager:
    """
    Backward-compatible wrapper around UnifiedJobManager for dataset inspections.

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
        logger.info("JobManager (backward-compatible wrapper) initialized")

    def register_inspection(self, inspection_type: str, handler):
        """
        Register a handler function for an inspection type.

        This is kept for backward compatibility but the handler parameter is ignored.
        The actual handlers are managed by UnifiedJobManager.

        Args:
            inspection_type: Type of inspection
            handler: Handler function (ignored, for backward compatibility)
        """
        # Register with unified manager
        register_dataset_inspection(inspection_type)
        logger.info(
            f"Registered inspection type (via unified manager): {inspection_type}"
        )

    def get_job_info(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[JobInfo]:
        """Get information about a job."""
        job_key = unified_job_manager.make_job_key(
            "dataset", dataset_path, inspection_type
        )
        unified_job = unified_job_manager.get_job_info(job_key)

        if unified_job is None:
            return None

        # Create backward-compatible JobInfo
        job_info = JobInfo(dataset_path, inspection_type)
        return job_info

    def start_inspection(
        self, dataset_path: str, inspection_type: str, force: bool = False
    ) -> dict:
        """Start or get status of an inspection job."""
        job_key = unified_job_manager.make_job_key(
            "dataset", dataset_path, inspection_type
        )
        job_type = f"dataset:{inspection_type}"

        return unified_job_manager.start_job(
            job_key=job_key, job_type=job_type, force=force, dataset_path=dataset_path
        )

    def get_all_jobs(self) -> Dict[str, JobInfo]:
        """Get all dataset inspection jobs."""
        all_unified_jobs = unified_job_manager.get_jobs_by_prefix("dataset:")

        jobs_dict = {}
        for unified_job in all_unified_jobs:
            # Parse job key: "dataset:{dataset_path}:{inspection_type}"
            parts = unified_job.job_key.split(":", 2)
            if len(parts) >= 3:
                _, dataset_path, inspection_type = parts
                job_info = JobInfo(dataset_path, inspection_type)
                jobs_dict[job_info.job_key] = job_info

        return jobs_dict

    def shutdown(self):
        """Shutdown the process pool gracefully."""
        unified_job_manager.shutdown()

    def __del__(self):
        """Destructor to ensure cleanup."""
        try:
            self.shutdown()
        except Exception:
            pass


# Global instance
job_manager = JobManager()
