"""Unified job information class for all inspection types."""

from typing import Optional, Any, Dict
from datetime import datetime, timezone
from .unified_job_store import JobStatus


class UnifiedJobInfo:
    """
    Information about any inspection job (dataset or repo level).

    All jobs are treated uniformly with a unique job_key.
    """

    def __init__(self, job_key: str, job_store=None):
        """
        Initialize job info.

        Args:
            job_key: Unique identifier for this job (e.g., "dataset:{path}:{type}" or "repo:{repo}:{branch}:{type}")
            job_store: Optional reference to UnifiedJobStore for persistence
        """
        self.job_key = job_key
        self._job_store = job_store

        # Core fields
        self.status = JobStatus.IDLE
        self.progress = 0.0
        self.message = ""
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.error: Optional[str] = None
        self.result: Optional[Any] = None

        # Extensible metadata for job-specific fields
        # e.g., {"total_datasets": 10, "completed_datasets": 5} for repo jobs
        # e.g., {"episodes_processed": 100} for dataset jobs
        self.metadata: Dict[str, Any] = {}

    @property
    def elapsed_seconds(self) -> float:
        """Calculate elapsed time in seconds."""
        if self.started_at:
            end_time = self.completed_at or datetime.now(timezone.utc)
            return (end_time - self.started_at).total_seconds()
        return 0.0

    def update_status(
        self,
        status: Optional[JobStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
    ):
        """
        Update job status and optionally persist to Redis.

        Args:
            status: New status
            progress: New progress percentage
            message: New status message
        """
        if status is not None:
            self.status = status
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message

        # Persist to Redis if store is available
        if self._job_store:
            self._job_store.update_job(
                job_key=self.job_key,
                status=self.status,
                progress=self.progress,
                message=self.message,
            )

    def update_metadata(self, **kwargs):
        """
        Update metadata fields and persist to Redis.

        Args:
            **kwargs: Metadata fields to update
        """
        self.metadata.update(kwargs)

        # Persist to Redis if store is available
        if self._job_store:
            self._job_store.update_job(job_key=self.job_key, metadata=self.metadata)

    def mark_completed(self, result: Any = None):
        """Mark job as completed with optional result."""
        self.status = JobStatus.COMPLETED
        self.completed_at = datetime.now(timezone.utc)
        self.progress = 100.0
        self.message = "Job completed successfully"
        if result is not None:
            self.result = result

        # Persist to Redis if store is available
        if self._job_store:
            self._job_store.update_job(
                job_key=self.job_key,
                status=self.status,
                progress=self.progress,
                message=self.message,
                completed_at=self.completed_at,
                result=self.result,
            )

    def mark_failed(self, error: str):
        """Mark job as failed with error message."""
        self.status = JobStatus.FAILED
        self.completed_at = datetime.now(timezone.utc)
        self.error = error
        self.message = f"Job failed: {error}"

        # Persist to Redis if store is available
        if self._job_store:
            self._job_store.update_job(
                job_key=self.job_key,
                status=self.status,
                message=self.message,
                completed_at=self.completed_at,
                error=self.error,
            )

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "job_key": self.job_key,
            "status": self.status.value,
            "progress": self.progress,
            "message": self.message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat()
            if self.completed_at
            else None,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_redis_data(
        cls, job_data: Dict[str, Any], job_store=None
    ) -> "UnifiedJobInfo":
        """
        Create UnifiedJobInfo from Redis job data.

        Args:
            job_data: Dictionary from Redis
            job_store: Optional job store reference

        Returns:
            UnifiedJobInfo instance
        """
        job = cls(job_data["job_key"], job_store)
        job.status = JobStatus(job_data["status"])
        job.progress = job_data["progress"]
        job.message = job_data["message"]
        job.started_at = job_data.get("started_at")
        job.completed_at = job_data.get("completed_at")
        job.error = job_data.get("error")
        job.result = job_data.get("result")
        job.metadata = job_data.get("metadata", {})

        return job
