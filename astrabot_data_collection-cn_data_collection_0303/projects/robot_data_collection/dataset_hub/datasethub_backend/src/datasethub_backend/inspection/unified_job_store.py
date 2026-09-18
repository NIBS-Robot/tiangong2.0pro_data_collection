"""Unified Redis-based job storage for all inspection types."""

import json
from typing import Dict, Optional, List, Any
from datetime import datetime
from enum import Enum
import redis
import logging

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    """Universal job statuses for all job types."""

    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class UnifiedJobStore:
    """
    Unified Redis-based storage for all job types (dataset and repo inspections).

    Treats all jobs uniformly - whether it's a dataset inspection or repo-level
    aggregation, they're just tasks with a unique key.
    """

    # Key prefixes
    JOB_KEY_PREFIX = "ujob:"  # ujob:{job_key}
    JOB_LOCK_PREFIX = "ujob_lock:"  # ujob_lock:{job_key}
    JOB_INDEX_KEY = "ujob_index"  # Set of all job keys

    # TTL settings (in seconds)
    JOB_TTL = 7 * 24 * 60 * 60  # 7 days for completed jobs
    LOCK_TTL = 300  # 5 minutes for job locks

    def __init__(self, redis_client: redis.Redis):
        """
        Initialize the unified job store.

        Args:
            redis_client: Configured Redis client instance
        """
        self.redis = redis_client

    def _make_job_key(self, job_key: str) -> str:
        """Create Redis key for a job."""
        return f"{self.JOB_KEY_PREFIX}{job_key}"

    def _make_lock_key(self, job_key: str) -> str:
        """Create Redis key for a job lock."""
        return f"{self.JOB_LOCK_PREFIX}{job_key}"

    def _serialize_job(self, job_data: Dict[str, Any]) -> str:
        """
        Serialize job data to JSON string.

        Handles datetime objects by converting them to ISO format strings.
        """

        def datetime_handler(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        return json.dumps(job_data, default=datetime_handler)

    def _deserialize_job(self, job_json: str) -> Dict[str, Any]:
        """
        Deserialize job data from JSON string.

        Converts ISO format datetime strings back to datetime objects.
        """
        job_data = json.loads(job_json)

        # Convert datetime strings back to datetime objects
        for field in ["started_at", "completed_at"]:
            if field in job_data and job_data[field]:
                job_data[field] = datetime.fromisoformat(job_data[field])

        return job_data

    def acquire_lock(self, job_key: str, ttl: int = LOCK_TTL) -> bool:
        """
        Try to acquire a distributed lock for a job.

        Uses Redis SET NX EX for atomic lock acquisition.

        Args:
            job_key: Unique job identifier
            ttl: Lock timeout in seconds (default 5 minutes)

        Returns:
            True if lock was acquired, False if already locked
        """
        lock_key = self._make_lock_key(job_key)
        acquired = self.redis.set(lock_key, "locked", nx=True, ex=ttl)
        return bool(acquired)

    def release_lock(self, job_key: str):
        """Release the distributed lock for a job."""
        lock_key = self._make_lock_key(job_key)
        self.redis.delete(lock_key)

    def store_job(
        self,
        job_key: str,
        status: JobStatus,
        progress: float = 0.0,
        message: str = "",
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Store or update job information in Redis.

        Args:
            job_key: Unique job identifier
            status: Current job status
            progress: Progress percentage (0-100)
            message: Status message
            started_at: When job started
            completed_at: When job completed
            error: Error message if failed
            result: Job result data
            metadata: Additional metadata (e.g., dataset count, repo info, etc.)

        Returns:
            True if stored successfully
        """
        redis_job_key = self._make_job_key(job_key)

        job_data = {
            "job_key": job_key,
            "status": status.value,
            "progress": progress,
            "message": message,
            "started_at": started_at,
            "completed_at": completed_at,
            "error": error,
            "result": result,
            "metadata": metadata or {},
        }

        try:
            # Serialize and store
            job_json = self._serialize_job(job_data)
            self.redis.set(redis_job_key, job_json, ex=self.JOB_TTL)

            # Add to job index
            self.redis.sadd(self.JOB_INDEX_KEY, job_key)

            return True

        except Exception as e:
            logger.error(f"Failed to store job {job_key}: {e}")
            return False

    def update_job(
        self,
        job_key: str,
        status: Optional[JobStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update existing job information in Redis.

        Only updates provided fields, leaves others unchanged.

        Args:
            job_key: Unique job identifier
            status: New job status (if provided)
            progress: New progress (if provided)
            message: New message (if provided)
            completed_at: Completion time (if provided)
            error: Error message (if provided)
            result: Job result (if provided)
            metadata: Additional metadata to merge (if provided)

        Returns:
            True if updated successfully
        """
        # Get existing job
        existing_job = self.get_job(job_key)
        if existing_job is None:
            logger.warning(f"Cannot update non-existent job: {job_key}")
            return False

        # Update fields
        if status is not None:
            existing_job["status"] = status.value
        if progress is not None:
            existing_job["progress"] = progress
        if message is not None:
            existing_job["message"] = message
        if completed_at is not None:
            existing_job["completed_at"] = completed_at
        if error is not None:
            existing_job["error"] = error
        if result is not None:
            existing_job["result"] = result
        if metadata is not None:
            # Merge metadata
            existing_metadata = existing_job.get("metadata", {})
            existing_metadata.update(metadata)
            existing_job["metadata"] = existing_metadata

        # Store updated job
        redis_job_key = self._make_job_key(job_key)
        try:
            job_json = self._serialize_job(existing_job)
            self.redis.set(redis_job_key, job_json, ex=self.JOB_TTL)
            return True
        except Exception as e:
            logger.error(f"Failed to update job {job_key}: {e}")
            return False

    def get_job(self, job_key: str) -> Optional[Dict[str, Any]]:
        """
        Get job information from Redis.

        Args:
            job_key: Unique job identifier

        Returns:
            Job data dict or None if not found
        """
        redis_job_key = self._make_job_key(job_key)

        try:
            job_json = self.redis.get(redis_job_key)
            if job_json is None:
                return None

            return self._deserialize_job(job_json)

        except Exception as e:
            logger.error(f"Failed to get job {job_key}: {e}")
            return None

    def delete_job(self, job_key: str) -> bool:
        """
        Delete a job from Redis.

        Args:
            job_key: Unique job identifier

        Returns:
            True if deleted successfully
        """
        redis_job_key = self._make_job_key(job_key)

        try:
            # Delete job data
            self.redis.delete(redis_job_key)

            # Remove from index
            self.redis.srem(self.JOB_INDEX_KEY, job_key)

            # Delete lock if exists
            lock_key = self._make_lock_key(job_key)
            self.redis.delete(lock_key)

            return True

        except Exception as e:
            logger.error(f"Failed to delete job {job_key}: {e}")
            return False

    def list_all_jobs(self) -> List[Dict[str, Any]]:
        """
        List all jobs from Redis.

        Returns:
            List of job data dicts from all backend instances
        """
        try:
            # Get all job keys from index
            job_keys = self.redis.smembers(self.JOB_INDEX_KEY)

            jobs = []
            for job_key_bytes in job_keys:
                job_key = (
                    job_key_bytes.decode("utf-8")
                    if isinstance(job_key_bytes, bytes)
                    else job_key_bytes
                )
                job_data = self.get_job(job_key)
                if job_data:
                    jobs.append(job_data)

            return jobs

        except Exception as e:
            logger.error(f"Failed to list all jobs: {e}")
            return []

    def cleanup_completed_jobs(self, older_than_days: int = 7):
        """
        Clean up completed jobs older than specified days.

        Args:
            older_than_days: Remove jobs completed more than this many days ago
        """
        try:
            all_jobs = self.list_all_jobs()
            now = datetime.now()

            for job_data in all_jobs:
                if job_data["status"] in ["completed", "failed"]:
                    completed_at = job_data.get("completed_at")
                    if completed_at:
                        age_days = (now - completed_at).days
                        if age_days > older_than_days:
                            self.delete_job(job_data["job_key"])
                            logger.info(f"Cleaned up old job: {job_data['job_key']}")

        except Exception as e:
            logger.error(f"Failed to cleanup old jobs: {e}")
