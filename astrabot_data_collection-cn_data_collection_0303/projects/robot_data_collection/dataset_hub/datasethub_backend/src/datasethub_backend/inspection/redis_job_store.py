"""Redis-based job storage for distributed job management."""

import json
from typing import Dict, Optional, List, Any
from datetime import datetime
from enum import Enum
import redis
import logging

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RedisJobStore:
    """
    Redis-based storage for job information.

    This class provides distributed job storage that works across multiple
    backend instances. All job state is persisted in Redis with automatic TTL.
    """

    # Key prefixes for different data types
    JOB_KEY_PREFIX = "job:"  # job:{dataset_path}:{inspection_type}
    JOB_LOCK_PREFIX = "job_lock:"  # job_lock:{dataset_path}:{inspection_type}
    JOB_INDEX_KEY = "job_index"  # Set of all job keys

    # TTL settings (in seconds)
    JOB_TTL = 7 * 24 * 60 * 60  # 7 days for completed jobs
    LOCK_TTL = 300  # 5 minutes for job locks

    def __init__(self, redis_client: redis.Redis):
        """
        Initialize the Redis job store.

        Args:
            redis_client: Configured Redis client instance
        """
        self.redis = redis_client

    def _make_job_key(self, dataset_path: str, inspection_type: str) -> str:
        """Create Redis key for a job."""
        return f"{self.JOB_KEY_PREFIX}{dataset_path}:{inspection_type}"

    def _make_lock_key(self, dataset_path: str, inspection_type: str) -> str:
        """Create Redis key for a job lock."""
        return f"{self.JOB_LOCK_PREFIX}{dataset_path}:{inspection_type}"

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

    def acquire_lock(
        self, dataset_path: str, inspection_type: str, ttl: int = LOCK_TTL
    ) -> bool:
        """
        Try to acquire a distributed lock for a job.

        Uses Redis SET NX EX for atomic lock acquisition.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection
            ttl: Lock timeout in seconds (default 5 minutes)

        Returns:
            True if lock was acquired, False if already locked
        """
        lock_key = self._make_lock_key(dataset_path, inspection_type)
        # SET NX EX: Set if Not eXists with EXpiration
        acquired = self.redis.set(lock_key, "locked", nx=True, ex=ttl)
        return bool(acquired)

    def release_lock(self, dataset_path: str, inspection_type: str):
        """Release the distributed lock for a job."""
        lock_key = self._make_lock_key(dataset_path, inspection_type)
        self.redis.delete(lock_key)

    def store_job(
        self,
        dataset_path: str,
        inspection_type: str,
        status: JobStatus,
        progress: float = 0.0,
        message: str = "",
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
    ) -> bool:
        """
        Store or update job information in Redis.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection
            status: Current job status
            progress: Progress percentage (0-100)
            message: Status message
            started_at: When job started
            completed_at: When job completed
            error: Error message if failed
            result: Job result data

        Returns:
            True if stored successfully
        """
        job_key = self._make_job_key(dataset_path, inspection_type)

        job_data = {
            "dataset_path": dataset_path,
            "inspection_type": inspection_type,
            "status": status.value,
            "progress": progress,
            "message": message,
            "started_at": started_at,
            "completed_at": completed_at,
            "error": error,
            "result": result,
        }

        try:
            # Serialize and store in Redis
            job_json = self._serialize_job(job_data)
            self.redis.set(job_key, job_json)

            # Add to job index
            self.redis.sadd(self.JOB_INDEX_KEY, job_key)

            # Set TTL for completed/failed jobs
            if status in [JobStatus.COMPLETED, JobStatus.FAILED]:
                self.redis.expire(job_key, self.JOB_TTL)

            return True
        except Exception as e:
            logger.error(f"Failed to store job {job_key}: {e}")
            return False

    def get_job(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve job information from Redis.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection

        Returns:
            Job data dict or None if not found
        """
        job_key = self._make_job_key(dataset_path, inspection_type)

        try:
            job_json = self.redis.get(job_key)
            if job_json is None:
                return None

            return self._deserialize_job(job_json)
        except Exception as e:
            logger.error(f"Failed to get job {job_key}: {e}")
            return None

    def update_job(
        self,
        dataset_path: str,
        inspection_type: str,
        status: Optional[JobStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
    ) -> bool:
        """
        Update specific fields of an existing job.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection
            status: New status (optional)
            progress: New progress (optional)
            message: New message (optional)
            completed_at: Completion time (optional)
            error: Error message (optional)
            result: Job result (optional)

        Returns:
            True if updated successfully, False if job doesn't exist
        """
        # Get existing job data
        job_data = self.get_job(dataset_path, inspection_type)
        if job_data is None:
            return False

        # Update only provided fields
        if status is not None:
            job_data["status"] = status.value
        if progress is not None:
            job_data["progress"] = progress
        if message is not None:
            job_data["message"] = message
        if completed_at is not None:
            job_data["completed_at"] = completed_at
        if error is not None:
            job_data["error"] = error
        if result is not None:
            job_data["result"] = result

        # Store updated job
        return self.store_job(
            dataset_path=dataset_path,
            inspection_type=inspection_type,
            status=JobStatus(job_data["status"]),
            progress=job_data["progress"],
            message=job_data["message"],
            started_at=job_data.get("started_at"),
            completed_at=job_data.get("completed_at"),
            error=job_data.get("error"),
            result=job_data.get("result"),
        )

    def delete_job(self, dataset_path: str, inspection_type: str) -> bool:
        """
        Delete a job from Redis.

        Args:
            dataset_path: Path to the dataset
            inspection_type: Type of inspection

        Returns:
            True if deleted successfully
        """
        job_key = self._make_job_key(dataset_path, inspection_type)

        try:
            # Remove from index
            self.redis.srem(self.JOB_INDEX_KEY, job_key)

            # Delete job data
            self.redis.delete(job_key)

            # Delete lock if exists
            lock_key = self._make_lock_key(dataset_path, inspection_type)
            self.redis.delete(lock_key)

            return True
        except Exception as e:
            logger.error(f"Failed to delete job {job_key}: {e}")
            return False

    def list_all_jobs(self) -> List[Dict[str, Any]]:
        """
        List all jobs from Redis.

        Returns:
            List of all job data dicts
        """
        try:
            # Get all job keys from index
            job_keys = self.redis.smembers(self.JOB_INDEX_KEY)

            jobs = []
            for job_key in job_keys:
                job_json = self.redis.get(job_key)
                if job_json:
                    try:
                        job_data = self._deserialize_job(job_json)
                        jobs.append(job_data)
                    except Exception as e:
                        logger.warning(
                            f"Failed to deserialize job {job_key}: {e}, removing from index"
                        )
                        self.redis.srem(self.JOB_INDEX_KEY, job_key)
                else:
                    # Job expired but still in index, remove it
                    self.redis.srem(self.JOB_INDEX_KEY, job_key)

            return jobs
        except Exception as e:
            logger.error(f"Failed to list jobs: {e}")
            return []

    def cleanup_expired_jobs(self):
        """
        Clean up expired jobs from the index.

        This method removes job keys from the index if the job data no longer exists.
        Redis TTL automatically removes the job data, but we need to clean the index.
        """
        try:
            job_keys = self.redis.smembers(self.JOB_INDEX_KEY)

            for job_key in job_keys:
                if not self.redis.exists(job_key):
                    self.redis.srem(self.JOB_INDEX_KEY, job_key)
                    logger.debug(f"Removed expired job from index: {job_key}")

        except Exception as e:
            logger.error(f"Failed to cleanup expired jobs: {e}")

    def get_job_count(self) -> int:
        """Get the total number of jobs in Redis."""
        try:
            return self.redis.scard(self.JOB_INDEX_KEY)
        except Exception as e:
            logger.error(f"Failed to get job count: {e}")
            return 0

    def health_check(self) -> bool:
        """
        Check if Redis connection is healthy.

        Returns:
            True if Redis is accessible
        """
        try:
            self.redis.ping()
            return True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            return False
