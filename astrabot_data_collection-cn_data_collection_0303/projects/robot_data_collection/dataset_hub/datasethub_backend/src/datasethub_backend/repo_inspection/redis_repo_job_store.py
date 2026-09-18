"""Redis-based repo job storage for distributed job management."""

import json
from typing import Dict, Optional, List, Any
from datetime import datetime
from enum import Enum
import redis
import logging

logger = logging.getLogger(__name__)


class RepoJobStatus(Enum):
    IDLE = "idle"
    DISCOVERING_DATASETS = "discovering_datasets"
    PROCESSING_DATASETS = "processing_datasets"
    AGGREGATING_RESULTS = "aggregating_results"
    COMPLETED = "completed"
    FAILED = "failed"


class RedisRepoJobStore:
    """
    Redis-based storage for repo-level job information.

    This class provides distributed job storage that works across multiple
    backend instances. All repo job state is persisted in Redis with automatic TTL.
    """

    # Key prefixes for different data types
    REPO_JOB_KEY_PREFIX = "repo_job:"  # repo_job:{repo}:{branch}:{inspection_type}
    REPO_JOB_DATASETS_PREFIX = (
        "repo_job_datasets:"  # repo_job_datasets:{repo}:{branch}:{inspection_type}
    )
    REPO_JOB_DATASET_PREFIX = "repo_job_dataset:"  # repo_job_dataset:{repo}:{branch}:{inspection_type}:{dataset_path}
    REPO_JOB_LOCK_PREFIX = (
        "repo_job_lock:"  # repo_job_lock:{repo}:{branch}:{inspection_type}
    )
    REPO_JOB_INDEX_KEY = "repo_job_index"  # Set of all repo job keys

    # TTL settings (in seconds)
    REPO_JOB_TTL = 7 * 24 * 60 * 60  # 7 days for completed jobs
    LOCK_TTL = 300  # 5 minutes for job locks

    def __init__(self, redis_client: redis.Redis):
        """
        Initialize the Redis repo job store.

        Args:
            redis_client: Configured Redis client instance
        """
        self.redis = redis_client

    def _make_repo_job_key(self, repo: str, branch: str, inspection_type: str) -> str:
        """Create Redis key for a repo job."""
        return f"{self.REPO_JOB_KEY_PREFIX}{repo}:{branch}:{inspection_type}"

    def _make_datasets_key(self, repo: str, branch: str, inspection_type: str) -> str:
        """Create Redis key for repo job's dataset list."""
        return f"{self.REPO_JOB_DATASETS_PREFIX}{repo}:{branch}:{inspection_type}"

    def _make_dataset_key(
        self, repo: str, branch: str, inspection_type: str, dataset_path: str
    ) -> str:
        """Create Redis key for a specific dataset job within a repo job."""
        return f"{self.REPO_JOB_DATASET_PREFIX}{repo}:{branch}:{inspection_type}:{dataset_path}"

    def _make_lock_key(self, repo: str, branch: str, inspection_type: str) -> str:
        """Create Redis key for a repo job lock."""
        return f"{self.REPO_JOB_LOCK_PREFIX}{repo}:{branch}:{inspection_type}"

    def _serialize_data(self, data: Dict[str, Any]) -> str:
        """
        Serialize data to JSON string.

        Handles datetime objects by converting them to ISO format strings.
        """

        def datetime_handler(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        return json.dumps(data, default=datetime_handler)

    def _deserialize_data(self, json_str: str) -> Dict[str, Any]:
        """
        Deserialize data from JSON string.

        Converts ISO format datetime strings back to datetime objects.
        """
        data = json.loads(json_str)

        # Convert datetime strings back to datetime objects
        for field in ["started_at", "completed_at"]:
            if field in data and data[field]:
                data[field] = datetime.fromisoformat(data[field])

        return data

    def acquire_lock(
        self, repo: str, branch: str, inspection_type: str, ttl: int = LOCK_TTL
    ) -> bool:
        """
        Try to acquire a distributed lock for a repo job.

        Uses Redis SET NX EX for atomic lock acquisition.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection
            ttl: Lock timeout in seconds (default 5 minutes)

        Returns:
            True if lock was acquired, False if already locked
        """
        lock_key = self._make_lock_key(repo, branch, inspection_type)
        acquired = self.redis.set(lock_key, "locked", nx=True, ex=ttl)
        return bool(acquired)

    def release_lock(self, repo: str, branch: str, inspection_type: str):
        """Release the distributed lock for a repo job."""
        lock_key = self._make_lock_key(repo, branch, inspection_type)
        self.redis.delete(lock_key)

    def store_repo_job(
        self,
        repo: str,
        branch: str,
        inspection_type: str,
        status: RepoJobStatus,
        progress: float = 0.0,
        message: str = "",
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
        total_datasets: int = 0,
        completed_datasets: int = 0,
        failed_datasets: int = 0,
    ) -> bool:
        """
        Store or update repo job information in Redis.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection
            status: Current job status
            progress: Progress percentage (0-100)
            message: Status message
            started_at: When job started
            completed_at: When job completed
            error: Error message if failed
            result: Job result data
            total_datasets: Total number of datasets
            completed_datasets: Number of completed datasets
            failed_datasets: Number of failed datasets

        Returns:
            True if stored successfully
        """
        job_key = self._make_repo_job_key(repo, branch, inspection_type)

        job_data = {
            "repo": repo,
            "branch": branch,
            "inspection_type": inspection_type,
            "status": status.value,
            "progress": progress,
            "message": message,
            "started_at": started_at,
            "completed_at": completed_at,
            "error": error,
            "result": result,
            "total_datasets": total_datasets,
            "completed_datasets": completed_datasets,
            "failed_datasets": failed_datasets,
        }

        try:
            # Serialize and store in Redis
            job_json = self._serialize_data(job_data)
            self.redis.set(job_key, job_json)

            # Add to job index
            self.redis.sadd(self.REPO_JOB_INDEX_KEY, job_key)

            # Set TTL for completed/failed jobs
            if status in [RepoJobStatus.COMPLETED, RepoJobStatus.FAILED]:
                self.redis.expire(job_key, self.REPO_JOB_TTL)

            return True
        except Exception as e:
            logger.error(f"Failed to store repo job {job_key}: {e}")
            return False

    def get_repo_job(
        self, repo: str, branch: str, inspection_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve repo job information from Redis.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection

        Returns:
            Job data dict or None if not found
        """
        job_key = self._make_repo_job_key(repo, branch, inspection_type)

        try:
            job_json = self.redis.get(job_key)
            if job_json is None:
                return None

            return self._deserialize_data(job_json)
        except Exception as e:
            logger.error(f"Failed to get repo job {job_key}: {e}")
            return None

    def update_repo_job(
        self,
        repo: str,
        branch: str,
        inspection_type: str,
        status: Optional[RepoJobStatus] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        completed_at: Optional[datetime] = None,
        error: Optional[str] = None,
        result: Optional[Any] = None,
        total_datasets: Optional[int] = None,
        completed_datasets: Optional[int] = None,
        failed_datasets: Optional[int] = None,
    ) -> bool:
        """Update specific fields of an existing repo job."""
        # Get existing job data
        job_data = self.get_repo_job(repo, branch, inspection_type)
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
        if total_datasets is not None:
            job_data["total_datasets"] = total_datasets
        if completed_datasets is not None:
            job_data["completed_datasets"] = completed_datasets
        if failed_datasets is not None:
            job_data["failed_datasets"] = failed_datasets

        # Store updated job
        return self.store_repo_job(
            repo=repo,
            branch=branch,
            inspection_type=inspection_type,
            status=RepoJobStatus(job_data["status"]),
            progress=job_data["progress"],
            message=job_data["message"],
            started_at=job_data.get("started_at"),
            completed_at=job_data.get("completed_at"),
            error=job_data.get("error"),
            result=job_data.get("result"),
            total_datasets=job_data["total_datasets"],
            completed_datasets=job_data["completed_datasets"],
            failed_datasets=job_data["failed_datasets"],
        )

    def add_dataset_to_repo_job(
        self, repo: str, branch: str, inspection_type: str, dataset_path: str
    ) -> bool:
        """
        Add a dataset to the repo job's dataset list.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection
            dataset_path: Path to the dataset

        Returns:
            True if added successfully
        """
        try:
            datasets_key = self._make_datasets_key(repo, branch, inspection_type)
            self.redis.sadd(datasets_key, dataset_path)

            # Initialize dataset job data
            dataset_key = self._make_dataset_key(
                repo, branch, inspection_type, dataset_path
            )
            dataset_data = {
                "dataset_path": dataset_path,
                "inspection_type": inspection_type,
                "status": "idle",
                "progress": 0.0,
                "error": None,
                "has_result": False,
            }
            dataset_json = self._serialize_data(dataset_data)
            self.redis.set(dataset_key, dataset_json)

            return True
        except Exception as e:
            logger.error(f"Failed to add dataset {dataset_path} to repo job: {e}")
            return False

    def update_dataset_progress(
        self,
        repo: str,
        branch: str,
        inspection_type: str,
        dataset_path: str,
        status: str,
        progress: float = 0.0,
        error: Optional[str] = None,
        has_result: bool = False,
    ) -> bool:
        """
        Update progress for a specific dataset job.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection
            dataset_path: Path to the dataset
            status: Current status
            progress: Progress percentage
            error: Error message if failed
            has_result: Whether result is available

        Returns:
            True if updated successfully
        """
        try:
            dataset_key = self._make_dataset_key(
                repo, branch, inspection_type, dataset_path
            )

            dataset_data = {
                "dataset_path": dataset_path,
                "inspection_type": inspection_type,
                "status": status,
                "progress": progress,
                "error": error,
                "has_result": has_result,
            }

            dataset_json = self._serialize_data(dataset_data)
            self.redis.set(dataset_key, dataset_json)

            return True
        except Exception as e:
            logger.error(f"Failed to update dataset progress for {dataset_path}: {e}")
            return False

    def get_dataset_statuses(
        self, repo: str, branch: str, inspection_type: str
    ) -> List[Dict[str, Any]]:
        """
        Get status of all dataset jobs for a repo job.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection

        Returns:
            List of dataset status dicts
        """
        try:
            datasets_key = self._make_datasets_key(repo, branch, inspection_type)
            dataset_paths = self.redis.smembers(datasets_key)

            statuses = []
            for dataset_path in dataset_paths:
                dataset_key = self._make_dataset_key(
                    repo, branch, inspection_type, dataset_path
                )
                dataset_json = self.redis.get(dataset_key)
                if dataset_json:
                    dataset_data = self._deserialize_data(dataset_json)
                    statuses.append(dataset_data)

            return statuses
        except Exception as e:
            logger.error(f"Failed to get dataset statuses: {e}")
            return []

    def delete_repo_job(self, repo: str, branch: str, inspection_type: str) -> bool:
        """
        Delete a repo job and all its dataset jobs from Redis.

        Args:
            repo: Repository name
            branch: Branch name
            inspection_type: Type of inspection

        Returns:
            True if deleted successfully
        """
        try:
            job_key = self._make_repo_job_key(repo, branch, inspection_type)
            datasets_key = self._make_datasets_key(repo, branch, inspection_type)

            # Get all dataset paths
            dataset_paths = self.redis.smembers(datasets_key)

            # Delete all dataset jobs
            for dataset_path in dataset_paths:
                dataset_key = self._make_dataset_key(
                    repo, branch, inspection_type, dataset_path
                )
                self.redis.delete(dataset_key)

            # Delete datasets list
            self.redis.delete(datasets_key)

            # Remove from index
            self.redis.srem(self.REPO_JOB_INDEX_KEY, job_key)

            # Delete job data
            self.redis.delete(job_key)

            # Delete lock if exists
            lock_key = self._make_lock_key(repo, branch, inspection_type)
            self.redis.delete(lock_key)

            return True
        except Exception as e:
            logger.error(f"Failed to delete repo job: {e}")
            return False

    def list_all_repo_jobs(self) -> List[Dict[str, Any]]:
        """
        List all repo jobs from Redis.

        Returns:
            List of all repo job data dicts
        """
        try:
            # Get all job keys from index
            job_keys = self.redis.smembers(self.REPO_JOB_INDEX_KEY)

            jobs = []
            for job_key in job_keys:
                job_json = self.redis.get(job_key)
                if job_json:
                    try:
                        job_data = self._deserialize_data(job_json)
                        jobs.append(job_data)
                    except Exception as e:
                        logger.warning(
                            f"Failed to deserialize repo job {job_key}: {e}, removing from index"
                        )
                        self.redis.srem(self.REPO_JOB_INDEX_KEY, job_key)
                else:
                    # Job expired but still in index, remove it
                    self.redis.srem(self.REPO_JOB_INDEX_KEY, job_key)

            return jobs
        except Exception as e:
            logger.error(f"Failed to list repo jobs: {e}")
            return []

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
