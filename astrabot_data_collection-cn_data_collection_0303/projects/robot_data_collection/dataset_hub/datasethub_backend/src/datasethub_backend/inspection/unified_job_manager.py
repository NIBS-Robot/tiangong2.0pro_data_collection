"""Unified job manager for all inspection types."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Optional, Callable, List
from datetime import datetime, timezone
import threading
import logging
import multiprocessing

from .unified_job_store import UnifiedJobStore, JobStatus
from .unified_job_info import UnifiedJobInfo

logger = logging.getLogger(__name__)


class UnifiedJobManager:
    """
    Single manager for all job types (dataset inspections and repo-level aggregations).

    All jobs are treated uniformly as independent tasks with unique keys.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True

        # Initialize Redis job store
        from ..config import get_redis_client

        redis_client = get_redis_client()
        self._job_store = UnifiedJobStore(redis_client)

        # Handler registry: maps job type to execution function
        # For dataset inspections: async function that runs in process pool
        # For repo inspections: async orchestrator function
        self._handlers: Dict[str, Callable] = {}

        # Create process pool for compute-heavy tasks (dataset inspections)
        self._process_pool = ProcessPoolExecutor(
            max_workers=min(2, multiprocessing.cpu_count() - 1)
        )

        logger.info("UnifiedJobManager initialized with Redis backend")

    def register_handler(self, job_type: str, handler: Callable):
        """
        Register a handler for a specific job type.

        Args:
            job_type: Type identifier (e.g., "dataset:first_frame_variance", "repo:dataset_summary")
            handler: Async function that executes the job
        """
        self._handlers[job_type] = handler
        logger.info(f"Registered handler for job type: {job_type}")

    def make_job_key(self, *parts: str) -> str:
        """
        Create a job key from parts.

        Examples:
            make_job_key("dataset", dataset_path, inspection_type)
            make_job_key("repo", repo, branch, inspection_type)

        Args:
            *parts: Key components

        Returns:
            Colon-separated job key
        """
        return ":".join(str(part) for part in parts)

    def get_job_info(self, job_key: str) -> Optional[UnifiedJobInfo]:
        """
        Get information about a job from Redis.

        Args:
            job_key: Unique job identifier

        Returns:
            UnifiedJobInfo or None if not found
        """
        job_data = self._job_store.get_job(job_key)
        if job_data is None:
            return None

        return UnifiedJobInfo.from_redis_data(job_data, self._job_store)

    def start_job(
        self, job_key: str, job_type: str, force: bool = False, **handler_kwargs
    ) -> dict:
        """
        Start or get status of a job using Redis distributed locking.

        This method supports concurrent calls from multiple backend instances.

        Args:
            job_key: Unique job identifier
            job_type: Type of job (must be registered)
            force: Force restart even if job exists
            **handler_kwargs: Additional arguments passed to the handler

        Returns:
            Dict with status information
        """
        # Validate job type
        if job_type not in self._handlers:
            return {
                "status": "error",
                "message": f"Unknown job type: {job_type}. Available types: {list(self._handlers.keys())}",
            }

        # Check if job exists and is running (without lock first for performance)
        existing_job = self.get_job_info(job_key)

        if existing_job and not force:
            if existing_job.status == JobStatus.RUNNING:
                return {
                    "status": "already_running",
                    "progress": existing_job.progress,
                    "message": existing_job.message,
                    "started_at": existing_job.started_at.isoformat()
                    if existing_job.started_at
                    else None,
                }

            if existing_job.status == JobStatus.COMPLETED:
                return {
                    "status": "cached",
                    "completed_at": existing_job.completed_at.isoformat()
                    if existing_job.completed_at
                    else None,
                    "result_available": True,
                }

        # Try to acquire distributed lock (5 minute TTL)
        lock_acquired = self._job_store.acquire_lock(job_key)

        if not lock_acquired and not force:
            # Another instance is currently creating this job
            return {
                "status": "already_running",
                "progress": 0,
                "message": "Job is being started by another instance",
            }

        try:
            # Double-check after acquiring lock (in case another instance created it)
            existing_job = self.get_job_info(job_key)
            if existing_job and not force:
                if existing_job.status == JobStatus.RUNNING:
                    return {
                        "status": "already_running",
                        "progress": existing_job.progress,
                        "message": existing_job.message,
                        "started_at": existing_job.started_at.isoformat()
                        if existing_job.started_at
                        else None,
                    }

            # Create new job in Redis
            started_at = datetime.now(timezone.utc)
            self._job_store.store_job(
                job_key=job_key,
                status=JobStatus.RUNNING,
                progress=0.0,
                message="Starting job...",
                started_at=started_at,
                metadata={"job_type": job_type},
            )

            # Create UnifiedJobInfo object for local processing
            job = UnifiedJobInfo(job_key, self._job_store)
            job.status = JobStatus.RUNNING
            job.started_at = started_at
            job.message = "Starting job..."
            job.metadata = {"job_type": job_type}

            # Start background task
            asyncio.create_task(self._run_job(job, job_type, handler_kwargs))

            return {
                "status": "started",
                "progress": 0,
                "message": "Job started",
                "started_at": job.started_at.isoformat(),
            }

        finally:
            # Release lock after job is created
            self._job_store.release_lock(job_key)

    async def _run_job(self, job: UnifiedJobInfo, job_type: str, handler_kwargs: dict):
        """
        Run job in background using the registered handler.

        All progress updates are stored in Redis so they're visible
        across all backend instances.

        Args:
            job: UnifiedJobInfo instance
            job_type: Type of job
            handler_kwargs: Additional arguments for the handler
        """
        try:
            # Get the handler
            handler = self._handlers[job_type]

            # Update status in Redis
            job.update_status(progress=5, message="Executing job...")

            # Execute the handler
            # Handler is responsible for updating job progress
            await handler(job, **handler_kwargs)

            # If handler didn't mark as completed/failed, mark as completed
            if job.status == JobStatus.RUNNING:
                job.mark_completed()

            logger.info(f"Job completed: {job.job_key} in {job.elapsed_seconds:.2f}s")

        except Exception as e:
            logger.error(f"Job failed: {job.job_key}: {str(e)}", exc_info=True)
            job.mark_failed(str(e))

    def get_all_jobs(self) -> Dict[str, UnifiedJobInfo]:
        """
        Get all jobs from Redis.

        Returns jobs from all backend instances, not just the current one.

        Returns:
            Dict mapping job_key to UnifiedJobInfo
        """
        all_jobs_data = self._job_store.list_all_jobs()

        jobs_dict = {}
        for job_data in all_jobs_data:
            job = UnifiedJobInfo.from_redis_data(job_data, self._job_store)
            jobs_dict[job.job_key] = job

        return jobs_dict

    def get_jobs_by_prefix(self, prefix: str) -> List[UnifiedJobInfo]:
        """
        Get all jobs matching a key prefix.

        Examples:
            get_jobs_by_prefix("dataset:my-dataset") - all inspections for a dataset
            get_jobs_by_prefix("repo:my-repo") - all repo-level jobs for a repo

        Args:
            prefix: Job key prefix to match

        Returns:
            List of matching UnifiedJobInfo objects
        """
        all_jobs = self.get_all_jobs()
        return [job for key, job in all_jobs.items() if key.startswith(prefix)]

    def delete_job(self, job_key: str) -> bool:
        """
        Delete a job from Redis.

        Args:
            job_key: Unique job identifier

        Returns:
            True if deleted successfully
        """
        return self._job_store.delete_job(job_key)

    def get_process_pool(self) -> ProcessPoolExecutor:
        """
        Get the process pool for compute-heavy tasks.

        This is used by dataset inspection handlers that need to run
        computation in separate processes.

        Returns:
            ProcessPoolExecutor instance
        """
        return self._process_pool

    def shutdown(self):
        """Shutdown the process pool gracefully to avoid semaphore leaks."""
        if hasattr(self, "_process_pool") and self._process_pool is not None:
            try:
                logger.info("Shutting down UnifiedJobManager process pool...")
                self._process_pool.shutdown(wait=True, cancel_futures=True)
                logger.info("UnifiedJobManager process pool shutdown complete")
            except Exception as e:
                logger.error(f"Error during UnifiedJobManager shutdown: {e}")
            finally:
                self._process_pool = None

    def __del__(self):
        """Destructor to ensure cleanup even if shutdown() is not called."""
        try:
            self.shutdown()
        except Exception:
            pass  # Ignore errors during cleanup


# Global instance
unified_job_manager = UnifiedJobManager()
