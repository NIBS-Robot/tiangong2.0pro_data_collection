"""Handlers for unified job manager - adapters for dataset inspections."""

import asyncio
import logging

from .unified_job_info import UnifiedJobInfo
from .unified_job_manager import unified_job_manager

logger = logging.getLogger(__name__)


async def dataset_inspection_handler(
    job: UnifiedJobInfo, dataset_path: str, inspection_type: str
):
    """
    Handler for dataset-level inspections that run in process pool.

    This is an adapter that runs the old-style inspection handlers
    in the process pool and updates the unified job.

    Args:
        job: UnifiedJobInfo instance
        dataset_path: Path to the dataset
        inspection_type: Type of inspection to run
    """
    from .compute_wrapper import run_inspection_in_process

    try:
        # Update status
        job.update_status(
            progress=10, message="Starting computation in separate process..."
        )

        # Get process pool from unified manager
        process_pool = unified_job_manager.get_process_pool()

        # Run in process pool
        future = process_pool.submit(
            run_inspection_in_process, inspection_type, dataset_path
        )

        # Poll the future periodically without blocking
        while not future.done():
            await asyncio.sleep(0.5)  # Check every 500ms

        # Get result from process
        result, metadata = future.result(timeout=300)  # 5 minute timeout

        # Store metadata for correct episodes_processed reporting
        if metadata and "episodes_processed" in metadata:
            job.update_metadata(episodes_processed=metadata["episodes_processed"])
            if result is None:
                result = {}
            result["_episodes_processed"] = metadata["episodes_processed"]

        # Mark as completed with result
        job.mark_completed(result=result)

        logger.info(
            f"Dataset inspection completed for {dataset_path}:{inspection_type} in {job.elapsed_seconds:.2f}s"
        )

    except Exception as e:
        logger.error(
            f"Dataset inspection failed for {dataset_path}:{inspection_type}: {str(e)}",
            exc_info=True,
        )
        job.mark_failed(str(e))
        raise


def register_dataset_inspection(inspection_type: str):
    """
    Register a dataset inspection type with the unified job manager.

    Args:
        inspection_type: Type of inspection (e.g., "first_frame_variance")
    """
    job_type = f"dataset:{inspection_type}"

    async def handler(job: UnifiedJobInfo, dataset_path: str):
        await dataset_inspection_handler(job, dataset_path, inspection_type)

    unified_job_manager.register_handler(job_type, handler)
    logger.info(f"Registered dataset inspection: {inspection_type}")
