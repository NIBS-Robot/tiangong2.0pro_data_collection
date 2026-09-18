"""Wrapper functions for running inspection computations in separate processes."""

import logging
from typing import Dict, Any, Tuple
import asyncio

logger = logging.getLogger(__name__)


def run_first_frame_variance(
    dataset_path: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Wrapper to run first_frame_variance computation in a separate process.

    Returns:
        Tuple of (result_data, progress_updates)
    """
    # Import here to avoid circular imports and ensure fresh import in process
    from .first_frame_variance import compute_first_frame_variance

    # Track progress updates for reporting
    progress_updates = []

    def update_progress(progress: float, message: str = ""):
        progress_updates.append({"progress": progress, "message": message})

    # Run the async function in a new event loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            compute_first_frame_variance(dataset_path, update_progress)
        )

        # Extract episodes processed for metadata
        episodes_processed = 0
        if "summary" in result:
            episodes_processed = result["summary"].get("total_episodes_requested", 0)

        return result, {
            "episodes_processed": episodes_processed,
            "progress_updates": progress_updates,
        }
    except Exception as e:
        logger.error(f"Error in first_frame_variance: {str(e)}", exc_info=True)
        raise
    finally:
        loop.close()


def run_performance_analysis(
    dataset_path: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Wrapper to run performance_analysis computation in a separate process.

    Returns:
        Tuple of (result_data, progress_updates)
    """
    # Import here to avoid circular imports and ensure fresh import in process
    from .performance_analysis import compute_performance_analysis

    # Track progress updates for reporting
    progress_updates = []

    def update_progress(progress: float, message: str = ""):
        progress_updates.append({"progress": progress, "message": message})

    # Run the async function in a new event loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            compute_performance_analysis(dataset_path, update_progress)
        )

        # Extract episodes processed for metadata
        episodes_processed = result.get("summary", {}).get("total_episodes", 0)

        return result, {
            "episodes_processed": episodes_processed,
            "progress_updates": progress_updates,
        }
    except Exception as e:
        logger.error(f"Error in performance_analysis: {str(e)}", exc_info=True)
        raise
    finally:
        loop.close()


# Registry of inspection handlers that can run in processes
PROCESS_HANDLERS = {
    "first_frame_variance": run_first_frame_variance,
    "performance_analysis": run_performance_analysis,
}


def run_inspection_in_process(
    inspection_type: str, dataset_path: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Main entry point for running inspections in a separate process.

    Args:
        inspection_type: Type of inspection to run
        dataset_path: Path to the dataset

    Returns:
        Tuple of (result_data, metadata)
    """
    handler = PROCESS_HANDLERS.get(inspection_type)

    if not handler:
        raise ValueError(f"Unknown inspection type: {inspection_type}")

    return handler(dataset_path)
