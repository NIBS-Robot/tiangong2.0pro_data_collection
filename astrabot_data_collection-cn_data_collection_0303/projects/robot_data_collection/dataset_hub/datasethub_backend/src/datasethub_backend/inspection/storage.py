"""Storage management for inspection results."""

import json
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timezone
import io

from ..config import get_storage

logger = logging.getLogger(__name__)


class InspectionStorage:
    """Manages storage of inspection results in S3 under _inspect directory."""

    def __init__(self):
        self.storage = get_storage()

    async def save_result(
        self,
        dataset_path: str,
        inspection_type: str,
        result: Dict[str, Any],
        computation_time: float,
    ) -> bool:
        """Save inspection result to S3."""
        try:
            # Create paths under _inspect directory
            inspect_prefix = f"{dataset_path}/_inspect/{inspection_type}"

            # Prepare metadata - extract episodes processed
            episodes_processed = 0
            if "_episodes_processed" in result:
                episodes_processed = result["_episodes_processed"]
            elif "summary" in result:
                episodes_processed = result["summary"].get(
                    "total_episodes_requested", 0
                )
            else:
                episodes_processed = result.get("total_episodes", 0)

            metadata = {
                "computed_at": datetime.now(timezone.utc).isoformat(),
                "computation_time": computation_time,
                "episodes_processed": episodes_processed,
                "dataset_path": dataset_path,
                "inspection_type": inspection_type,
            }

            # Save result.json
            result_path = f"{inspect_prefix}/result.json"
            result_content = json.dumps(result, indent=2)
            result_bytes = io.BytesIO(result_content.encode("utf-8"))
            await self.storage.upload_fileobj(
                result_bytes, result_path, content_type="application/json"
            )

            # Save metadata.json
            metadata_path = f"{inspect_prefix}/metadata.json"
            metadata_content = json.dumps(metadata, indent=2)
            metadata_bytes = io.BytesIO(metadata_content.encode("utf-8"))
            await self.storage.upload_fileobj(
                metadata_bytes, metadata_path, content_type="application/json"
            )

            logger.info(f"Saved inspection result for {dataset_path}:{inspection_type}")
            return True

        except Exception as e:
            logger.error(f"Failed to save inspection result: {str(e)}")
            return False

    async def get_result(
        self, dataset_path: str, inspection_type: str
    ) -> Optional[Dict[str, Any]]:
        """Get cached inspection result from S3."""
        try:
            inspect_prefix = f"{dataset_path}/_inspect/{inspection_type}"

            # Load result
            result_path = f"{inspect_prefix}/result.json"
            if not await self.storage.object_exists(result_path):
                return None

            result_content = await self.storage.read_file_content(result_path)
            result = json.loads(result_content)

            # Load metadata
            metadata_path = f"{inspect_prefix}/metadata.json"
            if await self.storage.object_exists(metadata_path):
                metadata_content = await self.storage.read_file_content(metadata_path)
                metadata = json.loads(metadata_content)
            else:
                # Metadata might not exist for older results - extract from result
                episodes_processed = 0
                if "summary" in result:
                    episodes_processed = result["summary"].get(
                        "total_episodes_requested", 0
                    )
                else:
                    episodes_processed = result.get("total_episodes", 0)

                metadata = {
                    "computed_at": None,
                    "computation_time": None,
                    "episodes_processed": episodes_processed,
                }

            return {"data": result, "metadata": metadata}

        except Exception as e:
            logger.error(f"Failed to get inspection result: {str(e)}")
            return None

    async def delete_result(self, dataset_path: str, inspection_type: str) -> bool:
        """Delete inspection result from S3."""
        try:
            inspect_prefix = f"{dataset_path}/_inspect/{inspection_type}"

            # List all objects with this prefix
            objects = await self.storage.list_objects(inspect_prefix, recursive=True)

            # Delete all objects
            for obj in objects:
                if obj.is_file:
                    await self.storage.delete_object(obj.path)

            logger.info(
                f"Deleted inspection result for {dataset_path}:{inspection_type}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to delete inspection result: {str(e)}")
            return False

    async def check_dataset_modified(
        self, dataset_path: str, inspection_type: str
    ) -> bool:
        """Check if dataset has been modified since last inspection."""
        try:
            # Get inspection metadata
            cached_result = await self.get_result(dataset_path, inspection_type)
            if not cached_result or not cached_result["metadata"].get("computed_at"):
                return True  # No previous inspection

            computed_at = datetime.fromisoformat(
                cached_result["metadata"]["computed_at"]
            )

            # Check dataset modification time
            # Check a few key files for modification
            files_to_check = [
                f"{dataset_path}/meta/info.json",
                f"{dataset_path}/episodes/0/meta.json",
            ]

            for file_path in files_to_check:
                if self.storage.object_exists(file_path):
                    try:
                        metadata = self.storage.get_object_metadata(file_path)
                        last_modified = metadata["modified_at"]
                        # Convert to timezone-naive for comparison
                        if hasattr(last_modified, "replace"):
                            last_modified = last_modified.replace(tzinfo=None)
                        if last_modified > computed_at:
                            return True
                    except Exception:
                        continue

            return False

        except Exception as e:
            logger.error(f"Failed to check dataset modification: {str(e)}")
            return True  # Assume modified on error
