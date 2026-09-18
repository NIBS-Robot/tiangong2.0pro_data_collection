"""Storage management for repo-level inspection results."""

import json
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timezone
import io

from ..config import get_storage

logger = logging.getLogger(__name__)


class RepoInspectionStorage:
    """Manages storage of repo-level inspection results."""

    def __init__(self):
        self.storage = get_storage()

    async def save_repo_result(
        self,
        repo: str,
        branch: str,
        inspection_type: str,
        result: Dict[str, Any],
        computation_time: float,
    ) -> bool:
        """Save repo-level inspection result to storage."""
        try:
            # Create paths under _inspect_repo directory
            inspect_prefix = f"{repo}/{branch}/_inspect_repo/{inspection_type}"

            # Prepare metadata
            metadata = {
                "computed_at": datetime.now(timezone.utc).isoformat(),
                "computation_time": computation_time,
                "repo": repo,
                "branch": branch,
                "inspection_type": inspection_type,
            }

            # For dataset_summary, add dataset counts
            if inspection_type == "dataset_summary" and "datasets" in result:
                metadata["datasets_processed"] = len(result["datasets"])

            # Save result.json
            result_path = f"{inspect_prefix}/result.json"
            result_content = json.dumps(result, indent=2, default=str)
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

            logger.info(
                f"Saved repo inspection result for {repo}/{branch}:{inspection_type}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to save repo inspection result: {str(e)}")
            return False

    async def get_repo_result(
        self, repo: str, branch: str, inspection_type: str
    ) -> Optional[Dict[str, Any]]:
        """Get cached repo-level inspection result from storage."""
        try:
            inspect_prefix = f"{repo}/{branch}/_inspect_repo/{inspection_type}"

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
                # Fallback metadata if not available
                metadata = {
                    "computed_at": None,
                    "computation_time": None,
                    "repo": repo,
                    "branch": branch,
                    "inspection_type": inspection_type,
                }

            return {"data": result, "metadata": metadata}

        except Exception as e:
            logger.error(f"Failed to get repo inspection result: {str(e)}")
            return None

    async def delete_repo_result(
        self, repo: str, branch: str, inspection_type: str
    ) -> bool:
        """Delete repo-level inspection result from storage."""
        try:
            inspect_prefix = f"{repo}/{branch}/_inspect_repo/{inspection_type}"

            # List all objects with this prefix
            objects = await self.storage.list_objects(inspect_prefix, recursive=True)

            # Delete all objects
            for obj in objects:
                if obj.is_file:
                    await self.storage.delete_object(obj.path)

            logger.info(
                f"Deleted repo inspection result for {repo}/{branch}:{inspection_type}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to delete repo inspection result: {str(e)}")
            return False

    async def list_repo_inspections(self, repo: str, branch: str) -> list[str]:
        """List all available repo inspection types for a repo/branch."""
        try:
            inspect_prefix = f"{repo}/{branch}/_inspect_repo"

            # List all inspection type directories
            objects = await self.storage.list_objects(inspect_prefix, recursive=False)

            inspection_types = []
            for obj in objects:
                if not obj.is_file and obj.name != inspect_prefix:
                    # Extract inspection type from directory name
                    inspection_type = obj.name.split("/")[-1]
                    inspection_types.append(inspection_type)

            return inspection_types

        except Exception as e:
            logger.error(f"Failed to list repo inspections: {str(e)}")
            return []
