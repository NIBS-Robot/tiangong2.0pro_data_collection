from fastapi import APIRouter, HTTPException, Query, Request, Response, UploadFile, File
from fastapi.responses import StreamingResponse, RedirectResponse
from pydantic import ValidationError
from pathlib import Path
import json
import mimetypes
import io
import asyncio
from datetime import datetime
import logging
from typing import Dict, Optional, Tuple
import re
from .models import (
    SkillMeta,
    DatasetResponse,
    DatasetInfo,
    EpisodeInfoMeta,
    EpisodeResponse,
    EpisodeInfo,
    InfoMeta,
    UpdateEpisodeRequest,
    UpdateEpisodeResponse,
    DirectoryListingResponse,
    FileObject,
    AllEpisodesResponse,
    BulkUpdateEpisodesRequest,
    BulkUpdateEpisodesResponse,
)
from .config import get_storage, get_lakefs_storage
from .storage import S3StorageException

dataset_router = APIRouter(prefix="/api/v1", tags=["Dataset"])
logger = logging.getLogger(__name__)


@dataset_router.get(
    "/dataset/{path:path}/episodes/{episode_id}", response_model=EpisodeResponse
)
async def get_episode_status(path: str, episode_id: str):
    """
    Get episode status for a specific dataset and episode ID.

    The path parameter captures the full dataset path, and episode_id identifies
    the specific episode within that dataset.

    HACK: must be placed before get_dataset for correct routing.
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")
        dataset: DatasetResponse = await get_dataset(clean_path)
        if not dataset.exists:
            return EpisodeResponse(
                episode_id=episode_id,
                dataset_path=path,
                exists=False,
                error=f"Dataset {clean_path} not found",
            )

        info_meta = dataset.dataset_info.info_meta
        video_path_fmt = info_meta["video_path"]
        parquet_path_fmt = info_meta["data_path"]
        video_keys = [
            key for key, val in info_meta["features"].items() if val["dtype"] == "video"
        ]
        # NOTE: we don't have multiple chunks yet?
        episode_chunk = 0
        parquet_path = parquet_path_fmt.format(
            episode_chunk=episode_chunk, episode_index=int(episode_id)
        )
        video_paths = {
            video_key: video_path_fmt.format(
                episode_chunk=episode_chunk,
                episode_index=int(episode_id),
                video_key=video_key,
            )
            for video_key in video_keys
        }

        # Optimized: read entire episodes file once and index directly
        episodes_meta_content = await storage.read_file_content(
            f"{clean_path}/meta/episodes.jsonl"
        )
        if isinstance(episodes_meta_content, bytes):
            episodes_meta_content = episodes_meta_content.decode("utf-8")

        episode_lines = episodes_meta_content.rstrip("\n").split("\n")
        ep_index = int(episode_id)
        if ep_index < 0 or ep_index >= len(episode_lines):
            raise ValueError(
                f"Episode index {ep_index} out of range (total {len(episode_lines)})"
            )

        episode_meta = json.loads(episode_lines[ep_index])

        return EpisodeResponse(
            episode_id=episode_id,
            dataset_path=path,
            exists=True,
            episode_info=EpisodeInfo(
                meta=episode_meta,
                meta_obj=EpisodeInfoMeta.model_validate(episode_meta),
                videos_path=video_paths,
                parquet_path=parquet_path,
            ),
        )

    except Exception as e:
        return EpisodeResponse(
            episode_id=episode_id,
            dataset_path=path,
            exists=False,
            error=f"Error retrieving episode status: {str(e)}",
        )


@dataset_router.get("/dataset/{path:path}/episodes", response_model=AllEpisodesResponse)
def get_all_episodes(path: str):
    """
    Get all episode metadata for a specific dataset.

    Reads the entire episodes.jsonl file and returns metadata for all episodes.
    The path parameter captures the full dataset path.

    For example: GET /api/v1/dataset/path/to/dataset/episodes
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")

        # First verify the dataset exists
        dataset: DatasetResponse = asyncio.run(get_dataset(clean_path))
        if not dataset.exists:
            return AllEpisodesResponse(
                dataset_path=path,
                total_episodes=0,
                episodes=[],
                error=f"Dataset {clean_path} not found",
            )

        # Read the episodes.jsonl file
        try:
            episodes_content = asyncio.run(
                storage.read_file_content(f"{clean_path}/meta/episodes.jsonl")
            )
            if isinstance(episodes_content, bytes):
                episodes_content = episodes_content.decode("utf-8")

            # Parse each line as a separate JSON object
            episodes = []
            for line in episodes_content.strip().split("\n"):
                if line:  # Skip empty lines
                    episode_meta = json.loads(line)
                    # Validate and add to list
                    try:
                        episode_obj = EpisodeInfoMeta.model_validate(episode_meta)
                        episodes.append(episode_obj)
                    except ValidationError as e:
                        logger.warning(f"Skipping invalid episode metadata: {str(e)}")
                        # Still include the raw data but log the validation error
                        episodes.append(EpisodeInfoMeta.model_validate(episode_meta))

            return AllEpisodesResponse(
                dataset_path=clean_path,
                total_episodes=len(episodes),
                episodes=episodes,
                error=None,
            )

        except S3StorageException as e:
            logger.error(f"Error reading episodes.jsonl for dataset {path}: {str(e)}")
            return AllEpisodesResponse(
                dataset_path=path,
                total_episodes=0,
                episodes=[],
                error=f"Error reading episodes metadata: {str(e)}",
            )

    except Exception as e:
        logger.error(
            f"Unexpected error fetching all episodes for dataset {path}: {str(e)}"
        )
        return AllEpisodesResponse(
            dataset_path=path,
            total_episodes=0,
            episodes=[],
            error=f"Error fetching episodes: {str(e)}",
        )


# Create a lock dictionary for dataset-level locking (async version)
dataset_locks: Dict[str, asyncio.Lock] = {}
lock_manager = asyncio.Lock()


async def get_dataset_lock(dataset_path: str) -> asyncio.Lock:
    """Get or create a lock for a specific dataset"""
    async with lock_manager:
        if dataset_path not in dataset_locks:
            dataset_locks[dataset_path] = asyncio.Lock()
        return dataset_locks[dataset_path]


@dataset_router.put(
    "/dataset/{path:path}/episodes/bulk", response_model=BulkUpdateEpisodesResponse
)
async def bulk_update_episodes(path: str, update_request: BulkUpdateEpisodesRequest):
    """
    Bulk update multiple episode metadata with proper locking.

    Updates the episodes.jsonl file with new metadata, automatically setting
    reviewer and review timestamp fields.
    """
    clean_path = path.strip("/")
    dataset_lock = await get_dataset_lock(clean_path)

    try:
        # Acquire lock for this dataset
        async with dataset_lock:
            storage = get_storage()

            # Read current episodes.jsonl
            episodes_content = await storage.read_file_content(
                f"{clean_path}/meta/episodes.jsonl"
            )
            if isinstance(episodes_content, bytes):
                episodes_content = episodes_content.decode("utf-8")

            # Parse all episodes
            episode_lines = episodes_content.strip().split("\n")
            all_episodes = []
            for line in episode_lines:
                if line:
                    all_episodes.append(json.loads(line))

            # Create a map of episode updates
            updates_map = {ep.episode_index: ep for ep in update_request.episodes}

            # Apply updates and track what was updated
            updated_episodes = []
            current_timestamp = datetime.now().isoformat()

            for i, episode in enumerate(all_episodes):
                episode_index = episode.get("episode_index", i)

                if episode_index in updates_map:
                    # Update the episode with new data
                    updated_data = updates_map[episode_index].model_dump()

                    # Set reviewer and timestamp
                    updated_data["reviewer"] = update_request.reviewer_email
                    updated_data["reviewer_timestamp"] = current_timestamp

                    # Merge with existing data (in case there are fields we don't update)
                    episode.update(updated_data)
                    all_episodes[i] = episode

                    # Track what was updated for response
                    updated_episodes.append(EpisodeInfoMeta.model_validate(episode))

            # Write back to storage
            new_content = "".join(
                f"{json.dumps(ep, ensure_ascii=False)}\n" for ep in all_episodes
            )

            # Upload to S3
            await storage.upload_fileobj(
                io.BytesIO(new_content.encode("utf-8")),
                f"{clean_path}/meta/episodes.jsonl",
            )

            # Commit to LakeFS if configured
            commit_id = None
            if update_request.commit_message:
                try:
                    lakefs = get_lakefs_storage()
                    if lakefs:
                        # Extract repo name from dataset path: repo/rest/of/path
                        repo_name = (
                            clean_path.split("/", 1)[0]
                            if "/" in clean_path
                            else clean_path
                        )
                        # Generate default commit message if not provided
                        commit_msg = update_request.commit_message or (
                            f"Updated {len(updated_episodes)} episode(s) metadata "
                            f"by {update_request.reviewer_email}"
                        )

                        # Commit changes to the specified branch
                        commit_id = lakefs.commit_changes(
                            repo_name=repo_name,
                            branch_name=update_request.branch or "main",
                            message=commit_msg,
                            metadata={
                                "reviewer": update_request.reviewer_email,
                                "updated_episodes": str(len(updated_episodes)),
                                "dataset": clean_path,
                            },
                        )
                        logger.info(f"Committed changes to LakeFS: {commit_id}")
                except Exception as e:
                    logger.warning(f"Failed to commit to LakeFS: {str(e)}")
                    # Don't fail the operation if LakeFS commit fails

            return BulkUpdateEpisodesResponse(
                dataset_path=clean_path,
                updated_count=len(updated_episodes),
                updated_episodes=updated_episodes,
                success=True,
                commit_id=commit_id,
            )

    except Exception as e:
        logger.error(f"Error bulk updating episodes for dataset {path}: {str(e)}")
        return BulkUpdateEpisodesResponse(
            dataset_path=clean_path,
            updated_count=0,
            updated_episodes=[],
            success=False,
            error=f"Error updating episodes: {str(e)}",
        )


@dataset_router.put(
    "/dataset/{path:path}/episodes/{episode_id}", response_model=UpdateEpisodeResponse
)
async def update_episode_metadata(
    path: str, episode_id: str, update_request: UpdateEpisodeRequest
):
    """
    Update episode metadata including status, progress, error messages, and required files.

    The path parameter captures the full dataset path, and episode_id identifies
    the specific episode to update.
    For example: PUT /api/v1/dataset/home/user/datasets/my_data/episodes/episode_001
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")
        episode_id: int = int(episode_id)
        episode_meta_str = await storage.read_file_content(
            f"{clean_path}/meta/episodes.jsonl"
        )
        if isinstance(episode_meta_str, bytes):
            raise ValueError("Episode metadata is not a string")
        episode_meta_list: list[str] = episode_meta_str.split("\n")
        episode_meta = json.loads(episode_meta_list[episode_id])
        # purge all None values
        episode_meta.update(update_request.model_dump(exclude_none=True))
        episode_meta_list[episode_id] = json.dumps(episode_meta)
        episode_meta_str = "\n".join(episode_meta_list)
        # TODO Remove after fully tested
        # await storage.upload_fileobj(io.BytesIO(episode_meta_str.encode("utf-8")), f"{clean_path}/meta/episodes.jsonl")
        return UpdateEpisodeResponse(
            episode_id=str(episode_id),
            dataset_path=path,
            success=True,
        )
    except Exception as e:
        return UpdateEpisodeResponse(
            episode_id=str(episode_id),
            dataset_path=path,
            success=False,
            error=f"Error updating episode metadata: {str(e)}",
        )


@dataset_router.get("/dataset/{path:path}", response_model=DatasetResponse)
async def get_dataset(path: str) -> DatasetResponse:
    """
    Get dataset information for a given path.

    The path parameter captures the full suffix path after 'dataset/'.
    For example: GET /api/v1/dataset/path/to/dataset
    """
    import yaml

    try:
        storage = get_storage()
        clean_path = path.strip("/")

        # Check if this is a dataset path (contains meta/info.json)
        is_dataset = await storage.is_dataset_path(clean_path)

        if not is_dataset:
            return DatasetResponse(
                path=clean_path, exists=False, error=f"Not a dataset: {clean_path}"
            )

        info_key = f"{clean_path}/meta/info.json"
        info_meta = json.loads(await storage.read_file_content(info_key))

        skill_meta: dict[str, SkillMeta] = {}
        skill_meta_files = await storage.list_objects(f"{clean_path}/meta/skills")
        # Load all skill meta files concurrently
        tasks = []
        for skill_meta_file in skill_meta_files:
            if skill_meta_file.is_file:
                key = skill_meta_file.name.rsplit(".", 1)[0]
                tasks.append(
                    (
                        key,
                        asyncio.create_task(
                            storage.read_file_content(skill_meta_file.path)
                        ),
                    )
                )

        for key, task in tasks:
            try:
                content = await task
                if isinstance(content, bytes):
                    content = content.decode("utf-8")
                    skill_meta[key] = SkillMeta.model_validate(yaml.safe_load(content))
            except Exception as e:
                logger.warning(f"Failed loading skill meta {key}: {e}")

        try:
            info_meta_obj = InfoMeta.model_validate(info_meta)
        except ValidationError as e:
            logger.error(f"Error validating info_meta: {str(e)}")
            info_meta_obj = None

        return DatasetResponse(
            path=clean_path,
            exists=True,
            dataset_info=DatasetInfo(
                info_meta=info_meta,
                info_meta_obj=info_meta_obj,
                skill_meta=skill_meta,
            ),
        )

    except S3StorageException as e:
        logger.error(f"S3 storage error accessing dataset {path}: {str(e)}")
        return DatasetResponse(
            path=path, exists=False, error=f"Storage service error: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Unexpected error accessing dataset {path}: {str(e)}")
        return DatasetResponse(
            path=path, exists=False, error=f"Error accessing dataset: {str(e)}"
        )


# Files router for serving file streams
files_router = APIRouter(prefix="/api/v1", tags=["Files"])


def parse_range_header(range_header: str, file_size: int) -> Optional[Tuple[int, int]]:
    """
    Parse Range header and return start and end byte positions.

    Args:
        range_header: Range header value (e.g., "bytes=0-1023")
        file_size: Total size of the file

    Returns:
        Tuple of (start, end) byte positions, or None if invalid
    """
    if not range_header:
        return None

    try:
        # Parse "bytes=start-end" format
        match = re.match(r"bytes=(\d+)-(\d*)", range_header)
        if not match:
            return None

        start = int(match.group(1))
        end_str = match.group(2)

        if end_str:
            end = min(int(end_str), file_size - 1)
        else:
            # If no end specified, use a reasonable chunk size (1MB)
            end = min(start + 1024 * 1024 - 1, file_size - 1)

        if start >= file_size or start > end:
            return None

        return start, end
    except (ValueError, AttributeError):
        return None


@files_router.get("/files/{path:path}/stream")
async def get_file_stream(path: str, request: Request):
    """
    Serve a file stream for the given path from S3 with range request support.

    The path parameter captures the full file path after 'files/'.
    For example: GET /api/v1/files/path/to/file.txt

    Supports HTTP Range requests for video seeking and partial content delivery.
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")

        # Check if the object exists
        if not await storage.object_exists(clean_path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        # Get file metadata for content type, size, filename and etag
        try:
            metadata = await storage.get_object_metadata(clean_path)
            content_type = metadata.get("content_type", "application/octet-stream")
            filename = metadata["name"]
            file_size = metadata["size"]
            etag = metadata.get("etag", "")
        except S3StorageException:
            # Fallback if metadata fails
            content_type, _ = mimetypes.guess_type(path)
            if content_type is None:
                content_type = "application/octet-stream"
            filename = Path(path).name
            file_size = 0  # Will need to handle this case
            etag = ""

        # Check for Range header
        range_header = request.headers.get("range")

        # Parse range request if present
        if range_header and file_size > 0:
            range_spec = parse_range_header(range_header, file_size)

            if range_spec:
                start, end = range_spec
                content_length = end - start + 1

                # Get partial content from S3
                try:
                    # Use boto3's get_object with Range parameter
                    # Determine repo and relative key
                    repo = (
                        clean_path.split("/", 1)[0] if "/" in clean_path else clean_path
                    )
                    rel_key = clean_path.split("/", 1)[1] if "/" in clean_path else ""

                    s3_response = storage.s3_client.get_object(
                        Bucket=repo,
                        Key=rel_key,
                        Range=f"bytes={start}-{end}",
                    )

                    # Create a generator for streaming the partial content
                    def generate_partial_content():
                        body = s3_response["Body"]
                        while True:
                            chunk = body.read(8192)
                            if not chunk:
                                break
                            yield chunk

                    # Create headers for partial content
                    partial_headers = {
                        "Content-Range": f"bytes {start}-{end}/{file_size}",
                        "Accept-Ranges": "bytes",
                        "Content-Length": str(content_length),
                        "Content-Disposition": f"inline; filename={filename}",
                        "Cache-Control": "no-cache, no-store, must-revalidate",  # Disable caching
                        "Pragma": "no-cache",
                        "Expires": "0",
                        "Access-Control-Allow-Origin": "*",  # Allow CORS for video streaming
                        "Access-Control-Expose-Headers": "ETag, Content-Length, Content-Range",  # Expose headers for CORS
                    }

                    # Add ETag if available
                    if etag:
                        partial_headers["ETag"] = etag

                    # Create streaming response for partial content
                    return StreamingResponse(
                        generate_partial_content(),
                        status_code=206,  # Partial Content
                        media_type=content_type,
                        headers=partial_headers,
                    )
                except Exception as e:
                    logger.error(f"Error getting partial content: {str(e)}")
                    # Fall through to full content if partial fails

        # Get the full file stream from S3 (no range request or range parsing failed)
        try:
            file_stream = await storage.get_file_stream(clean_path)

            # Create headers for full content
            headers = {
                "Content-Disposition": f"inline; filename={filename}",
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-cache, no-store, must-revalidate",  # Disable caching
                "Pragma": "no-cache",
                "Expires": "0",
                "Access-Control-Allow-Origin": "*",  # Allow CORS for video streaming
                "Access-Control-Expose-Headers": "ETag, Content-Length, Accept-Ranges",  # Expose headers for CORS
            }

            if file_size > 0:
                headers["Content-Length"] = str(file_size)

            # Add ETag if available
            if etag:
                headers["ETag"] = etag

            # Create a streaming response
            return StreamingResponse(
                file_stream.iter_chunks(chunk_size=8192),
                media_type=content_type,
                headers=headers,
            )

        except S3StorageException as e:
            if "not found" in str(e).lower():
                raise HTTPException(status_code=404, detail=f"File not found: {path}")
            else:
                raise HTTPException(
                    status_code=500, detail=f"Error accessing file: {str(e)}"
                )

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except S3StorageException as e:
        logger.error(f"S3 storage error serving file {path}: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Storage service error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error serving file {path}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error serving file: {str(e)}")


@files_router.head("/files/{path:path}/stream")
async def head_file_stream(
    path: str, branch: str = Query(default="main", description="LakeFS branch")
):
    """
    Return file metadata (size, content-type, checksum) without downloading the file content.
    Used for cache validation via checksums.
    """
    try:
        storage = get_storage()
        lakefs_storage = get_lakefs_storage()
        clean_path = path.strip("/")

        # Check if the object exists
        if not await storage.object_exists(clean_path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        # Get file metadata with LakeFS checksum support
        try:
            metadata = await storage.get_object_metadata(
                clean_path, lakefs_storage, branch
            )
            content_type = metadata.get("content_type", "application/octet-stream")
            file_size = metadata["size"]
            etag = metadata.get("etag", "")
            checksum = metadata.get("checksum", "")
        except S3StorageException:
            # Fallback if metadata fails
            content_type, _ = mimetypes.guess_type(path)
            if content_type is None:
                content_type = "application/octet-stream"
            file_size = 0
            etag = ""
            checksum = ""

        headers = {
            "Content-Type": content_type,
            "Accept-Ranges": "bytes",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": "ETag, Content-Length, Accept-Ranges, X-S3-Checksum",  # Expose headers for CORS
        }

        if file_size > 0:
            headers["Content-Length"] = str(file_size)

        if etag:
            headers["ETag"] = etag

        if checksum:
            headers["X-S3-Checksum"] = checksum

        return Response(headers=headers)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting file metadata for {path}: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error getting file metadata: {str(e)}"
        )


@files_router.get("/files/{path:path}/stream-presigned")
async def get_file_stream_presigned(
    path: str,
    redirect: bool = Query(
        True,
        description="If true, returns 307 redirect. If false, returns URL in JSON response",
    ),
    branch: str = Query(
        "main",
        description="Branch name for LakeFS (default: main)",
    ),
):
    """
    Get a pre-signed URL for direct storage access via LakeFS.
    By default returns a 307 redirect to the pre-signed URL.
    Can optionally return the URL in a JSON response for CORS-sensitive contexts.

    The path parameter captures the full file path after 'files/'.
    Format: repo_name/branch_name/path/to/file.txt
    For example: GET /api/v1/files/cn-dataset/main/data/file.txt/stream-presigned?redirect=false

    Benefits:
    - Reduces backend load by avoiding data proxying
    - Better performance for large files
    - Direct streaming from S3 to client via LakeFS presigned URLs
    - Temporary access with 1-hour expiration

    Args:
        path: Path to the file (format: repo_name/branch_name/path/to/file)
        redirect: If true (default), returns 307 redirect. If false, returns JSON with URL.
        branch: Branch name fallback if not in path (default: "main")

    Returns:
        Either 307 Temporary Redirect or JSON response with pre-signed URL
    """
    try:
        lakefs_storage = get_lakefs_storage()
        if not lakefs_storage:
            raise HTTPException(status_code=500, detail="LakeFS storage not configured")

        clean_path = path.strip("/")

        # Parse path to extract repository, branch, and file path
        # Expected format: repo_name/branch_name/path/to/file
        path_parts = clean_path.split("/", 2)
        if len(path_parts) < 3:
            raise HTTPException(
                status_code=400,
                detail="Invalid path format. Expected: repo_name/branch_name/path/to/file",
            )

        repo_name = path_parts[0]
        branch_from_path = path_parts[1]
        file_path = path_parts[2]

        # Use branch from path, fall back to query parameter if not in path
        effective_branch = branch_from_path if branch_from_path else branch

        # Generate presigned URL using LakeFS API
        try:
            presigned_url = lakefs_storage.get_presigned_url(
                repo_name=repo_name,
                ref=effective_branch,
                path=file_path,
                expiration=3600,
            )

            if redirect:
                # Return a redirect response to the pre-signed URL
                # Using 307 to preserve the original HTTP method
                return RedirectResponse(url=presigned_url, status_code=307)
            else:
                # Return the URL in a JSON response for CORS-sensitive contexts
                return {"url": presigned_url, "expiration": 3600}

        except Exception as e:
            if "not found" in str(e).lower() or "404" in str(e):
                raise HTTPException(status_code=404, detail=f"File not found: {path}")
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Error generating pre-signed URL: {str(e)}",
                )

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"Unexpected error generating pre-signed URL for {path}: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error generating pre-signed URL: {str(e)}"
        )


@files_router.get("/files/{path:path}", response_model=DirectoryListingResponse)
async def list_directory_files(
    path: str,
    recursive: bool = Query(
        False, description="List files recursively in subdirectories"
    ),
):
    """
    List all files and directories in a given directory path from S3.

    The path parameter captures the full directory path after 'files/'.
    For example: GET /api/v1/files/path/to/directory/list
    Optional query parameter 'recursive' to list files in subdirectories.

    Returns a list of file and directory objects with metadata.
    """
    try:
        storage = get_storage()
        lakefs = get_lakefs_storage()
        clean_path = path.strip("/")

        # Root: synthesize repos as directories if path empty
        if clean_path == "":
            repo_objects = []
            if lakefs:
                try:
                    repos = lakefs.list_repositories()
                    now = datetime.now()
                    for r in repos:
                        repo_objects.append(
                            FileObject(
                                name=r["id"],
                                path=r["id"],
                                size=0,
                                created_at=now,
                                modified_at=now,
                                is_file=False,
                                is_directory=True,
                                is_dataset=False,
                            )
                        )
                except Exception as e:
                    logger.error(f"Failed to list repositories: {e}")
                    raise HTTPException(
                        status_code=503, detail="Failed to list repositories"
                    )
            return DirectoryListingResponse(
                path=clean_path,
                recursive=recursive,
                total_objects=len(repo_objects),
                objects=repo_objects,
            )

        # List objects in the directory for a specific repo/path
        objects = await storage.list_objects(clean_path, recursive=recursive)

        return DirectoryListingResponse(
            path=clean_path,
            recursive=recursive,
            total_objects=len(objects),
            objects=objects,
        )

    except S3StorageException as e:
        logger.error(f"S3 storage error listing directory {path}: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Storage service error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error listing directory {path}: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error listing directory: {str(e)}"
        )


@files_router.put("/files/{path:path}/upload")
async def upload_file(
    path: str,
    file: UploadFile = File(...),
    commit_message: Optional[str] = Query(
        None, description="Commit message for LakeFS"
    ),
    branch: str = Query("main", description="Branch name for LakeFS (default: main)"),
):
    """
    Upload a file to storage, overwriting if it exists.

    The path parameter captures the full file path after 'files/'.
    For example: PUT /api/v1/files/repo/branch/path/to/file.parquet/upload

    Args:
        path: Full path including repo/branch/filepath
        file: File to upload
        commit_message: Optional commit message for LakeFS
        branch: Branch name for LakeFS (default: main)

    Returns:
        Success message with file path and optional commit ID
    """
    try:
        storage = get_storage()
        clean_path = path.strip("/")

        # Read file content
        content = await file.read()
        file_obj = io.BytesIO(content)

        # Determine content type
        content_type = file.content_type
        if not content_type:
            content_type, _ = mimetypes.guess_type(file.filename or path)
            if not content_type:
                content_type = "application/octet-stream"

        # Upload to storage
        await storage.upload_fileobj(file_obj, clean_path, content_type=content_type)
        logger.info(f"Uploaded file to: {clean_path} ({len(content)} bytes)")

        # Commit to LakeFS if commit message provided
        commit_id = None
        if commit_message:
            try:
                lakefs = get_lakefs_storage()
                if lakefs:
                    # Extract repo name from path: repo/branch/rest/of/path
                    path_parts = clean_path.split("/", 2)
                    if len(path_parts) >= 2:
                        repo_name = path_parts[0]
                        branch_name = path_parts[1] if len(path_parts) > 1 else branch

                        # Commit changes
                        commit_id = lakefs.commit_changes(
                            repo_name=repo_name,
                            branch_name=branch_name,
                            message=commit_message,
                            metadata={
                                "file_path": clean_path,
                                "file_size": str(len(content)),
                                "operation": "file_upload",
                            },
                        )
                        logger.info(f"Committed file upload to LakeFS: {commit_id}")
            except Exception as e:
                logger.warning(f"Failed to commit to LakeFS: {str(e)}")
                # Don't fail the operation if LakeFS commit fails

        return {
            "success": True,
            "path": clean_path,
            "size": len(content),
            "content_type": content_type,
            "commit_id": commit_id,
            "message": f"Successfully uploaded file to {clean_path}",
        }

    except S3StorageException as e:
        logger.error(f"S3 storage error uploading file to {path}: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Storage service error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error uploading file to {path}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error uploading file: {str(e)}")


@files_router.post("/files/{path:path}/edit-parquet")
async def edit_parquet_file(
    path: str,
    sql_statements: list[str],
    commit_message: Optional[str] = Query(
        None, description="Commit message for LakeFS"
    ),
    branch: str = Query("main", description="Branch name for LakeFS (default: main)"),
):
    """
    Apply SQL edits to a parquet file on the server side.

    This endpoint:
    1. Downloads the parquet file from storage
    2. Applies SQL statements using DuckDB (with disk-based temp storage)
    3. Uploads the modified parquet file back to storage
    4. Optionally commits changes to LakeFS

    Args:
        path: Full path including repo/branch/filepath
        sql_statements: List of SQL statements to execute (UPDATE, DELETE, etc.)
        commit_message: Optional commit message for LakeFS
        branch: Branch name for LakeFS (default: main)

    Returns:
        Success message with file path, size, and optional commit ID
    """
    import duckdb
    import tempfile

    try:
        storage = get_storage()
        clean_path = path.strip("/")

        logger.info(f"Starting server-side parquet edit for: {clean_path}")
        logger.info(f"SQL statements to apply: {len(sql_statements)}")

        # Check if file exists
        if not await storage.object_exists(clean_path):
            raise HTTPException(status_code=404, detail=f"File not found: {path}")

        # Download the parquet file to a temporary location
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as temp_input:
            temp_input_path = temp_input.name
            logger.info(f"Downloading parquet to temp file: {temp_input_path}")

            # Stream file from storage
            file_stream = await storage.get_file_stream(clean_path)
            async for chunk in file_stream.iter_chunks(chunk_size=8192):
                temp_input.write(chunk)

        # Create a temporary file for the output
        temp_output = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False)
        temp_output_path = temp_output.name
        temp_output.close()

        try:
            # Create a DuckDB connection with disk-based temp directory
            # This allows handling files larger than RAM
            con = duckdb.connect()

            # Configure DuckDB for large files
            con.execute("SET temp_directory='/tmp'")
            con.execute("SET memory_limit='2GB'")
            con.execute("SET threads=4")

            logger.info("Loading parquet into DuckDB temp table")
            # Load the parquet file into a temp table
            con.execute(f"""
                CREATE TEMP TABLE temp_modified AS
                SELECT * FROM read_parquet('{temp_input_path}')
            """)

            # Execute all SQL statements
            for idx, sql in enumerate(sql_statements):
                logger.info(f"Executing SQL statement {idx + 1}/{len(sql_statements)}")
                # Replace table references
                modified_sql = sql.replace("FROM dataset", "FROM temp_modified")
                modified_sql = modified_sql.replace(
                    "UPDATE dataset", "UPDATE temp_modified"
                )
                modified_sql = modified_sql.replace(
                    "DELETE FROM dataset", "DELETE FROM temp_modified"
                )

                logger.debug(f"SQL: {modified_sql}")
                con.execute(modified_sql)

            logger.info(f"Exporting modified data to: {temp_output_path}")
            # Export the modified table to parquet
            con.execute(f"""
                COPY temp_modified TO '{temp_output_path}' (FORMAT PARQUET)
            """)

            # Close the connection
            con.close()

            # Read the modified parquet file
            with open(temp_output_path, "rb") as f:
                modified_content = f.read()

            logger.info(f"Modified parquet size: {len(modified_content)} bytes")

            # Upload the modified file back to storage
            file_obj = io.BytesIO(modified_content)
            await storage.upload_fileobj(
                file_obj, clean_path, content_type="application/octet-stream"
            )

            logger.info(f"Uploaded modified parquet to: {clean_path}")

            # Commit to LakeFS if commit message provided
            commit_id = None
            if commit_message:
                try:
                    lakefs = get_lakefs_storage()
                    if lakefs:
                        # Extract repo name from path: repo/branch/rest/of/path
                        path_parts = clean_path.split("/", 2)
                        if len(path_parts) >= 2:
                            repo_name = path_parts[0]
                            branch_name = (
                                path_parts[1] if len(path_parts) > 1 else branch
                            )

                            # Commit changes
                            commit_id = lakefs.commit_changes(
                                repo_name=repo_name,
                                branch_name=branch_name,
                                message=commit_message,
                                metadata={
                                    "file_path": clean_path,
                                    "file_size": str(len(modified_content)),
                                    "operation": "parquet_edit",
                                    "sql_statements_count": str(len(sql_statements)),
                                },
                            )
                            logger.info(
                                f"Committed parquet edit to LakeFS: {commit_id}"
                            )
                except Exception as e:
                    logger.warning(f"Failed to commit to LakeFS: {str(e)}")
                    # Don't fail the operation if LakeFS commit fails

            return {
                "success": True,
                "path": clean_path,
                "size": len(modified_content),
                "commit_id": commit_id,
                "message": f"Successfully applied {len(sql_statements)} SQL statement(s) to {clean_path}",
            }

        finally:
            # Clean up temporary files
            import os

            try:
                os.unlink(temp_input_path)
                logger.debug(f"Cleaned up temp input: {temp_input_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp input file: {e}")

            try:
                os.unlink(temp_output_path)
                logger.debug(f"Cleaned up temp output: {temp_output_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp output file: {e}")

    except HTTPException:
        raise
    except S3StorageException as e:
        logger.error(f"S3 storage error editing parquet {path}: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Storage service error: {str(e)}")
    except Exception as e:
        logger.error(
            f"Unexpected error editing parquet {path}: {str(e)}", exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=f"Error editing parquet file: {str(e)}"
        )
