from pathlib import Path
from typing import List, Dict, Any, Union, BinaryIO, Optional
from datetime import datetime
import aioboto3
from botocore.exceptions import ClientError, NoCredentialsError
from loguru import logger
from .models import FileObject


class S3StorageException(Exception):
    """Custom exception for S3 storage operations"""

    pass


class AsyncStreamingBody:
    """
    Wrapper for async streaming body that provides iter_chunks method.

    Manages the lifecycle of the aioboto3 client context to prevent connection leaks.
    """

    def __init__(self, body, client_ctx=None):
        self._body = body
        self._client_ctx = client_ctx  # Keep reference to context manager
        self._closed = False

    async def read(self, amt=None):
        """Read from the async streaming body"""
        if self._closed:
            raise S3StorageException("Stream already closed")
        return await self._body.read(amt)

    async def readline(self):
        """Read a line from the async streaming body"""
        if self._closed:
            raise S3StorageException("Stream already closed")

        # Read byte by byte until we hit a newline
        line = b""
        while True:
            byte = await self._body.read(1)
            if not byte:
                break
            line += byte
            if byte == b"\n":
                break
        return line.decode("utf-8") if line else ""

    async def iter_chunks(self, chunk_size=8192):
        """Iterate over chunks of the streaming body"""
        if self._closed:
            raise S3StorageException("Stream already closed")

        try:
            while True:
                chunk = await self._body.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            await self.close()

    async def close(self):
        """Close the stream and associated client context"""
        if not self._closed:
            self._closed = True
            if self._client_ctx:
                await self._client_ctx.__aexit__(None, None, None)

    async def __aenter__(self):
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()


class S3Storage:
    """
    S3-based storage implementation for dataset and file operations using async operations.

    This class provides an interface for interacting with S3 that mirrors
    local filesystem operations, making it easy to migrate from local storage.
    All operations are async for better performance under load.
    """

    def __init__(
        self,
        bucket_name: str,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ):
        """
        Initialize S3 storage client.

        Args:
            bucket_name: S3 bucket name
            access_key: AWS access key ID (optional if using IAM roles/env vars)
            secret_key: AWS secret access key (optional if using IAM roles/env vars)
            endpoint_url: Custom S3 endpoint for S3-compatible services
            Note: All keys are repo-scoped. No path prefix is used.
        """
        self.bucket_name = bucket_name
        self.access_key = access_key
        self.secret_key = secret_key
        self.endpoint_url = endpoint_url

        # Create session for async operations
        session_config = {}
        if access_key and secret_key:
            session_config.update(
                {
                    "aws_access_key_id": access_key,
                    "aws_secret_access_key": secret_key,
                }
            )

        self.session = aioboto3.Session(**session_config)

        # Configure client with connection pooling
        from botocore.config import Config

        boto_config = Config(
            max_pool_connections=50,  # Increase from default 10
            retries={"max_attempts": 3, "mode": "adaptive"},
            connect_timeout=5,
            read_timeout=60,
        )

        self.client_config = {"config": boto_config}
        if endpoint_url:
            self.client_config["endpoint_url"] = endpoint_url

        # Keep a sync boto3 client for non-async operations (like presigned URLs)
        import boto3

        try:
            sync_config = {"config": boto_config}
            if endpoint_url:
                sync_config["endpoint_url"] = endpoint_url
            self.s3_client = boto3.client("s3", **session_config, **sync_config)
        except NoCredentialsError:
            raise S3StorageException(
                "AWS credentials not found. Please configure credentials."
            )
        except Exception as e:
            raise S3StorageException(f"Failed to initialize S3 client: {str(e)}")

    async def close(self):
        """Close all clients and cleanup connections."""
        try:
            # Close sync boto3 client
            if hasattr(self, "s3_client"):
                if hasattr(self.s3_client, "_endpoint"):
                    http_session = self.s3_client._endpoint.http_session
                    if http_session:
                        http_session.close()

            # Close aioboto3 session's underlying connector
            # This is needed to prevent semaphore leaks
            if hasattr(self, "session"):
                # Create a temporary client just to access the session's resources
                try:
                    client_ctx = self.session.client("s3", **self.client_config)
                    async with client_ctx as client:
                        # Access the underlying aiohttp session
                        if hasattr(client, "_client") and hasattr(
                            client._client, "_endpoint"
                        ):
                            endpoint = client._client._endpoint
                            if hasattr(endpoint, "_aio_session"):
                                await endpoint._aio_session.close()
                except Exception:
                    pass

            logger.debug("Closed S3 storage connections")
        except Exception as e:
            logger.warning(f"Error closing S3 storage: {e}")

    def __del__(self):
        """Cleanup when object is garbage collected."""
        # Can't call async close() in __del__, but sync client cleanup is handled
        try:
            if hasattr(self, "s3_client"):
                if hasattr(self.s3_client, "_endpoint"):
                    http_session = self.s3_client._endpoint.http_session
                    if http_session:
                        http_session.close()
        except Exception:
            pass

    async def _get_client(self):
        """Get an async S3 client context manager"""
        return self.session.client("s3", **self.client_config)

    async def _verify_bucket_access(self, bucket: Optional[str] = None):
        """Verify that a bucket exists and is accessible"""
        try:
            async with await self._get_client() as client:
                await client.head_bucket(Bucket=bucket or self.bucket_name)
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "404":
                raise S3StorageException(
                    f"Bucket '{bucket or self.bucket_name}' not found"
                )
            elif error_code == "403":
                raise S3StorageException(
                    f"Access denied to bucket '{bucket or self.bucket_name}'"
                )
            else:
                raise S3StorageException(f"Error accessing bucket: {str(e)}")

    def _get_s3_key(self, path: Union[str, Path]) -> str:
        """Convert a logical path to an S3 key (identity with repo-scoped paths)."""
        path_str = str(path).strip("/")
        return path_str

    def _parse_s3_key(self, key: str) -> str:
        """Return logical path from S3 key (identity)."""
        return key

    def _split_repo_path(self, path: Union[str, Path]) -> tuple[str, str]:
        """Split a logical path into (repo, relative_path)."""
        p = str(path).strip("/")
        if not p:
            return "", ""
        if "/" in p:
            repo, rel = p.split("/", 1)
        else:
            repo, rel = p, ""
        return repo, rel

    async def object_exists(self, path: Union[str, Path]) -> bool:
        """Check if an object exists in S3"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                return False
            key = rel
            async with await self._get_client() as client:
                await client.head_object(Bucket=repo, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise S3StorageException(f"Error checking object existence: {str(e)}")

    async def is_dataset_path(self, path: Union[str, Path]) -> bool:
        """
        Check if a path is a valid dataset path in S3.

        A valid dataset path contains a meta/info.json file.
        """
        try:
            info_key = f"{str(path).strip('/')}/meta/info.json"
            return await self.object_exists(info_key)
        except Exception as e:
            logger.error(f"Error checking dataset path {path}: {str(e)}")
            return False

    async def list_datasets(self, path: Union[str, Path] = "") -> list[str]:
        """
        Find and list all datasets under a given S3 path.

        Returns a list of dataset paths (without the S3 prefix).

        Warning: this method is slow and should not be used in production.
        """

        async def _list_datasets_under_prefix(prefix: str, bucket: str) -> list[str]:
            datasets = []
            async with await self._get_client() as client:
                paginator = client.get_paginator("list_objects_v2")
                async for page in paginator.paginate(
                    Bucket=bucket, Prefix=prefix, Delimiter="/"
                ):
                    if not page.get("CommonPrefixes"):
                        continue
                    for obj in page["CommonPrefixes"]:
                        full_path = f"{bucket}/{obj['Prefix'].rstrip('/')}"
                        if await self.is_dataset_path(full_path):
                            logger.debug(f"Found dataset: {full_path}")
                            datasets.append(full_path)
                        else:
                            # Recursively search subdirectories
                            datasets.extend(
                                await _list_datasets_under_prefix(obj["Prefix"], bucket)
                            )
            return datasets

        # Parse the path to get repo and branch
        path_str = str(path).strip("/")
        if not path_str:
            # If no path provided, use default
            return await _list_datasets_under_prefix("datasets", self.bucket_name)

        # Split repo/branch path
        parts = path_str.split("/", 1)
        if len(parts) >= 1:
            repo = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""

            # Use the repo as bucket and search from the branch prefix
            return await _list_datasets_under_prefix(prefix, repo)

        return []

    async def get_object_metadata(
        self, path: Union[str, Path], lakefs_storage=None, branch: str = "main"
    ) -> Dict[str, Any]:
        """Get metadata for an S3 object"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            async with await self._get_client() as client:
                response = await client.head_object(Bucket=repo, Key=key)

            # Try to get checksum from LakeFS or S3
            checksum = None
            try:
                checksum = await self.get_object_checksum(path, lakefs_storage, branch)
            except Exception as e:
                logger.debug(f"Could not get checksum for {path}: {e}")

            metadata = {
                "name": Path(path).name,
                "path": str(path),
                "size": response["ContentLength"],
                "created_at": response.get("LastModified", datetime.now()),
                "modified_at": response.get("LastModified", datetime.now()),
                "content_type": response.get("ContentType", "application/octet-stream"),
                "etag": response.get("ETag", "").strip('"'),
            }

            if checksum:
                metadata["checksum"] = checksum

            return metadata
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                raise S3StorageException(f"Object not found: {path}")
            raise S3StorageException(f"Error getting object metadata: {str(e)}")

    async def get_object_checksum(
        self, path: Union[str, Path], lakefs_storage=None, branch: str = "main"
    ) -> Optional[str]:
        """
        Get object checksum from LakeFS (preferred) or S3.
        Returns checksum in format 'MD5:abc123...' or 'SHA256:abc123...'
        Returns None if checksum is not available.

        Args:
            path: Object path in format "repo/branch/path/to/file"
            lakefs_storage: Optional LakeFSStorage instance
            branch: LakeFS branch name (default: main, ignored if path contains branch)
        """
        try:
            # Parse path: repo/branch/path/to/file
            path_str = str(path)
            parts = path_str.split("/", 2)

            if len(parts) < 3:
                raise S3StorageException(f"Invalid path format: {path}")

            repo = parts[0]
            lakefs_branch = parts[1]  # Second part is the branch
            object_path = parts[2]  # Everything after repo/branch

            # Try LakeFS first if available
            if lakefs_storage:
                try:
                    logger.debug(
                        f"Getting checksum from LakeFS for repo={repo}, branch={lakefs_branch}, path={object_path}"
                    )
                    stats = lakefs_storage.get_object_stat(
                        repo, lakefs_branch, object_path
                    )
                    if stats and stats.get("checksum"):
                        checksum = stats["checksum"]
                        logger.info(
                            f"Found LakeFS checksum for {path}: {checksum[:16]}..."
                        )
                        # LakeFS returns MD5 checksums in the format 'abc123...'
                        # Prefix with MD5: for consistency
                        return f"MD5:{checksum}"
                except Exception as e:
                    logger.warning(f"LakeFS checksum retrieval failed for {path}: {e}")
                    # Fall through to S3 method

            # Fallback to S3 GetObjectAttributes
            # For S3, bucket is the repo and key is branch/object_path
            s3_bucket = repo
            s3_key = f"{lakefs_branch}/{object_path}"

            # Use a client with no retries for checksum - fail fast on errors
            from botocore.config import Config

            no_retry_config = Config(
                max_pool_connections=50,
                retries={"max_attempts": 1, "mode": "standard"},  # No retries
                connect_timeout=5,
                read_timeout=10,  # Shorter timeout for checksum operations
            )
            client_config_no_retry = {
                **self.client_config,
                "config": no_retry_config,
            }

            async with self.session.client("s3", **client_config_no_retry) as client:
                # Request checksum information
                response = await client.get_object_attributes(
                    Bucket=s3_bucket, Key=s3_key, ObjectAttributes=["Checksum"]
                )

                logger.debug(f"GetObjectAttributes response for {path}: {response}")

                # Check for various checksum algorithms in order of preference
                checksum_info = response.get("Checksum", {})

                logger.debug(f"Checksum info for {path}: {checksum_info}")

                if "ChecksumSHA256" in checksum_info:
                    logger.info(f"Found SHA256 checksum for {path}")
                    return f"SHA256:{checksum_info['ChecksumSHA256']}"
                elif "ChecksumSHA1" in checksum_info:
                    logger.info(f"Found SHA1 checksum for {path}")
                    return f"SHA1:{checksum_info['ChecksumSHA1']}"
                elif "ChecksumCRC32C" in checksum_info:
                    logger.info(f"Found CRC32C checksum for {path}")
                    return f"CRC32C:{checksum_info['ChecksumCRC32C']}"
                elif "ChecksumCRC32" in checksum_info:
                    logger.info(f"Found CRC32 checksum for {path}")
                    return f"CRC32:{checksum_info['ChecksumCRC32']}"

                logger.warning(f"No S3 checksum available for {path}")
                return None

        except ClientError as e:
            # GetObjectAttributes might not be supported or object might not have checksums
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            logger.warning(
                f"Could not get checksum for {path}: {error_code} - {str(e)}"
            )
            return None
        except Exception as e:
            logger.warning(
                f"Error getting checksum for {path}: {type(e).__name__} - {str(e)}"
            )
            return None

    async def list_objects(
        self, path: Union[str, Path] = "", recursive: bool = False
    ) -> List[FileObject]:
        """
        List objects in S3 under a given path prefix.

        Args:
            path: The path prefix to search under
            recursive: If True, list all objects recursively; if False, only direct children

        Returns:
            List of object metadata dictionaries
        """
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                # Listing root without repo is not supported via S3 (handled at router with LakeFS)
                return []
            prefix = rel.strip("/") if path else ""
            if prefix and not prefix.endswith("/"):
                prefix += "/"

            objects = []
            delimiter = None if recursive else "/"

            async with await self._get_client() as client:
                paginator = client.get_paginator("list_objects_v2")
                async for page in paginator.paginate(
                    Bucket=repo, Prefix=prefix, Delimiter=delimiter
                ):
                    # Add files
                    if "Contents" in page:
                        for obj in page["Contents"]:
                            # Skip the prefix itself if it appears as an object
                            if obj["Key"] == prefix.rstrip("/"):
                                continue

                            logical_path = self._parse_s3_key(
                                f"{repo}/" + obj["Key"]
                            )  # include repo in returned path
                            objects.append(
                                FileObject(
                                    name=Path(logical_path).name,
                                    path=logical_path,
                                    size=obj["Size"],
                                    created_at=obj["LastModified"],
                                    modified_at=obj["LastModified"],
                                    is_file=True,
                                    is_directory=False,
                                )
                            )

                    # Add directories (common prefixes)
                    if "CommonPrefixes" in page:
                        # Batch check for datasets to avoid creating many connections
                        dir_paths = []
                        for prefix_info in page["CommonPrefixes"]:
                            dir_key = prefix_info["Prefix"].rstrip("/")
                            logical_path = self._parse_s3_key(f"{repo}/" + dir_key)
                            dir_paths.append(logical_path)

                        # Check which directories are datasets (reuse same client)
                        for logical_path in dir_paths:
                            # Check if meta/info.json exists using the same client
                            info_key = (
                                f"{logical_path.strip('/')}/meta/info.json".split(
                                    "/", 1
                                )[1]
                            )
                            is_dataset = False
                            try:
                                await client.head_object(Bucket=repo, Key=info_key)
                                is_dataset = True
                            except Exception:
                                pass

                            objects.append(
                                FileObject(
                                    name=Path(logical_path).name,
                                    path=logical_path,
                                    size=0,
                                    created_at=datetime.now(),
                                    modified_at=datetime.now(),
                                    is_file=False,
                                    is_directory=True,
                                    is_dataset=is_dataset,
                                )
                            )

            return objects

        except Exception as e:
            logger.error(f"Error listing objects in path {path}: {str(e)}")
            raise S3StorageException(f"Failed to list objects: {str(e)}")

    async def get_file_stream(self, path: Union[str, Path]) -> AsyncStreamingBody:
        """
        Get a streaming file object from S3.

        Note: The client connection is kept open for streaming.
        The caller should consume the stream promptly or use as async context manager.
        """
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel

            # Create client - need to enter the context manager but keep it alive
            client_ctx = await self._get_client()
            client = await client_ctx.__aenter__()

            try:
                response = await client.get_object(Bucket=repo, Key=key)
                # Wrap the body with client context for cleanup
                return AsyncStreamingBody(response["Body"], client_ctx)
            except Exception:
                # If get_object fails, cleanup the client
                await client_ctx.__aexit__(None, None, None)
                raise

        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise S3StorageException(f"File not found: {path}")
            raise S3StorageException(f"Error getting file stream: {str(e)}")

    def get_file_stream_presigned(
        self, path: Union[str, Path], expiration: int = 3600
    ) -> str:
        """
        Generate a pre-signed URL for direct S3 file access.

        Args:
            path: Path to the file in the bucket
            expiration: Time in seconds for the URL to remain valid (default 1 hour)

        Returns:
            Pre-signed URL string that can be used to directly access the file

        Raises:
            S3StorageException: If the pre-signed URL cannot be generated

        Note: This method is synchronous as presigned URL generation doesn't benefit from async
        """
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel

            # Check if object exists first (sync operation)
            try:
                self.s3_client.head_object(Bucket=repo, Key=key)
            except ClientError as e:
                if e.response["Error"]["Code"] == "404":
                    raise S3StorageException(f"File not found: {path}")

            # Generate pre-signed URL
            presigned_url = self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": repo, "Key": key},
                ExpiresIn=expiration,
            )

            return presigned_url

        except ClientError as e:
            raise S3StorageException(f"Error generating pre-signed URL: {str(e)}")
        except Exception as e:
            raise S3StorageException(
                f"Unexpected error generating pre-signed URL: {str(e)}"
            )

    async def read_file_content(
        self, path: Union[str, Path], encoding: str = "utf-8"
    ) -> Union[str, bytes]:
        """Read the complete content of a file from S3"""
        try:
            # Use async context manager to ensure proper cleanup
            async with await self.get_file_stream(path) as stream:
                content = await stream.read()

            if encoding:
                try:
                    return content.decode(encoding)
                except UnicodeDecodeError:
                    logger.warning(
                        f"Failed to decode {path} with {encoding}, returning bytes"
                    )
                    return content
            return content

        except Exception as e:
            raise S3StorageException(f"Error reading file content: {str(e)}")

    async def upload_file(
        self,
        local_path: Union[str, Path],
        s3_path: Union[str, Path],
        content_type: Optional[str] = None,
    ) -> bool:
        """Upload a local file to S3"""
        try:
            repo, rel = self._split_repo_path(s3_path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            extra_args = {}

            if content_type:
                extra_args["ContentType"] = content_type

            async with await self._get_client() as client:
                await client.upload_file(
                    str(local_path), repo, key, ExtraArgs=extra_args
                )
            return True

        except Exception as e:
            logger.error(f"Error uploading file {local_path} to {s3_path}: {str(e)}")
            raise S3StorageException(f"Failed to upload file: {str(e)}")

    async def upload_fileobj(
        self,
        file_obj: BinaryIO,
        s3_path: Union[str, Path],
        content_type: Optional[str] = None,
    ) -> bool:
        """Upload a file-like object to S3"""
        try:
            repo, rel = self._split_repo_path(s3_path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            extra_args = {}

            if content_type:
                extra_args["ContentType"] = content_type

            async with await self._get_client() as client:
                await client.upload_fileobj(file_obj, repo, key, ExtraArgs=extra_args)
            return True

        except Exception as e:
            logger.error(f"Error uploading file object to {s3_path}: {str(e)}")
            raise S3StorageException(f"Failed to upload file object: {str(e)}")

    async def delete_object(self, path: Union[str, Path]) -> bool:
        """Delete an object from S3"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            async with await self._get_client() as client:
                await client.delete_object(Bucket=repo, Key=key)
            return True

        except Exception as e:
            logger.error(f"Error deleting object {path}: {str(e)}")
            raise S3StorageException(f"Failed to delete object: {str(e)}")

    async def calculate_directory_size(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Calculate the total size and file count for a directory in S3"""
        try:
            objects = await self.list_objects(path, recursive=True)
            files = [obj for obj in objects if obj.is_file]

            total_size = sum(obj.size for obj in files)
            file_count = len(files)

            return {
                "total_size_bytes": total_size,
                "file_count": file_count,
                "directory_count": len([obj for obj in objects if obj.is_directory]),
            }

        except Exception as e:
            logger.error(f"Error calculating directory size for {path}: {str(e)}")
            return {"total_size_bytes": 0, "file_count": 0, "directory_count": 0}
