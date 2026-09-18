from typing import List, Optional, Dict, Any
import lakefs
from lakefs.client import Client as LakeFSClient
from lakefs_sdk import Configuration, ApiClient, ObjectsApi
from loguru import logger
from datetime import datetime
from urllib.parse import unquote


class LakeFSStorage:
    """
    LakeFS storage adapter for branch and commit operations across repositories.
    Works alongside the existing S3Storage for data operations.
    """

    def __init__(
        self,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        repository_name: Optional[str] = None,
    ):
        """
        Initialize LakeFS client.

        Args:
            endpoint_url: LakeFS server URL
            access_key_id: LakeFS access key ID
            secret_access_key: LakeFS secret access key
            repository_name: Optional default LakeFS repository (unused for routing)
        """
        self.default_repository_name = repository_name
        self.endpoint_url = endpoint_url
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key

        # Configure high-level LakeFS client for branch/commit operations
        self.client = LakeFSClient(
            host=endpoint_url,
            username=access_key_id,
            password=secret_access_key,
        )

        # Configure low-level SDK client for objects API (presigned URLs)
        # LakeFS SDK expects the API endpoint to include /api/v1
        api_endpoint = endpoint_url.rstrip("/") + "/api/v1"
        self.sdk_configuration = Configuration(
            host=api_endpoint,
            username=access_key_id,
            password=secret_access_key,
        )
        self.sdk_api_client = ApiClient(self.sdk_configuration)

        # Configure the underlying HTTP client for better connection management
        if hasattr(self.client, "api_client") and hasattr(
            self.client.api_client, "rest_client"
        ):
            # Set connection pool configuration
            rest_client = self.client.api_client.rest_client
            if hasattr(rest_client, "pool_manager"):
                # Configure urllib3 connection pooling for future pools
                rest_client.pool_manager.connection_pool_kw.update(
                    {
                        "maxsize": 10,  # Max connections in pool
                        "block": False,  # Don't block if pool is full
                    }
                )

                # Also configure existing pools to close idle connections
                # This ensures connections are cleaned up between requests
                for pool in rest_client.pool_manager.pools.values():
                    if hasattr(pool, "timeout"):
                        # Set aggressive timeout for idle connections
                        pool.timeout = 5.0

    def cleanup_idle_connections(self):
        """Clean up idle connections from the pool without closing the client.

        This can be called periodically or after requests to ensure connections
        are properly cleaned up when the frontend refreshes.
        """
        try:
            if hasattr(self, "client") and hasattr(self.client, "api_client"):
                if hasattr(self.client.api_client, "rest_client"):
                    rest_client = self.client.api_client.rest_client
                    if hasattr(rest_client, "pool_manager"):
                        # Clear idle connections from all pools
                        if hasattr(rest_client.pool_manager, "pools"):
                            for pool in rest_client.pool_manager.pools.values():
                                # Close connections that have been idle
                                if hasattr(pool, "_get_conn"):
                                    # This forces the pool to cleanup idle connections
                                    try:
                                        pool.pool.clear()
                                    except Exception:
                                        pass
                        logger.debug("Cleaned up idle LakeFS connections")
        except Exception as e:
            logger.debug(f"Error cleaning up idle connections: {e}")

    def close(self):
        """Close the LakeFS clients and cleanup connections."""
        try:
            # Close high-level client
            if hasattr(self, "client"):
                # Close the underlying REST client if available
                if hasattr(self.client, "api_client"):
                    api_client = self.client.api_client
                    if hasattr(api_client, "rest_client"):
                        rest_client = api_client.rest_client
                        if hasattr(rest_client, "pool_manager"):
                            # Clear the connection pool completely
                            rest_client.pool_manager.clear()

            # Close SDK client (ApiClient)
            if hasattr(self, "sdk_api_client"):
                if hasattr(self.sdk_api_client, "rest_client"):
                    sdk_rest_client = self.sdk_api_client.rest_client
                    if hasattr(sdk_rest_client, "pool_manager"):
                        sdk_rest_client.pool_manager.clear()
                # Also close the client
                if hasattr(self.sdk_api_client, "close"):
                    self.sdk_api_client.close()

            logger.debug("Closed LakeFS client connections")
        except Exception as e:
            logger.warning(f"Error closing LakeFS clients: {e}")

    def __del__(self):
        """Cleanup when object is garbage collected."""
        self.close()

    def get_presigned_url(
        self, repo_name: str, ref: str, path: str, expiration: int = 3600
    ) -> str:
        """
        Generate a presigned URL using LakeFS API for direct storage access.

        Args:
            repo_name: Repository name
            ref: Branch or commit reference (e.g., "main")
            path: Path to the file within the repository
            expiration: Time in seconds for the URL to remain valid (default 1 hour)

        Returns:
            Presigned URL string for direct access to the underlying storage

        Raises:
            Exception: If presigned URL cannot be generated
        """
        try:
            # Use LakeFS SDK objects API to get presigned URL
            # Use stat_object with presign=True to get the physical_address (presigned URL)
            objects_api = ObjectsApi(self.sdk_api_client)

            # stat_object with presign=True returns ObjectStats with physical_address
            stats = objects_api.stat_object(
                repository=repo_name,
                ref=ref,
                path=path,
                presign=True,  # Request presigned URL in physical_address
            )

            # Extract the physical_address which contains the presigned URL
            if hasattr(stats, "physical_address") and stats.physical_address:
                return stats.physical_address
            else:
                logger.error(
                    f"No physical_address in response from LakeFS. Stats: {stats}"
                )
                raise Exception(
                    "Failed to get presigned URL from LakeFS: no physical_address in response"
                )

        except Exception as e:
            logger.error(
                f"Failed to generate presigned URL for {repo_name}/{ref}/{path}: {str(e)}"
            )
            raise

    def _repo(self, repo_name: str):
        try:
            return lakefs.repository(repository_id=repo_name, client=self.client)
        except Exception as e:
            logger.error(f"Failed to open LakeFS repository '{repo_name}': {e}")
            raise

    def get_object_stat(
        self, repo_name: str, ref: str, path: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get object statistics including checksum from LakeFS.
        Uses stat() which only fetches metadata, not the file content.

        Args:
            repo_name: Repository name
            ref: Branch or commit ref
            path: Object path

        Returns:
            Dictionary with object stats including checksum, or None if not found
        """
        try:
            repo = self._repo(repo_name)
            branch = repo.branch(ref)
            obj = branch.object(path)

            # Get object stats - this should NOT download the file, only metadata
            stats = obj.stat()

            # Extract relevant information
            result = {
                "path": stats.path if hasattr(stats, "path") else path,
                "size": stats.size_bytes if hasattr(stats, "size_bytes") else 0,
                "checksum": stats.checksum if hasattr(stats, "checksum") else None,
                "mtime": stats.mtime if hasattr(stats, "mtime") else None,
                "content_type": stats.content_type
                if hasattr(stats, "content_type")
                else None,
            }

            return result

        except Exception as e:
            logger.warning(
                f"Failed to get object stats for {repo_name}/{ref}/{path}: {e}"
            )
            return None

    def list_repositories(self) -> List[Dict[str, Any]]:
        try:
            repos = []
            for r in lakefs.repositories(client=self.client):
                repos.append({"id": r.id})
            return repos
        except Exception as e:
            logger.error(f"Failed to list repositories: {e}")
            raise

    def list_branches(
        self, repo_name: str, prefix: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        List all branches in the repository.

        Args:
            prefix: Optional prefix to filter branches

        Returns:
            List of branch information dictionaries
        """
        try:
            branches = []
            repo = self._repo(repo_name)
            # List branches using the repository
            for branch_obj in repo.branches():
                try:
                    # Extract the branch name from the Branch object
                    if hasattr(branch_obj, "id"):
                        branch_name = branch_obj.id
                    else:
                        branch_name = str(branch_obj)

                    branch = repo.branch(branch_name)
                    # Get commit info safely
                    commit_id = "unknown"
                    try:
                        if hasattr(branch, "get_commit"):
                            commit = branch.get_commit()
                            if commit and hasattr(commit, "id"):
                                commit_id = str(commit.id) if commit.id else "unknown"
                    except Exception:
                        # If we can't get the commit, use unknown
                        pass

                    branches.append(
                        {
                            "id": branch_name,
                            "commit_id": commit_id,
                            "creation_date": None,  # Not directly available in high-level API
                        }
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not get info for branch {branch_name}: {str(e)}"
                    )

            # Filter by prefix if provided
            if prefix:
                branches = [b for b in branches if b["id"].startswith(prefix)]

            return branches
        except Exception as e:
            logger.error(f"Failed to list branches: {str(e)}")
            raise

    def create_branch(
        self,
        repo_name: str,
        branch_name: str,
        source_branch: str = "main",
    ) -> Dict[str, Any]:
        """
        Create a new branch from an existing branch.

        Args:
            branch_name: Name for the new branch
            source_branch: Name of the source branch to fork from

        Returns:
            Information about the created branch
        """
        try:
            # Create new branch from source branch
            repo = self._repo(repo_name)
            new_branch = repo.branch(branch_name).create(
                source_reference=source_branch, exist_ok=False
            )

            logger.info(f"Created branch '{branch_name}' from '{source_branch}'")

            # Get commit info for the new branch
            commit_id = (
                new_branch.get_commit().id
                if hasattr(new_branch, "get_commit")
                else "unknown"
            )

            return {
                "id": branch_name,
                "commit_id": commit_id,
                "source_branch": source_branch,
                "creation_date": None,  # Not directly available in high-level API
            }
        except Exception as e:
            logger.error(f"Failed to create branch '{branch_name}': {str(e)}")
            raise

    def get_branch(self, repo_name: str, branch_name: str) -> Dict[str, Any]:
        """
        Get information about a specific branch.

        Args:
            branch_name: Name of the branch

        Returns:
            Branch information dictionary
        """
        try:
            repo = self._repo(repo_name)
            branch = repo.branch(branch_name)

            # Get commit info
            commit_id = (
                branch.get_commit().id if hasattr(branch, "get_commit") else "unknown"
            )

            return {
                "id": branch_name,
                "commit_id": commit_id,
                "creation_date": None,  # Not directly available in high-level API
            }
        except Exception as e:
            logger.error(f"Failed to get branch '{branch_name}': {str(e)}")
            raise

    def commit_changes(
        self,
        repo_name: str,
        branch_name: str,
        message: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Commit changes on a branch.

        Args:
            branch_name: Name of the branch to commit to
            message: Commit message
            metadata: Optional metadata for the commit

        Returns:
            Commit ID
        """
        try:
            repo = self._repo(repo_name)
            branch = repo.branch(branch_name)

            # Commit with message and optional metadata
            commit_result = branch.commit(message=message, metadata=metadata or {})

            commit_id = (
                commit_result.id if hasattr(commit_result, "id") else str(commit_result)
            )
            logger.info(f"Committed changes to branch '{branch_name}': {commit_id}")

            return commit_id
        except Exception as e:
            logger.error(
                f"Failed to commit changes to branch '{branch_name}': {str(e)}"
            )
            raise

    def get_commit_history(
        self,
        repo_name: str,
        branch_name: str,
        path_prefix: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Get commit history for a branch, optionally filtered by path.

        Args:
            branch_name: Name of the branch
            path_prefix: Optional path prefix to filter commits
            limit: Maximum number of commits to return

        Returns:
            List of commit information dictionaries
        """
        try:
            repo = self._repo(repo_name)
            branch = repo.branch(branch_name)
            commits = []

            # Helper to normalize dataset paths for robust matching
            def _normalize_path(path: Optional[str]) -> str:
                if path is None:
                    return ""
                # Decode URL-encoded characters and normalize slashes
                p = unquote(str(path)).strip()
                # Remove leading/trailing slashes for consistent comparison
                while p.startswith("/"):
                    p = p[1:]
                while p.endswith("/"):
                    p = p[:-1]
                # Collapse multiple slashes
                while "//" in p:
                    p = p.replace("//", "/")
                return p

            filter_norm = _normalize_path(path_prefix) if path_prefix else ""
            # Compatibility: also consider filter without leading repo segment
            filter_candidates = []
            if filter_norm:
                filter_candidates.append(filter_norm)
                if "/" in filter_norm:
                    filter_candidates.append(filter_norm.split("/", 1)[1])

            # Get commit log for the branch
            for commit in branch.log(max_amount=limit):
                # Convert creation_date from timestamp to ISO format string
                creation_date = None
                if (
                    hasattr(commit, "creation_date")
                    and commit.creation_date is not None
                ):
                    try:
                        # LakeFS returns creation_date in different formats
                        # Try to determine the correct conversion
                        timestamp = commit.creation_date

                        # Skip if timestamp is 0 or negative (invalid)
                        if timestamp <= 0:
                            logger.debug(
                                f"Invalid timestamp for commit {commit.id}: {timestamp}"
                            )
                            creation_date = None
                        # If timestamp is very small (< 1000), it's likely already in seconds
                        elif timestamp < 1000:
                            creation_date = datetime.fromtimestamp(
                                timestamp
                            ).isoformat()
                        # If timestamp is < 10000000000 (before year 2286), it's likely in seconds
                        elif timestamp < 10_000_000_000:
                            creation_date = datetime.fromtimestamp(
                                timestamp
                            ).isoformat()
                        # If timestamp is < 10000000000000 (before year 2286), it's likely in milliseconds
                        elif timestamp < 10_000_000_000_000:
                            creation_date = datetime.fromtimestamp(
                                timestamp / 1000
                            ).isoformat()
                        # Otherwise assume nanoseconds
                        else:
                            creation_date = datetime.fromtimestamp(
                                timestamp / 1_000_000_000
                            ).isoformat()
                    except (ValueError, TypeError, OSError) as e:
                        logger.debug(
                            f"Failed to convert timestamp {commit.creation_date} for commit {commit.id}: {e}"
                        )
                        creation_date = None

                commit_info = {
                    "id": commit.id,
                    "message": commit.message,
                    "author": commit.committer
                    if hasattr(commit, "committer")
                    else "Unknown",
                    "creation_date": creation_date,
                    "metadata": commit.metadata if hasattr(commit, "metadata") else {},
                }

                # Filter by path if specified (check metadata for dataset info)
                if filter_candidates:
                    dataset_meta = commit_info.get("metadata", {}).get("dataset", "")
                    meta_norm = _normalize_path(dataset_meta)
                    meta_candidates = [meta_norm]
                    if "/" in meta_norm:
                        meta_candidates.append(meta_norm.split("/", 1)[1])

                    matched = False
                    for f in filter_candidates:
                        for m in meta_candidates:
                            if m == f or m.startswith(f + "/") or f.startswith(m + "/"):
                                matched = True
                                break
                        if matched:
                            break

                    if matched:
                        commits.append(commit_info)
                else:
                    commits.append(commit_info)

            return commits
        except Exception as e:
            logger.error(
                f"Failed to get commit history for branch '{branch_name}': {str(e)}"
            )
            return []

    def get_commit_details(
        self, repo_name: str, branch_name: str, commit_id: str
    ) -> Dict[str, Any]:
        """
        Get detailed information about a specific commit.

        Args:
            branch_name: Name of the branch
            commit_id: Commit ID

        Returns:
            Detailed commit information
        """
        try:
            repo = self._repo(repo_name)
            branch = repo.branch(branch_name)
            commit = branch.get_commit(commit_id)

            # Convert creation_date from timestamp to ISO format string
            creation_date = None
            if hasattr(commit, "creation_date") and commit.creation_date is not None:
                try:
                    # LakeFS returns creation_date in different formats
                    # Try to determine the correct conversion
                    timestamp = commit.creation_date

                    # Skip if timestamp is 0 or negative (invalid)
                    if timestamp <= 0:
                        logger.debug(
                            f"Invalid timestamp for commit {commit.id}: {timestamp}"
                        )
                        creation_date = None
                    # If timestamp is very small (< 1000), it's likely already in seconds
                    elif timestamp < 1000:
                        creation_date = datetime.fromtimestamp(timestamp).isoformat()
                    # If timestamp is < 10000000000 (before year 2286), it's likely in seconds
                    elif timestamp < 10_000_000_000:
                        creation_date = datetime.fromtimestamp(timestamp).isoformat()
                    # If timestamp is < 10000000000000 (before year 2286), it's likely in milliseconds
                    elif timestamp < 10_000_000_000_000:
                        creation_date = datetime.fromtimestamp(
                            timestamp / 1000
                        ).isoformat()
                    # Otherwise assume nanoseconds
                    else:
                        creation_date = datetime.fromtimestamp(
                            timestamp / 1_000_000_000
                        ).isoformat()
                except (ValueError, TypeError, OSError) as e:
                    logger.debug(
                        f"Failed to convert timestamp {commit.creation_date} for commit {commit.id}: {e}"
                    )
                    creation_date = None

            return {
                "id": commit.id,
                "message": commit.message,
                "author": commit.committer
                if hasattr(commit, "committer")
                else "Unknown",
                "creation_date": creation_date,
                "metadata": commit.metadata if hasattr(commit, "metadata") else {},
                "parents": commit.parents if hasattr(commit, "parents") else [],
            }
        except Exception as e:
            logger.error(f"Failed to get commit details for '{commit_id}': {str(e)}")
            raise
