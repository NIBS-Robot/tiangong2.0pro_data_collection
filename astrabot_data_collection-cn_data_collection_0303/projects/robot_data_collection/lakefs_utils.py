"""
LakeFS utilities for dataset management and resume functionality.

Author: Assistant
Date: 2025-01-XX
Description: Centralized LakeFS functionality for dataset management, including
path parsing, branch management, file upload/download, and resume capabilities.
"""

import os
import io
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import json
import subprocess
import lakefs
from lakefs.client import Client
from lakefs_sdk import Configuration, ApiClient, ObjectsApi

# Module-level cache for Vault login state
_VAULT_LOGIN_DONE = True
# Module-level singleton for LakeFSManager
_LAKEFS_MANAGER_INSTANCE = None


class LakeFSIOWrapper(io.IOBase):
    """
    Wrapper that makes lakefs.object.ObjectReader compatible with io.IOBase.

    This wrapper is needed because torchcodec requires file handles to inherit
    from Python's io.IOBase class, but LakeFS ObjectReader inherits from
    lakefs.object.LakeFSIOBase and typing.IO instead.

    The wrapper delegates all operations to the underlying ObjectReader while
    satisfying torchcodec's type requirements.
    """

    def __init__(self, object_reader):
        """
        Initialize the wrapper with a LakeFS ObjectReader.

        Args:
            object_reader: lakefs.object.ObjectReader instance
        """
        self._reader = object_reader
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        """Read and return up to size bytes, or all bytes if size is -1."""
        if self._closed:
            raise ValueError("I/O operation on closed file")

        # LakeFS ObjectReader doesn't accept -1, so we need to read to EOF manually
        if size == -1 or size is None:
            # Read all remaining bytes
            chunks = []
            chunk_size = 1024 * 1024  # 1MB chunks
            while True:
                chunk = self._reader.read(chunk_size)
                if not chunk:
                    break
                chunks.append(chunk)
            return b''.join(chunks)
        else:
            return self._reader.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        """
        Change stream position.

        Args:
            offset: Position offset
            whence: Reference point (0=start, 1=current, 2=end)

        Returns:
            New absolute position
        """
        if self._closed:
            raise ValueError("I/O operation on closed file")
        return self._reader.seek(offset, whence)

    def tell(self) -> int:
        """Return current stream position."""
        if self._closed:
            raise ValueError("I/O operation on closed file")
        return self._reader.tell()

    def readable(self) -> bool:
        """Return whether object supports reading."""
        return not self._closed and self._reader.readable()

    def seekable(self) -> bool:
        """Return whether object supports random access."""
        return not self._closed and self._reader.seekable()

    def writable(self) -> bool:
        """Return whether object supports writing."""
        return False  # Read-only

    def close(self):
        """Close the file."""
        if not self._closed:
            self._reader.close()
            self._closed = True

    @property
    def closed(self) -> bool:
        """True if the file is closed."""
        return self._closed

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False

    def fileno(self):
        """Return underlying file descriptor if available."""
        # LakeFS ObjectReader doesn't have a real file descriptor
        raise io.UnsupportedOperation("fileno")

    def isatty(self) -> bool:
        """Return whether this is an interactive stream."""
        return False


class LakeFSManager:
    """Manager class for LakeFS operations."""
    
    def __init__(self):
        """
        Initialize LakeFS manager.
        
        Credentials are loaded exclusively from Vault via OIDC login.
        Required environment variables:
        - VAULT_ADDR: Vault server address
        - LAKEFS_VAULT_MOUNT: KV mount name (default: "kv")
        - LAKEFS_VAULT_PATH: KV path under the mount (default: "lakefs")
        """
        # Load credentials from Vault via OIDC login
        creds = self._load_lakefs_credentials_from_vault()
        if not creds:
            raise ValueError(
                "Failed to load LakeFS credentials from Vault. "
                "Please ensure VAULT_ADDR is set and you are authenticated with Vault."
            )
        
        self.access_key = creds.get("access_key_id")
        self.secret_key = creds.get("secret_access_key")
        self.endpoint_url = creds.get("endpoint_url")
        
        if not all([self.access_key, self.secret_key, self.endpoint_url]):
            raise ValueError(
                "Incomplete LakeFS credentials in Vault. "
                "Please ensure access_key_id, secret_access_key, and s3_endpoint are set in Vault."
            )
        
        self._client = None
        self._sdk_api_client = None

    @staticmethod
    def _load_lakefs_credentials_from_vault() -> Optional[Dict[str, str]]:
        """
        Load LakeFS credentials from Vault using one of the following strategies:
        1) Python hvac client (preferred, if installed)
        2) Vault CLI fallback

        Auth strategy order:
        - Use existing VAULT_TOKEN if present
        - If OIDC/JWT token and role are provided (OIDC_ID_TOKEN, VAULT_ROLE), exchange via JWT auth
        - Otherwise, attempt interactive `vault login -method=oidc` via CLI

        Required envs:
        - VAULT_ADDR: Vault server address (e.g., http://vault:8200)
        Optional envs:
        - LAKEFS_VAULT_MOUNT: KV mount name (default: "secret")
        - LAKEFS_VAULT_PATH: KV path under the mount (default: "robot/lakefs")
        - VAULT_ROLE, OIDC_ID_TOKEN: for non-interactive JWT login when using hvac
        """
        vault_addr = os.getenv("VAULT_ADDR")
        if not vault_addr:
            logging.debug("VAULT_ADDR not set; skipping Vault lookup for LakeFS credentials.")
            return None

        mount = os.getenv("LAKEFS_VAULT_MOUNT", "kv")
        path = os.getenv("LAKEFS_VAULT_PATH", "lakefs")

        # Only force login if we haven't successfully logged in before in this process
        global _VAULT_LOGIN_DONE
        force_login = not _VAULT_LOGIN_DONE
        
        try:
            vault_cmd = LakeFSManager._find_vault_cli()
            if not vault_cmd:
                raise FileNotFoundError("vault CLI not found")
            
            LakeFSManager._ensure_vault_cli_login(vault_addr, force_login=force_login)
            # Prefer modern CLI syntax with -mount
            try:
                raw = subprocess.check_output([
                    vault_cmd, "kv", "get", "-mount", mount, "-format=json", path
                ], stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                # Fallback to legacy form: vault kv get -format=json secret/robot/lakefs
                raw = subprocess.check_output([
                    vault_cmd, "kv", "get", "-format=json", f"{mount}/{path}"
                ], stderr=subprocess.STDOUT)
            payload = json.loads(raw)
            data = payload.get("data", {}).get("data", {}) or payload.get("data", {})
            
            # Mark login as successful if we got here
            _VAULT_LOGIN_DONE = True
            
            return {
                "access_key_id": data.get("access_key_id"),
                "secret_access_key": data.get("secret_access_key"),
                "endpoint_url": data.get("s3_endpoint"),  # Your Vault uses 's3_endpoint' not 'endpoint_url'
            }
        except Exception as e:
            logging.warning(f"Vault CLI retrieval failed: {e}, trying hvac client.")
            # Try using hvac client.
            # We cannot ensure that ray nodes have vault cli installed.
            import hvac
            
            # Read token from file or environment
            token = LakeFSManager._read_local_vault_token()
            if not token:
                raise RuntimeError(
                    f"Vault CLI failed and no token available for hvac fallback. "
                    f"Please run 'vault login -method=oidc' first."
                )
            
            client = hvac.Client(url=vault_addr, token=token)
            obj_storage_secret = client.secrets.kv.read_secret_version(
                path=f"lakefs",
                mount_point="kv",
                raise_on_deleted_version=True
            )
            return {
                "access_key_id": obj_storage_secret["data"]["data"]["access_key_id"],
                "secret_access_key": obj_storage_secret["data"]["data"]["secret_access_key"],
                "endpoint_url": obj_storage_secret["data"]["data"]["s3_endpoint"],
            }

    @staticmethod
    def _find_vault_cli() -> Optional[str]:
        """Find the vault CLI executable, checking common locations."""
        import shutil
        # Check if vault is in PATH
        vault_path = shutil.which("vault")
        if vault_path:
            return vault_path
        # Check common installation locations
        common_paths = [
            "/snap/bin/vault",
            "/usr/local/bin/vault",
            "/usr/bin/vault",
            os.path.expanduser("~/bin/vault"),
        ]
        for path in common_paths:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
        return None

    @staticmethod
    def _ensure_vault_cli_login(vault_addr: str, force_login: bool = False) -> None:
        """
        Ensure the Vault CLI is authenticated. When force_login is True,
        always perform an OIDC login before access.
        This may prompt the user interactively depending on environment. 
        """
        vault_cmd = LakeFSManager._find_vault_cli()
        if not vault_cmd:
            raise FileNotFoundError("vault CLI not found in PATH or common locations")
        
        env = os.environ.copy()
        env.setdefault("VAULT_ADDR", vault_addr)

        if not force_login:
            # Quick check: token lookup
            try:
                subprocess.check_output([vault_cmd, "token", "lookup", "-format=json"], env=env, stderr=subprocess.STDOUT)
                return
            except Exception:
                pass

        # Perform interactive OIDC login every time when forced, or if lookup failed
        try:
            subprocess.check_call([vault_cmd, "login", "-method=oidc"], env=env)
        except Exception as e:
            token_hint = " and ensure a token is available in VAULT_TOKEN or ~/.vault-token"
            raise RuntimeError(f"Vault OIDC login failed: {e}. Please run 'vault login -method=oidc'{token_hint}.")

    @staticmethod
    def _read_local_vault_token() -> Optional[str]:
        """Read Vault token from standard local file if present."""
        token = os.getenv("VAULT_TOKEN")
        if token:
            return token
        try:
            token_path = os.path.expanduser("~/.vault-token")
            if os.path.exists(token_path):
                with open(token_path, "r") as f:
                    contents = f.read().strip()
                    return contents or None
        except Exception:
            return None
        return None
    
    @property
    def client(self) -> Client:
        """Get or create LakeFS client."""
        if self._client is None:
            self._client = Client(
                username=self.access_key,
                password=self.secret_key,
                host=self.endpoint_url,
            )
        return self._client
    
    @property
    def sdk_api_client(self) -> ApiClient:
        """Get or create LakeFS SDK API client for presigned URLs."""
        if self._sdk_api_client is None:
            # LakeFS SDK expects the API endpoint to include /api/v1
            api_endpoint = self.endpoint_url.rstrip("/") + "/api/v1"
            sdk_configuration = Configuration(
                host=api_endpoint,
                username=self.access_key,
                password=self.secret_key,
            )
            self._sdk_api_client = ApiClient(sdk_configuration)
        return self._sdk_api_client
    
    @staticmethod
    def is_lakefs_path(path: str | Path) -> bool:
        """Check if the path is a LakeFS path."""
        return str(path).startswith('lakefs:/')
    
    @staticmethod
    def parse_lakefs_path(lakefs_path: str) -> Tuple[str, str, str]:
        """
        Parse LakeFS path into repository, branch, and path components.
        
        Args:
            lakefs_path: LakeFS path in format lakefs://repository/branch/path
            
        Returns:
            Tuple of (repository, branch, remote_path)
            
        Raises:
            ValueError: If path format is invalid
        """
        #print(f"DBG: parse_lakefs_path - input: '{lakefs_path}'")
        
        if not lakefs_path.startswith('lakefs://'):
            raise ValueError(f"Invalid LakeFS path format: {lakefs_path}")
        
        # Remove lakefs:// prefix
        path_part = lakefs_path[9:]  # len('lakefs://') = 9
        #print(f"DBG: parse_lakefs_path - after removing prefix: '{path_part}'")
        
        # Split into components
        parts = path_part.split('/', 2)
        #print(f"DBG: parse_lakefs_path - split parts: {parts}")
        
        if len(parts) < 2:
            raise ValueError(f"LakeFS path must include repository and branch: {lakefs_path}")
        
        repository = parts[0]
        branch = parts[1]
        remote_path = parts[2] if len(parts) > 2 else ""
        
        #print(f"DBG: parse_lakefs_path - repository: '{repository}', branch: '{branch}', remote_path: '{remote_path}'")
        
        return repository, branch, remote_path
    
    @staticmethod
    def sanitize_branch_name(name: str) -> str:
        """
        Sanitize a string to be a valid LakeFS branch name.
        Branch names must consist of letters, digits, underscores and dashes,
        and cannot start with a dash.
        """
        import re
        # Replace invalid characters with underscores
        sanitized = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
        # Ensure it doesn't start with a dash
        if sanitized.startswith('-'):
            sanitized = 'branch_' + sanitized[1:]
        # Ensure it's not empty
        if not sanitized:
            sanitized = 'default_branch'
        return sanitized
    
    def get_presigned_url(self, lakefs_path: str, expiration: int = 3600) -> str:
        """
        Convert a LakeFS path to an HTTP presigned URL for direct access.
        
        This is useful for accessing LakeFS files with tools that don't support
        the lakefs:// protocol (like torchcodec for video decoding).
        
        Args:
            lakefs_path: LakeFS path in format lakefs://repository/branch/path/to/file
            expiration: Time in seconds for the URL to remain valid (default 1 hour)
            
        Returns:
            HTTP presigned URL string for direct access to the file
            
        Raises:
            ValueError: If path format is invalid
            Exception: If presigned URL cannot be generated
            
        Example:
            >>> manager = get_lakefs_manager()
            >>> url = manager.get_presigned_url(
            ...     "lakefs://cn-dataset/main/videos/episode_0.mp4"
            ... )
            >>> # url is now an HTTP URL that can be used with torchcodec
        """
        # Parse the LakeFS path
        repository, branch, file_path = self.parse_lakefs_path(lakefs_path)
        
        try:
            # Use LakeFS SDK objects API to get presigned URL
            objects_api = ObjectsApi(self.sdk_api_client)
            
            # stat_object with presign=True returns ObjectStats with physical_address (presigned URL)
            stats = objects_api.stat_object(
                repository=repository,
                ref=branch,
                path=file_path,
                presign=True,  # Request presigned URL in physical_address
            )
            
            # Extract the physical_address which contains the presigned URL
            if hasattr(stats, "physical_address") and stats.physical_address:
                logging.debug(f"Generated presigned URL for {lakefs_path}")
                return stats.physical_address
            else:
                logging.error(f"No physical_address in response from LakeFS for {lakefs_path}")
                raise Exception(
                    f"Failed to get presigned URL from LakeFS: no physical_address in response for {lakefs_path}"
                )
                
        except Exception as e:
            logging.error(f"Failed to generate presigned URL for {lakefs_path}: {str(e)}")
            raise
    
    def get_or_create_branch(self, repository: str, branch: str, source_reference: str = "main", create_branch: bool = True) -> Any:
        """
        Get existing branch or create new one if it doesn't exist.
        
        Args:
            repository: Repository name
            branch: Branch name  
            source_reference: Source branch to create from if branch doesn't exist
            
        Returns:
            LakeFS branch object
        """
        repo = lakefs.repository(repository, client=self.client)
        
        # List all branches to check if the target branch exists
        try:
            existing_branches = list(repo.branches())
            branch_names = [b.id for b in existing_branches]
            
            if branch in branch_names:
                # Branch exists, use it
                lakefs_branch = repo.branch(branch)
                logging.info(f"Branch '{branch}' already exists, using existing branch")
            else:
                # Branch doesn't exist, create it
                if create_branch:
                    logging.info(f"Branch '{branch}' doesn't exist, creating new branch")
                    lakefs_branch = repo.branch(branch).create(source_reference=source_reference)
                    logging.info(f"Successfully created branch '{branch}'")
                else:
                    raise ValueError(f"Branch '{branch}' doesn't exist, and create_branch is False")
                
        except Exception as e:
            logging.error(f"Error checking/creating branch '{branch}': {e}")
            # Fallback: try to use the branch anyway (in case it exists but listing failed)
            try:
                lakefs_branch = repo.branch(branch)
                logging.info(f"Fallback: using branch '{branch}' (may or may not exist)")
            except Exception as fallback_error:
                logging.error(f"Fallback failed for branch '{branch}': {fallback_error}")
                raise fallback_error
        
        return lakefs_branch
    
    def download_files(self, repository: str, branch: str, remote_path: str, local_root: Path, 
                      filter_prefix: Optional[str] = None, max_files: Optional[int] = None) -> int:
        """
        Download files from LakeFS to local directory.
        
        Args:
            repository: Repository name
            branch: Branch name
            remote_path: Remote path prefix
            local_root: Local directory to download to
            filter_prefix: Optional filter to only download files matching this prefix (e.g., "meta/")
            max_files: Optional maximum number of files to download
            
        Returns:
            Number of files downloaded
        """
        # Ensure local directory exists
        local_root.mkdir(parents=True, exist_ok=True)
        
        logging.info(f"Downloading from LakeFS: {repository}/{branch}/{remote_path} -> {local_root}")
        
        try:
            # Get repository and branch
            #print(f"DBG: Connecting to LakeFS repository: {repository}")
            repo = lakefs.repository(repository, client=self.client)
            #print(f"DBG: Getting branch: {branch}")
            lakefs_branch = repo.branch(branch)
            
            # List all objects in the remote path
            if remote_path:
                prefix = remote_path.rstrip('/') + '/'
            else:
                prefix = ""
            
            # Add filter prefix if specified (e.g., for meta/ folder only)
            if filter_prefix:
                if prefix:
                    full_prefix = prefix + filter_prefix
                else:
                    full_prefix = filter_prefix
                logging.info(f"Filtering files with prefix: {filter_prefix}")
            else:
                full_prefix = prefix
            
            # Download existing files
            try:
                #print(f"DBG: Listing objects with prefix: {full_prefix}")
                objects = list(lakefs_branch.objects(prefix=full_prefix))
                #print(f"DBG: Found {len(objects)} objects")
                # for obj in objects:
                    #print(f"DBG: Object path: {obj.path}")
                
                if objects:
                    filter_msg = f" (filtered by '{filter_prefix}')" if filter_prefix else ""
                    logging.info(f"Found {len(objects)} existing files in LakeFS{filter_msg}, downloading...")
                    
                    downloaded_count = 0
                    for obj in objects:
                        # Get relative path by removing the original prefix (not the filtered one)
                        rel_path = obj.path[len(prefix):] if prefix else obj.path
                        local_file_path = local_root / rel_path
                        #print(f"DBG: Downloading {obj.path} -> {local_file_path}")
                        
                        # Create directory if needed
                        local_file_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        # Download file
                        try:
                            with open(local_file_path, 'wb') as f:
                                content = lakefs_branch.object(obj.path).reader()
                                f.write(content.read())
                            
                            #print(f"DBG: Successfully downloaded: {obj.path} -> {local_file_path}")
                            #logging.debug(f"Downloaded: {obj.path} -> {local_file_path}")
                            downloaded_count += 1
                        except Exception as e:
                            #print(f"DBG: Failed to download {obj.path}: {e}")
                            logging.warning(f"Failed to download {obj.path}: {e}")
                    
                    logging.info(f"Successfully downloaded {downloaded_count} files from LakeFS")
                    return downloaded_count
                else:
                    logging.info("No existing files found in LakeFS, starting fresh")
                    return 0
                    
            except Exception as e:
                logging.warning(f"Failed to list/download files from LakeFS: {e}")
                logging.info("Continuing with empty local directory")
                return 0
        
        except Exception as e:
            logging.error(f"Failed to setup LakeFS client for download: {e}")
            logging.info("Continuing with empty local directory")
            return 0
    
    def upload_files(self, files_to_upload: List[Path], repository: str, branch: str, 
                     remote_path: str, local_root: Path) -> int:
        """
        Upload files to LakeFS.
        
        Args:
            files_to_upload: List of local file paths to upload
            repository: Repository name
            branch: Branch name
            remote_path: Remote path prefix
            local_root: Local root directory (for calculating relative paths)
            
        Returns:
            Number of files uploaded successfully
        """
        if not files_to_upload:
            logging.info("No files to upload")
            return 0
        
        try:
            # Get repository and branch
            repo = lakefs.repository(repository, client=self.client)
            lakefs_branch = repo.branch(branch)
            
            uploaded_count = 0
            for file_path in files_to_upload:
                if file_path.exists():
                    # Get relative path from local root
                    rel_path = file_path.relative_to(local_root)
                    
                    # Construct the full remote path
                    if remote_path:
                        full_remote_path = f"{remote_path.rstrip('/')}/{rel_path}"
                    else:
                        full_remote_path = str(rel_path)
                    
                    # Upload file to LakeFS
                    try:
                        with open(file_path, 'rb') as f:
                            file_content = f.read()
                            lakefs_branch.object(full_remote_path).upload(file_content)
                        
                        logging.debug(f"Uploaded: {full_remote_path}")
                        uploaded_count += 1
                    except Exception as e:
                        logging.warning(f"Failed to upload {file_path}: {e}")
                else:
                    logging.warning(f"File not found: {file_path}")
            
            logging.info(f"Successfully uploaded {uploaded_count}/{len(files_to_upload)} files to LakeFS")
            return uploaded_count
            
        except Exception as e:
            logging.error(f"Error uploading files to LakeFS: {e}")
            return 0
    
    def setup_resume(self, lakefs_path: str, local_root: Path, meta_only: bool = True) -> Dict[str, Any]:
        """
        Setup LakeFS resume functionality by downloading existing files from LakeFS
        to the specified local directory.
        
        Args:
            lakefs_path: LakeFS path in format lakefs://repository/branch/path
            local_root: Local directory to download to
            meta_only: If True, only download meta/ folder for resume (default: True)
            
        Returns:
            Dictionary containing LakeFS information for future operations
        """
        repository, branch, remote_path = self.parse_lakefs_path(lakefs_path)
        
        # Download existing files - only meta folder for resume by default
        filter_prefix = "meta/" if meta_only else None
        #print(f"DBG: LakeFSManager.setup_resume - repository: {repository}, branch: {branch}, remote_path: {remote_path}")
        #print(f"DBG: LakeFSManager.setup_resume - local_root: {local_root}, filter_prefix: {filter_prefix}")
        downloaded_count = self.download_files(repository, branch, remote_path, local_root, filter_prefix)
        #print(f"DBG: Downloaded {downloaded_count} files")
        
        # Create necessary directory structure for datasets library
        if meta_only:
            # Create empty data directory structure so datasets library doesn't complain
            data_dir = local_root / "data"
            data_dir.mkdir(exist_ok=True)
            #print(f"DBG: Created empty data directory: {data_dir}")
            
            # Create a dummy chunk directory to satisfy datasets library structure expectations
            chunk_dir = data_dir / "chunk-000"
            chunk_dir.mkdir(exist_ok=True)
            #print(f"DBG: Created chunk directory: {chunk_dir}")
            
            # Download the first parquet file to satisfy datasets library
            # We specifically target chunk-000/episode_000000.parquet to make the directory non-empty
            #print(f"DBG: Downloading first episode parquet file to satisfy datasets library...")
            if remote_path:
                first_episode_prefix = f"{remote_path.rstrip('/')}/data/chunk-000/episode_000000.parquet"
            else:
                first_episode_prefix = "data/chunk-000/episode_000000.parquet"
            minimal_data_count = self.download_files(repository, branch, "", local_root, first_episode_prefix, max_files=1)
            #print(f"DBG: Downloaded {minimal_data_count} data files for datasets library compatibility")
            
            # The file gets downloaded with the full remote path structure, but we need it in the local data/ directory
            # Move the file to the correct location for datasets library
            downloaded_file_path = local_root / first_episode_prefix
            target_file_path = local_root / "data" / "chunk-000" / "episode_000000.parquet"
            
            if downloaded_file_path.exists() and downloaded_file_path != target_file_path:
                import shutil
                #print(f"DBG: Moving parquet file from {downloaded_file_path} to {target_file_path}")
                target_file_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(downloaded_file_path), str(target_file_path))
                #print(f"DBG: Successfully moved parquet file to correct location")
        
        # Store LakeFS information for future uploads
        lakefs_info = {
            'repository': repository,
            'branch': branch,
            'remote_path': remote_path,
            'original_path': lakefs_path,
            'downloaded_files': downloaded_count,
            'meta_only_resume': meta_only,
        }
        
        return lakefs_info


# Convenience functions for backward compatibility and ease of use
def is_lakefs_path(path: str | Path) -> bool:
    """Check if the path is a LakeFS path."""
    return LakeFSManager.is_lakefs_path(path)


def parse_lakefs_path(lakefs_path: str) -> Tuple[str, str, str]:
    """Parse LakeFS path into repository, branch, and path components."""
    return LakeFSManager.parse_lakefs_path(lakefs_path)


def sanitize_branch_name(name: str) -> str:
    """Sanitize a string to be a valid LakeFS branch name."""
    return LakeFSManager.sanitize_branch_name(name)


def get_lakefs_manager() -> LakeFSManager:
    """
    Get singleton LakeFSManager instance to avoid repeated Vault logins.
    
    Returns:
        LakeFSManager instance
    """
    global _LAKEFS_MANAGER_INSTANCE
    if _LAKEFS_MANAGER_INSTANCE is None:
        _LAKEFS_MANAGER_INSTANCE = LakeFSManager()
    return _LAKEFS_MANAGER_INSTANCE


def lakefs_to_http_url(lakefs_path: str, expiration: int = 3600) -> str:
    """
    Convert a LakeFS path to an HTTP presigned URL.
    
    This is a convenience function that converts lakefs:// paths to HTTP URLs
    that can be used with tools that don't support the LakeFS protocol
    (e.g., video decoders, browsers, etc.).
    
    Args:
        lakefs_path: LakeFS path in format lakefs://repository/branch/path/to/file
        expiration: Time in seconds for the URL to remain valid (default 1 hour)
        
    Returns:
        HTTP presigned URL string
        
    Example:
        >>> from robot_common.utils.lakefs_utils import lakefs_to_http_url
        >>> http_url = lakefs_to_http_url("lakefs://repo/main/video.mp4")
        >>> # http_url can now be used with any HTTP-compatible tool
    """
    manager = get_lakefs_manager()
    return manager.get_presigned_url(lakefs_path, expiration)


def setup_lakefs_resume(lakefs_path: str, local_root: Path, meta_only: bool = True) -> Dict[str, Any]:
    """
    Setup LakeFS resume functionality.
    
    Args:
        lakefs_path: LakeFS path in format lakefs://repository/branch/path
        local_root: Local directory to download to
        meta_only: If True, only download meta/ folder for resume (default: True)
        
    Returns:
        Dictionary containing LakeFS information for future operations
    """
    manager = get_lakefs_manager()
    return manager.setup_resume(lakefs_path, local_root, meta_only)


def get_or_create_branch(repository: str, branch: str, source_reference: str = "main", create_branch: bool = True) -> Any:
    """Get existing branch or create new one if it doesn't exist."""
    manager = get_lakefs_manager()
    return manager.get_or_create_branch(repository, branch, source_reference, create_branch)

def upload_episode_files(files_to_upload: List[Path], folders_to_upload: List[Path],
                        lakefs_info: Dict[str, Any], local_root: Path) -> int:
    """
    Upload episode files to LakeFS using the provided LakeFS info.
    
    Args:
        files_to_upload: List of files to upload
        folders_to_upload: List of folders to upload (all files in these folders)
        lakefs_info: LakeFS information dictionary
        local_root: Local root directory
        
    Returns:
        Number of files uploaded successfully
    """
    manager = get_lakefs_manager()
    
    # Collect all files from folders
    all_files = list(files_to_upload)
    for folder_path in folders_to_upload:
        if folder_path.exists():
            for file_path in folder_path.rglob("*"):
                if file_path.is_file():
                    all_files.append(file_path)
    
    return manager.upload_files(
        all_files,
        lakefs_info['repository'],
        lakefs_info['branch'],
        lakefs_info['remote_path'],
        local_root
    )


# ============================================================================
# fsspec Filesystem Implementation for LakeFS
# ============================================================================

class LakeFSFile:
    """
    File-like object for reading files from LakeFS through fsspec.

    This wraps the LakeFSIOWrapper to provide fsspec-compatible file operations.
    """

    def __init__(self, fs, path, mode='rb', block_size=5*1024*1024, **kwargs):
        """
        Initialize LakeFS file.

        Args:
            fs: LakeFSFileSystem instance
            path: File path in format lakefs://repo/branch/path
            mode: File mode (only 'rb' is supported for now)
            block_size: Size of blocks to read
            **kwargs: Additional arguments
        """
        if mode != 'rb':
            raise ValueError(f"Only 'rb' mode is supported, got: {mode}")

        self.fs = fs
        self.path = path
        self.mode = mode
        self.block_size = block_size
        self._reader = None
        self._closed = False
        self._pos = 0

    def _get_reader(self):
        """Lazily initialize the LakeFS reader."""
        if self._reader is None:
            self._reader = self.fs._get_lakefs_reader(self.path)
        return self._reader

    def read(self, size=-1):
        """Read and return up to size bytes."""
        if self._closed:
            raise ValueError("I/O operation on closed file")

        reader = self._get_reader()
        data = reader.read(size)
        if data:
            self._pos += len(data)
        return data

    def seek(self, offset, whence=0):
        """Change stream position."""
        if self._closed:
            raise ValueError("I/O operation on closed file")

        reader = self._get_reader()
        new_pos = reader.seek(offset, whence)
        self._pos = new_pos
        return new_pos

    def tell(self):
        """Return current stream position."""
        if self._closed:
            raise ValueError("I/O operation on closed file")
        return self._pos

    def close(self):
        """Close the file."""
        if not self._closed:
            if self._reader is not None:
                self._reader.close()
            self._closed = True

    @property
    def closed(self):
        """True if the file is closed."""
        return self._closed

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False

    def readable(self):
        """Return whether object supports reading."""
        return not self._closed

    def seekable(self):
        """Return whether object supports random access."""
        return not self._closed


class LakeFSFileSystem:
    """
    fsspec filesystem implementation for LakeFS.

    This filesystem allows HuggingFace datasets and other fsspec-compatible
    tools to read files directly from LakeFS using the lakefs:// protocol.

    Example:
        >>> import fsspec
        >>> fs = fsspec.filesystem('lakefs')
        >>> with fs.open('lakefs://repo/branch/path/to/file.txt', 'rb') as f:
        ...     content = f.read()
    """

    protocol = 'lakefs'

    @classmethod
    def _get_kwargs_from_urls(cls, path):
        """Extract kwargs from URL - required by fsspec."""
        # No special kwargs needed from URL
        return {}

    @classmethod
    def _strip_protocol(cls, path):
        """Strip protocol from path - required by fsspec."""
        if path.startswith('lakefs://'):
            return path[9:]  # Remove 'lakefs://'
        return path

    def __init__(self, **kwargs):
        """
        Initialize LakeFS filesystem.

        Credentials are loaded from Vault via the LakeFSManager singleton.
        """
        self.lakefs_manager = get_lakefs_manager()
        # Set _fs_token attribute required by fsspec
        self._fs_token = 'lakefs'

    def _parse_path(self, path: str) -> Tuple[str, str, str]:
        """
        Parse a lakefs:// path into components.

        Args:
            path: LakeFS path (lakefs://repo/branch/path or just repo/branch/path)

        Returns:
            Tuple of (repository, branch, file_path)
        """
        # Remove lakefs:// prefix if present
        if path.startswith('lakefs://'):
            path = path[9:]

        # Split into components: repo/branch/path
        parts = path.split('/', 2)
        if len(parts) < 2:
            raise ValueError(f"Invalid LakeFS path: {path}. Expected format: lakefs://repo/branch/path")

        repository = parts[0]
        branch = parts[1]
        file_path = parts[2] if len(parts) > 2 else ""

        return repository, branch, file_path

    def _get_lakefs_reader(self, path: str):
        """
        Get a LakeFS object reader for the given path.

        Args:
            path: LakeFS path

        Returns:
            LakeFSIOWrapper wrapping the LakeFS ObjectReader
        """
        repository, branch, file_path = self._parse_path(path)

        # Get repository and branch
        repo = lakefs.repository(repository, client=self.lakefs_manager.client)
        lakefs_branch = repo.branch(branch)

        # Get object reader and wrap it
        object_reader = lakefs_branch.object(file_path).reader()
        return LakeFSIOWrapper(object_reader)

    def ls(self, path: str, detail: bool = True, **kwargs) -> list:
        """
        List files in a LakeFS path.

        Args:
            path: LakeFS path (lakefs://repo/branch/path)
            detail: If True, return detailed info; if False, return just paths
            **kwargs: Additional arguments

        Returns:
            List of file info dictionaries (if detail=True) or paths (if detail=False)
        """
        repository, branch, prefix = self._parse_path(path)

        # Get repository and branch
        repo = lakefs.repository(repository, client=self.lakefs_manager.client)
        lakefs_branch = repo.branch(branch)

        # List objects with the given prefix
        # Ensure prefix ends with / if it's a directory
        if prefix and not prefix.endswith('/'):
            prefix = prefix + '/'

        objects = list(lakefs_branch.objects(prefix=prefix))

        if detail:
            # Return detailed file info
            result = []
            for obj in objects:
                info = {
                    'name': f"lakefs://{repository}/{branch}/{obj.path}",
                    'size': obj.size_bytes if hasattr(obj, 'size_bytes') else 0,
                    'type': 'file',
                }
                result.append(info)
            return result
        else:
            # Return just paths
            return [f"lakefs://{repository}/{branch}/{obj.path}" for obj in objects]

    def glob(self, path: str, **kwargs) -> list:
        """
        Find files by glob pattern.

        Args:
            path: Glob pattern (e.g., lakefs://repo/branch/path/*.parquet)
            **kwargs: Additional arguments (including detail=True/False)

        Returns:
            List of matching file paths or dict of {path: info} if detail=True
        """
        import fnmatch

        # Extract detail flag from kwargs
        detail = kwargs.pop('detail', False)

        # Parse the path to get base directory
        if '*' in path or '?' in path or '[' in path:
            # Extract the base path before the glob pattern
            parts = path.split('/')
            base_parts = []
            pattern_parts = []
            found_pattern = False

            for part in parts:
                if '*' in part or '?' in part or '[' in part:
                    found_pattern = True
                if found_pattern:
                    pattern_parts.append(part)
                else:
                    base_parts.append(part)

            base_path = '/'.join(base_parts)
            pattern = '/'.join(pattern_parts)

            # List all files in base path
            all_files = self.ls(base_path, detail=detail, **kwargs)

            # Filter by pattern
            if detail:
                # all_files is list of dicts with 'name' key
                matched = {}
                for file_info in all_files:
                    file_path = file_info['name']
                    # Get relative path from base
                    if file_path.startswith(base_path):
                        rel_path = file_path[len(base_path):].lstrip('/')
                        if fnmatch.fnmatch(rel_path, pattern):
                            matched[file_path] = file_info
                return matched
            else:
                # all_files is list of paths
                matched = []
                for file_path in all_files:
                    # Get relative path from base
                    if file_path.startswith(base_path):
                        rel_path = file_path[len(base_path):].lstrip('/')
                        if fnmatch.fnmatch(rel_path, pattern):
                            matched.append(file_path)
                return matched
        else:
            # No glob pattern, just return the path if it exists
            if self.exists(path):
                if detail:
                    info = self.info(path)
                    return {path: info}
                else:
                    return [path]
            return {} if detail else []

    def info(self, path: str, **kwargs) -> Dict[str, Any]:
        """
        Get info about a file in LakeFS.

        Args:
            path: LakeFS path
            **kwargs: Additional arguments

        Returns:
            Dictionary with file info
        """
        repository, branch, file_path = self._parse_path(path)

        # Get repository and branch
        repo = lakefs.repository(repository, client=self.lakefs_manager.client)
        lakefs_branch = repo.branch(branch)

        # Get object info
        obj = lakefs_branch.object(file_path)

        return {
            'name': path,
            'size': obj.size_bytes if hasattr(obj, 'size_bytes') else 0,
            'type': 'file',
        }

    def open(self, path: str, mode: str = 'rb', **kwargs):
        """
        Open a file from LakeFS.

        Args:
            path: LakeFS path
            mode: File mode (only 'rb' supported)
            **kwargs: Additional arguments

        Returns:
            LakeFSFile instance
        """
        if mode != 'rb':
            raise ValueError(f"Only 'rb' mode is supported, got: {mode}")

        return LakeFSFile(self, path, mode, **kwargs)

    def exists(self, path: str, **kwargs) -> bool:
        """
        Check if a file exists in LakeFS.

        Args:
            path: LakeFS path
            **kwargs: Additional arguments

        Returns:
            True if file exists, False otherwise
        """
        try:
            self.info(path, **kwargs)
            return True
        except Exception:
            return False

    def isfile(self, path: str) -> bool:
        """
        Check if path is a file (not a directory).

        Args:
            path: LakeFS path

        Returns:
            True if path is a file, False otherwise
        """
        try:
            info = self.info(path)
            return info.get('type') == 'file'
        except Exception:
            return False

    def isdir(self, path: str) -> bool:
        """
        Check if path is a directory.

        Args:
            path: LakeFS path

        Returns:
            True if path is a directory, False otherwise
        """
        # In LakeFS, directories are implicit - they don't exist as objects
        # We consider a path a directory if it has files under it
        try:
            files = self.ls(path, detail=False)
            return len(files) > 0
        except Exception:
            return False

    def cat_file(self, path: str, start: Optional[int] = None, end: Optional[int] = None, **kwargs) -> bytes:
        """
        Get the content of a file.

        Args:
            path: LakeFS path
            start: Start byte position (optional)
            end: End byte position (optional)
            **kwargs: Additional arguments

        Returns:
            File content as bytes
        """
        reader = self._get_lakefs_reader(path)

        if start is not None:
            reader.seek(start)

        if end is not None and start is not None:
            size = end - start
            return reader.read(size)
        else:
            return reader.read()


def register_lakefs_filesystem():
    """
    Register the LakeFS filesystem with fsspec.

    After calling this function, you can use lakefs:// URLs with any
    fsspec-compatible tool, including HuggingFace datasets.

    This will override any existing lakefs:// registration (e.g., from lakefs_spec package)
    to use our custom implementation that loads credentials from Vault.

    Example:
        >>> from robot_common.utils.lakefs_utils import register_lakefs_filesystem
        >>> register_lakefs_filesystem()
        >>>
        >>> # Now you can use lakefs:// URLs
        >>> from datasets import load_dataset
        >>> dataset = load_dataset(
        ...     "parquet",
        ...     data_files="lakefs://repo/branch/path/data/*/*.parquet",
        ...     split="train",
        ...     streaming=True
        ... )
    """
    import fsspec

    # Always register/override to ensure we use our implementation with Vault credentials
    # This overrides the lakefs_spec package if it's installed
    fsspec.register_implementation('lakefs', LakeFSFileSystem, clobber=True)
    logging.info("Registered custom LakeFS filesystem with fsspec (using Vault credentials)")