"""
LakeFS utilities for dataset management and resume functionality.

Author: Assistant
Date: 2025-01-XX
Description: Centralized LakeFS functionality for dataset management, including
path parsing, branch management, file upload/download, and resume capabilities.
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import json
import subprocess
import lakefs
from lakefs.client import Client

# Module-level cache for Vault login state
_VAULT_LOGIN_DONE = True
# Module-level singleton for LakeFSManager
_LAKEFS_MANAGER_INSTANCE = None


class LakeFSManager:
    """Manager class for LakeFS operations."""
    
    def __init__(self):
        """
        Initialize LakeFS manager.
        
        Credentials are loaded in the following order:
        1. Environment variables (preferred for non-Vault setups):
           - LAKEFS_ACCESS_KEY_ID: LakeFS access key
           - LAKEFS_SECRET_ACCESS_KEY: LakeFS secret key
           - LAKEFS_ENDPOINT_URL: LakeFS endpoint URL
        2. Vault via OIDC login (fallback):
           - VAULT_ADDR: Vault server address
           - LAKEFS_VAULT_MOUNT: KV mount name (default: "kv")
           - LAKEFS_VAULT_PATH: KV path under the mount (default: "lakefs")
        """
        # First try to load credentials from environment variables
        creds = self._load_lakefs_credentials_from_env()
        
        # If not available, fall back to Vault
        if not creds:
            logging.debug("LakeFS credentials not found in environment variables, trying Vault...")
            creds = self._load_lakefs_credentials_from_vault()
        
        if not creds:
            raise ValueError(
                "Failed to load LakeFS credentials. "
                "Please either set environment variables (LAKEFS_ACCESS_KEY_ID, LAKEFS_SECRET_ACCESS_KEY, LAKEFS_ENDPOINT_URL) "
                "or ensure VAULT_ADDR is set and you are authenticated with Vault."
            )
        
        self.access_key = creds.get("access_key_id")
        self.secret_key = creds.get("secret_access_key")
        self.endpoint_url = creds.get("endpoint_url")
        
        if not all([self.access_key, self.secret_key, self.endpoint_url]):
            raise ValueError(
                "Incomplete LakeFS credentials. "
                "Please ensure access_key_id, secret_access_key, and endpoint_url are all set."
            )
        
        self._client = None
    
    @staticmethod
    def _load_lakefs_credentials_from_env() -> Optional[Dict[str, str]]:
        """
        Load LakeFS credentials from environment variables.
        
        Environment variables:
        - LAKEFS_ACCESS_KEY_ID: LakeFS access key
        - LAKEFS_SECRET_ACCESS_KEY: LakeFS secret key  
        - LAKEFS_ENDPOINT_URL: LakeFS endpoint URL
        
        Returns:
            Dictionary with credentials if all are set, None otherwise
        """
        access_key = os.getenv("LAKEFS_ACCESS_KEY_ID")
        secret_key = os.getenv("LAKEFS_SECRET_ACCESS_KEY")
        endpoint_url = os.getenv("LAKEFS_ENDPOINT_URL")

        print(f"access_key: {access_key}")
        print(f"secret_key: {secret_key}")
        print(f"endpoint_url: {endpoint_url}")
        
        if all([access_key, secret_key, endpoint_url]):
            logging.info("Loaded LakeFS credentials from environment variables")
            return {
                "access_key_id": access_key,
                "secret_access_key": secret_key,
                "endpoint_url": endpoint_url,
            }
        
        # Log which variables are missing for debugging
        missing = []
        if not access_key:
            missing.append("LAKEFS_ACCESS_KEY_ID")
        if not secret_key:
            missing.append("LAKEFS_SECRET_ACCESS_KEY")
        if not endpoint_url:
            missing.append("LAKEFS_ENDPOINT_URL")
        
        if missing:
            logging.debug(f"Missing LakeFS environment variables: {', '.join(missing)}")
        
        return None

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
            LakeFSManager._ensure_vault_cli_login(vault_addr, force_login=force_login)
            # Prefer modern CLI syntax with -mount
            try:
                raw = subprocess.check_output([
                    "vault", "kv", "get", "-mount", mount, "-format=json", path
                ], stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                # Fallback to legacy form: vault kv get -format=json secret/robot/lakefs
                raw = subprocess.check_output([
                    "vault", "kv", "get", "-format=json", f"{mount}/{path}"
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
            client = hvac.Client()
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
    def _ensure_vault_cli_login(vault_addr: str, force_login: bool = False) -> None:
        """
        Ensure the Vault CLI is authenticated. When force_login is True,
        always perform an OIDC login before access.
        This may prompt the user interactively depending on environment. 
        """
        env = os.environ.copy()
        env.setdefault("VAULT_ADDR", vault_addr)

        if not force_login:
            # Quick check: token lookup
            try:
                subprocess.check_output(["vault", "token", "lookup", "-format=json"], env=env, stderr=subprocess.STDOUT)
                return
            except Exception:
                pass

        # Perform interactive OIDC login every time when forced, or if lookup failed
        try:
            subprocess.check_call(["vault", "login", "-method=oidc"], env=env)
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
        print(f"DBG: parse_lakefs_path - input: '{lakefs_path}'")
        
        if not lakefs_path.startswith('lakefs://'):
            raise ValueError(f"Invalid LakeFS path format: {lakefs_path}")
        
        # Remove lakefs:// prefix
        path_part = lakefs_path[9:]  # len('lakefs://') = 9
        print(f"DBG: parse_lakefs_path - after removing prefix: '{path_part}'")
        
        # Split into components
        parts = path_part.split('/', 2)
        print(f"DBG: parse_lakefs_path - split parts: {parts}")
        
        if len(parts) < 2:
            raise ValueError(f"LakeFS path must include repository and branch: {lakefs_path}")
        
        repository = parts[0]
        branch = parts[1]
        remote_path = parts[2] if len(parts) > 2 else ""
        
        print(f"DBG: parse_lakefs_path - repository: '{repository}', branch: '{branch}', remote_path: '{remote_path}'")
        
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
        print(f"DBG: get_or_create_branch - repository: {repository}, branch: {branch}, source_reference: {source_reference}, create_branch: {create_branch}")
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
            print(f"DBG: Connecting to LakeFS repository: {repository}")
            repo = lakefs.repository(repository, client=self.client)
            print(f"DBG: Getting branch: {branch}")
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
                print(f"DBG: Listing objects with prefix: {full_prefix}")
                objects = list(lakefs_branch.objects(prefix=full_prefix))
                print(f"DBG: Found {len(objects)} objects")
                for obj in objects:
                    print(f"DBG: Object path: {obj.path}")
                
                if objects:
                    filter_msg = f" (filtered by '{filter_prefix}')" if filter_prefix else ""
                    logging.info(f"Found {len(objects)} existing files in LakeFS{filter_msg}, downloading...")
                    
                    downloaded_count = 0
                    for obj in objects:
                        # Get relative path by removing the original prefix (not the filtered one)
                        rel_path = obj.path[len(prefix):] if prefix else obj.path
                        local_file_path = local_root / rel_path
                        print(f"DBG: Downloading {obj.path} -> {local_file_path}")
                        
                        # Create directory if needed
                        local_file_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        # Download file
                        try:
                            with open(local_file_path, 'wb') as f:
                                content = lakefs_branch.object(obj.path).reader()
                                f.write(content.read())
                            
                            print(f"DBG: Successfully downloaded: {obj.path} -> {local_file_path}")
                            logging.debug(f"Downloaded: {obj.path} -> {local_file_path}")
                            downloaded_count += 1
                        except Exception as e:
                            print(f"DBG: Failed to download {obj.path}: {e}")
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
                        # Note: lakefs API requires full file content in memory
                        # Since uploads are serial (one episode at a time), memory peak
                        # is only related to the largest file in the current episode being uploaded.
                        # Memory will be released after each file upload completes.
                        with open(file_path, 'rb') as f:
                            file_content = f.read()
                            lakefs_branch.object(full_remote_path).upload(file_content)
                            # Explicitly delete reference to help GC release memory immediately
                            del file_content
                        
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
        print(f"DBG: LakeFSManager.setup_resume - repository: {repository}, branch: {branch}, remote_path: {remote_path}")
        print(f"DBG: LakeFSManager.setup_resume - local_root: {local_root}, filter_prefix: {filter_prefix}")
        downloaded_count = self.download_files(repository, branch, remote_path, local_root, filter_prefix)
        print(f"DBG: Downloaded {downloaded_count} files")
        
        # Create necessary directory structure for datasets library
        if meta_only:
            # Create empty data directory structure so datasets library doesn't complain
            data_dir = local_root / "data"
            data_dir.mkdir(exist_ok=True)
            print(f"DBG: Created empty data directory: {data_dir}")
            
            # Create a dummy chunk directory to satisfy datasets library structure expectations
            chunk_dir = data_dir / "chunk-000"
            chunk_dir.mkdir(exist_ok=True)
            print(f"DBG: Created chunk directory: {chunk_dir}")
            
            # Download the first parquet file to satisfy datasets library
            # We specifically target chunk-000/episode_000000.parquet to make the directory non-empty
            print(f"DBG: Downloading first episode parquet file to satisfy datasets library...")
            if remote_path:
                first_episode_prefix = f"{remote_path.rstrip('/')}/data/chunk-000/episode_000000.parquet"
            else:
                first_episode_prefix = "data/chunk-000/episode_000000.parquet"
            minimal_data_count = self.download_files(repository, branch, "", local_root, first_episode_prefix, max_files=1)
            print(f"DBG: Downloaded {minimal_data_count} data files for datasets library compatibility")
            
            # The file gets downloaded with the full remote path structure, but we need it in the local data/ directory
            # Move the file to the correct location for datasets library
            downloaded_file_path = local_root / first_episode_prefix
            target_file_path = local_root / "data" / "chunk-000" / "episode_000000.parquet"
            
            if downloaded_file_path.exists() and downloaded_file_path != target_file_path:
                import shutil
                print(f"DBG: Moving parquet file from {downloaded_file_path} to {target_file_path}")
                target_file_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(downloaded_file_path), str(target_file_path))
                print(f"DBG: Successfully moved parquet file to correct location")
        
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