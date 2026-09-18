import os
import re
import tempfile
from pathlib import Path
from loguru import logger
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import hvac
import lakefs
from lakefs.client import Client
from rclone_python import rclone

from robot_data_collection.umi.utils.env_loader import (
    load_environment,
    get_lakefs_config,
)
from robot_data_collection.umi.utils.singleton import singleton


@singleton
class LakeFSDatasetManager:
    """
    Manages low-level LakeFS operations. This class is a singleton to ensure
    only one client exists per session.
    """

    def __init__(
        self,
        access_id: Optional[str] = None,
        secret_key: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ):
        """
        Initializes the LakeFSAssetManager, loading credentials from Vault or environment variables.
        Since this class is a singleton, this __init__ method will only be called once per application run.
        """
        # Load environment variables from .env file if present
        load_environment()

        # Try to load credentials from Vault first
        creds = self._load_lakefs_credentials_from_vault()
        if creds:
            self.access_id = creds.get("access_key_id")
            self.secret_key = creds.get("secret_access_key")
            self.endpoint_url = creds.get("endpoint_url")
        else:
            # Fall back to environment variables or provided parameters
            config = get_lakefs_config()
            self.access_id = access_id or config["access_key_id"]
            self.secret_key = secret_key or config["secret_access_key"]
            self.endpoint_url = endpoint_url or config["endpoint_url"]

        if not all([self.access_id, self.secret_key, self.endpoint_url]):
            raise ValueError(
                "LakeFS credentials not found. Please set credentials via environment variables or Vault."
            )
        self._client: Optional[Client] = None
        self._rclone_config: Optional[str] = None
        logger.info("LakeFSAssetManager singleton instance created.")

    @classmethod
    def _load_lakefs_credentials_from_vault(cls) -> Optional[Dict[str, str]]:
        """
        Loads LakeFS credentials from Vault using hvac Python library.
        Only supports token-based authentication via VAULT_TOKEN environment variable.
        """
        config = get_lakefs_config()
        vault_addr = config.get("vault_addr")
        vault_token = config.get("vault_token")

        if not vault_addr:
            logger.debug("VAULT_ADDR not set; skipping Vault lookup.")
            return None

        if not vault_token:
            logger.debug("VAULT_TOKEN not set; skipping Vault lookup.")
            return None

        mount = config.get("vault_mount", "kv")
        path = config.get("vault_path", "lakefs")

        try:
            # Initialize Vault client with token authentication
            client = hvac.Client(url=vault_addr, token=vault_token)

            # Verify token is valid
            if not client.is_authenticated():
                logger.warning("Vault token is invalid or expired.")
                return None

            logger.info("Vault token authentication successful")

            # Read secrets from KV v2 (default) or KV v1
            try:
                # Try KV v2 first (most common)
                secret = client.secrets.kv.v2.read_secret_version(
                    path=path, mount_point=mount
                )
                data = secret["data"]["data"]
            except Exception:
                # Fallback to KV v1
                secret = client.secrets.kv.v1.read_secret(path=path, mount_point=mount)
                data = secret["data"]

            return {
                "access_key_id": data.get("access_key_id"),
                "secret_access_key": data.get("secret_access_key"),
                "endpoint_url": data.get("s3_endpoint"),
            }
        except hvac.exceptions.Forbidden as e:
            logger.warning(f"Vault access forbidden: {e}. Check token permissions.")
            return None
        except hvac.exceptions.InvalidPath:
            logger.warning(f"Vault path not found: {mount}/{path}")
            return None
        except Exception as e:
            logger.warning(f"Vault retrieval failed: {e}")
            return None

    @property
    def lakefs_client(self) -> Client:
        """Gets or creates the lakeFS Client object."""
        if self._client is None:
            self._client = Client(
                username=self.access_id,
                password=self.secret_key,
                host=self.endpoint_url,
            )
        return self._client

    def _get_rclone_config(self) -> str:
        """
        Creates or returns an rclone config file for LakeFS S3 access.

        Returns:
            Path to the rclone config file
        """
        if self._rclone_config is not None:
            return self._rclone_config

        # Create a temporary rclone config file
        config_fd, config_path = tempfile.mkstemp(
            suffix=".conf", prefix="rclone_lakefs_"
        )
        os.close(config_fd)

        # Parse endpoint URL to get just the host (remove http:// or https://)
        endpoint = self.endpoint_url

        # Write rclone config for LakeFS S3
        config_content = f"""[lakefs]
type = s3
provider = Other
env_auth = false
no_check_bucket = true
acl = private
access_key_id = {self.access_id}
secret_access_key = {self.secret_key}
endpoint = {endpoint}
"""

        with open(config_path, "w") as f:
            f.write(config_content)

        self._rclone_config = config_path
        logger.debug(f"Created rclone config at: {config_path}")
        return config_path

    def _lakefs_path_to_s3(self, lakefs_path: str) -> str:
        """
        Converts a lakefs:// path to an S3 path for rclone.

        Args:
            lakefs_path: Path in format lakefs://repository/branch/path

        Returns:
            S3 path in format lakefs:repository/branch/path
        """
        repository, branch, remote_path = self.parse_lakefs_path(lakefs_path)
        # S3 path format for rclone: remote:bucket/path
        # For LakeFS: lakefs:repository/branch/path
        s3_path = f"lakefs:{repository}/{branch}"
        if remote_path:
            s3_path += f"/{remote_path}"
        return s3_path

    @staticmethod
    def is_lakefs_path(path: Any) -> bool:
        """Checks if a path is a LakeFS path."""
        return isinstance(path, str) and path.startswith("lakefs://")

    @staticmethod
    def parse_lakefs_path(lakefs_path: str) -> Tuple[str, str, str]:
        """Parses a LakeFS path into repository, branch, and path components."""
        if not LakeFSDatasetManager.is_lakefs_path(lakefs_path):
            raise ValueError(f"Invalid LakeFS path format: {lakefs_path}")
        path_part = lakefs_path[len("lakefs://") :]
        parts = path_part.split("/", 2)
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"LakeFS path must include repository and branch: {lakefs_path}"
            )
        repository, branch = parts[0], parts[1]
        remote_path = parts[2] if len(parts) > 2 else ""
        return repository, branch, remote_path

    @staticmethod
    def sanitize_branch_name(name: str) -> str:
        """Sanitizes a string to be a valid LakeFS branch name."""
        sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        if sanitized.startswith("-"):
            sanitized = "b_" + sanitized[1:]
        return sanitized or "default_branch"

    def sync_directory(
        self,
        remote_path: str,
        local_path: Path,
        *,
        repository: str | None = None,
        branch: str | None = None,
        show_progress: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Downloads all files under a remote path prefix to a local directory using rclone sync.

        Args:
            remote_path: remove path in lakefs (either full lakefs:// URI or relative path)
            local_path: Local directory to sync to
            repository: LakeFS repository name (if not included in remote_path)
            branch: LakeFS branch name (if not included in remote_path)
            show_progress: Whether to show progress bar (default: True)

        Returns:
            0 on success (rclone return code)
        """
        local_path.mkdir(parents=True, exist_ok=True)

        # Build the LakeFS path
        if self.is_lakefs_path(remote_path):
            lakefs_path = remote_path
        elif repository is not None and branch is not None:
            lakefs_path = f"lakefs://{repository}/{branch}/{remote_path.strip('/')}"
        else:
            raise ValueError(
                "Either provide full lakefs_path or both repository and branch."
            )

        # Convert to S3 path for rclone
        s3_path = self._lakefs_path_to_s3(lakefs_path)

        logger.info(f"Syncing from {lakefs_path} to {local_path} using rclone...")

        # Get rclone config path
        config_path = self._get_rclone_config()

        # Build rclone sync command flags
        flags = [
            f"--config={config_path}",
        ]

        if verbose:
            flags.extend(["-v", "-v"])  # Double verbose for detailed output

        try:
            # Use rclone sync: src_path -> dest_path
            # Note: show_progress parameter uses rclone's built-in progress
            rclone.sync(
                src_path=s3_path,
                dest_path=str(local_path),
                show_progress=show_progress,
                args=flags,
            )

            logger.info(f"✓ Sync complete: {lakefs_path} -> {local_path}")
            return 0

        except Exception as e:
            logger.error(f"Error syncing from LakeFS: {e}")
            raise

    def list_prefixes(self, repository: str, branch: str, prefix: str) -> List[str]:
        """Lists the unique 'subdirectories' directly under a given prefix."""
        prefix = prefix.rstrip("/") + "/" if prefix else ""
        try:
            repo = lakefs.repository(repository, client=self.lakefs_client)
            branch_obj = repo.branch(branch)

            sub_dirs = set()
            for obj in branch_obj.objects(
                prefix=prefix, max_amount=10000, delimiter="/"
            ):
                if obj.path.endswith("/"):
                    dir_name = obj.path[len(prefix) :].strip("/")
                    if dir_name:
                        sub_dirs.add(dir_name)
            return sorted(list(sub_dirs))
        except Exception as e:
            logger.error(f"Failed to list prefixes under '{prefix}': {e}")
            return []

    def upload_directory(
        self,
        local_path: str,
        remote_path: str,
        commit_message: str = None,
        *,
        repository: str | None = None,
        branch: str | None = None,
        show_progress: bool = True,
        verbose: bool = False,
    ) -> None:
        """Uploads a directory to lakeFS.

        Args:
            local_path (str): The local path to the directory.
            remote_path (str): The remote path in lakefs (either full lakefs:// URI or relative path).
            commit_message (str): Optional commit message (not used in this implementation).
            repository: LakeFS repository name (if not included in remote_path).
            branch: LakeFS branch name (if not included in remote_path).
            show_progress: Whether to show progress bar (default: True).
            verbose: Whether to show verbose output (default: False).
        """
        local_path_obj = Path(local_path)
        if not local_path_obj.exists() or not local_path_obj.is_dir():
            raise FileNotFoundError(f"Local directory does not exist: {local_path}")

        # Build the LakeFS path
        if self.is_lakefs_path(remote_path):
            lakefs_path = remote_path
        elif repository is not None and branch is not None:
            lakefs_path = f"lakefs://{repository}/{branch}/{remote_path.strip('/')}"
        else:
            raise ValueError(
                "Either provide full lakefs_path or both repository and branch."
            )

        # Convert to S3 path for rclone
        s3_path = self._lakefs_path_to_s3(lakefs_path)

        logger.info(f"Uploading from {local_path} to {lakefs_path} using rclone...")

        # Get rclone config path
        config_path = self._get_rclone_config()

        # Build rclone sync command flags
        flags = [
            f"--config={config_path}",
        ]

        if verbose:
            flags.extend(["-v", "-v"])  # Double verbose for detailed output

        try:
            # Use rclone sync: src_path (local) -> dest_path (remote)
            rclone.sync(
                src_path=str(local_path_obj),
                dest_path=s3_path,
                show_progress=show_progress,
                args=flags,
            )

            logger.info(f"✓ Upload complete: {local_path} -> {lakefs_path}")

        except Exception as e:
            logger.error(f"Error uploading to LakeFS: {e}")
            raise


@dataclass
class DatasetManagerCfg:
    """
    Configuration for the DatasetManager.

    Attributes:
        dataset_root (str): The root URI for datasets, can be a lakeFS URI (e.g., "lakefs://repo/branch/") or a local path.
        lakefs_cache_path (str): Local path to cache downloaded datasets from lakeFS.
    """

    dataset_root: str = field(default="lakefs://cn-dataset/xarm_umi/")
    lakefs_cache_path: str = field(
        default=str(Path.home() / ".cache" / "lakefs" / "datasets")
    )


@singleton
class DatasetManager:
    """Manage dataset, handling local caching and remote downloads from lakefs."""

    def __init__(self, cfg: DatasetManagerCfg):
        """Initializes the AssetManager with a configuration."""
        if cfg is None:
            self.cfg: DatasetManagerCfg = DatasetManagerCfg()
        else:
            self.cfg: DatasetManagerCfg = cfg
        self.is_remote = LakeFSDatasetManager.is_lakefs_path(self.cfg.dataset_root)

        self.local_asset_root: Path
        if self.is_remote:
            self.local_asset_root = Path(self.cfg.lakefs_cache_path)
        else:
            self.local_asset_root = Path(self.cfg.dataset_root).expanduser().resolve()

    def _prepare_dataset(self, dataset_path: str) -> Path:
        """Prepares the dataset by downloading it if it's a lakeFS path, or verifying local existence.

        Args:
            dataset_path (str): The dataset path, either a lakeFS URI or a local path.
        """
        ret_path = self.local_asset_root / dataset_path
        if self.is_remote:
            # Download the dataset from lakeFS
            lakefs_url: str = (
                self.cfg.dataset_root.rstrip("/") + "/" + dataset_path.lstrip("/")
            )
            LakeFSDatasetManager().sync_directory(
                remote_path=lakefs_url,
                local_path=ret_path,
                show_progress=True,
            )
        else:
            # Verify local path exists
            if not ret_path.exists():
                raise FileNotFoundError(
                    f"Local dataset path does not exist: {ret_path}"
                )

        return ret_path

    def list_directories(self, dir_path: str) -> list[str]:
        """Lists directories under the given prefix in the asset root.

        Args:
            dir (str): The directory path to list directories from.

        Returns:
            list[str]: A list of directory paths.
        """
        full_path = self._prepare_dataset(dir_path)
        if not full_path.exists() or not full_path.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {full_path}")

        return [p.name for p in full_path.iterdir() if p.is_dir()]

    def get_dataset(self, dataset_path: str) -> Path:
        """Gets the local path to the specified dataset, downloading it if necessary.

        Args:
            dataset_path (str): The dataset path, either a lakeFS URI or a local path.

        Returns:
            Path: The local path to the dataset.
        """
        full_path = self._prepare_dataset(dataset_path)

        return full_path

    def upload_dataset(
        self,
        local_path: str,
        remote_path: str = None,
        show_progress: bool = True,
        verbose: bool = False,
    ) -> str:
        """Uploads a dataset to lakeFS.

        Args:
            local_path (str): The local path to the dataset directory (can be absolute or relative to local_asset_root).
            remote_path (str): The remote path in lakeFS (relative to dataset_root). If None, uses the same name as local_path.
            show_progress (bool): Whether to show upload progress bar.
            verbose (bool): Whether to show verbose output.

        Returns:
            str: The full lakeFS path where the dataset was uploaded.
        """
        # Resolve local path
        local_path_obj = Path(local_path)
        if not local_path_obj.is_absolute():
            # Relative to local_asset_root
            local_path_obj = self.local_asset_root / local_path

        local_path_obj = local_path_obj.expanduser().resolve()

        if not local_path_obj.exists() or not local_path_obj.is_dir():
            raise FileNotFoundError(f"Local directory does not exist: {local_path_obj}")

        # Determine remote path
        if remote_path is None:
            remote_path = local_path_obj.name

        # Build full lakeFS path
        if not self.is_remote:
            raise ValueError(
                "Cannot upload dataset: dataset_root is not a lakeFS path. "
                f"Current dataset_root: {self.cfg.dataset_root}"
            )

        lakefs_url = self.cfg.dataset_root.rstrip("/") + "/" + remote_path.lstrip("/")

        # Upload the dataset to lakeFS
        LakeFSDatasetManager().upload_directory(
            local_path=str(local_path_obj),
            remote_path=lakefs_url,
            show_progress=show_progress,
            verbose=verbose,
        )

        logger.info(f"✓ Dataset uploaded successfully to {lakefs_url}")
        return lakefs_url
