"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-08 12:22:59
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-08 12:34:02
FilePath: /rndcode/projects/robot_data_collection/umi/utils/env_loader.py
Description: load environment variables from .env file

"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict
from dotenv import load_dotenv


def load_environment(
    env_file: Optional[str] = None, override: bool = False
) -> Dict[str, str]:
    """
    Load environment variables from a .env file.

    Args:
        env_file: Path to the .env file. If None, searches for .env in project root.
        override: Whether to override existing environment variables.

    Returns:
        Dict of loaded environment variables.
    """
    if env_file is None:
        # Search for .env file in common locations
        current_dir = Path.cwd()
        search_paths = [
            current_dir / ".env",
            current_dir.parent / ".env",
            current_dir.parent.parent / ".env",
            Path(__file__).parent.parent / ".env",  # umi directory
            Path(__file__).parent.parent.parent
            / ".env",  # robot_data_collection directory
            Path(__file__).parent.parent.parent.parent / ".env",  # projects directory
        ]

        for path in search_paths:
            if path.exists():
                env_file = str(path)
                logging.info(f"Found .env file at: {env_file}")
                break
        else:
            logging.info("No .env file found, using system environment variables only.")
            return dict(os.environ)

    # Load the .env file
    if env_file and Path(env_file).exists():
        load_dotenv(dotenv_path=env_file, override=override)
        logging.info(f"Loaded environment variables from: {env_file}")
    else:
        logging.warning(f"Environment file not found: {env_file}")

    return dict(os.environ)


def get_lakefs_config() -> Dict[str, Optional[str]]:
    """
    Get LakeFS configuration from environment variables.

    Returns:
        Dictionary with LakeFS configuration including Vault settings.
    """
    return {
        "access_key_id": os.getenv("LAKEFS_ACCESS_KEY_ID"),
        "secret_access_key": os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
        "endpoint_url": os.getenv("LAKEFS_ENDPOINT_URL"),
        "vault_addr": os.getenv("VAULT_ADDR"),
        "vault_mount": os.getenv("LAKEFS_VAULT_MOUNT", "kv"),
        "vault_path": os.getenv("LAKEFS_VAULT_PATH", "lakefs"),
        "vault_token": os.getenv("VAULT_TOKEN"),
    }


def get_vault_config() -> Dict[str, Optional[str]]:
    """
    Get Vault configuration from environment variables.

    Returns:
        Dictionary with Vault authentication configuration (token-based only).
    """
    return {
        "vault_addr": os.getenv("VAULT_ADDR"),
        "token": os.getenv("VAULT_TOKEN"),
    }


def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Get an environment variable value with optional default.

    Args:
        key: Environment variable name.
        default: Default value if variable is not set.

    Returns:
        Environment variable value or default.
    """
    return os.getenv(key, default)


def require_env(key: str) -> str:
    """
    Get a required environment variable value.

    Args:
        key: Environment variable name.

    Returns:
        Environment variable value.

    Raises:
        ValueError: If the environment variable is not set.
    """
    value = os.getenv(key)
    if value is None:
        raise ValueError(f"Required environment variable '{key}' is not set.")
    return value
