from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import hvac
import redis
from .storage import S3Storage, S3StorageException
from .lakefs_storage import LakeFSStorage
from .tracing.config import UptraceConfig
from pathlib import Path


class Config(BaseSettings):
    """Configuration management for the data label backend"""

    model_config = SettingsConfigDict(
        env_file=f"{Path(__file__).parent.parent.parent}/.env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",  # Allow Uptrace and other extra environment variables
    )

    # Vault Configuration
    vault_url: str = Field(
        default="https://vault.tail44e147.ts.net:8200",
        alias="VAULT_URL",
        description="Vault server URL",
    )
    vault_token: Optional[str] = Field(
        default=None, alias="VAULT_TOKEN", description="Vault authentication token"
    )
    vault_secret_path: str = Field(
        default="kv/DatasetHub",
        alias="VAULT_SECRET_PATH",
        description="Vault secret path for application credentials",
    )

    # S3 Configuration (credentials from Vault only)
    s3_debug: bool = Field(
        default=False, alias="S3_DEBUG", description="Enable S3 debug mode"
    )

    # Backend URL Configuration
    backend_url: str = Field(
        default="http://localhost:8000",
        alias="BACKEND_URL",
        description="Backend server URL for API endpoints",
    )

    # Frontend URL Configuration
    frontend_url: str = Field(
        default="http://localhost:3000",
        alias="FRONTEND_URL",
        description="Frontend application URL for OAuth redirects",
    )

    # SSO/OIDC Configuration for Authentik
    sso_client_id: Optional[str] = Field(
        default=None,
        alias="SSO_CLIENT_ID",
        description="OAuth2/OIDC client ID for Authentik (can be set via env or fetched from Vault)",
    )
    sso_client_secret: Optional[str] = Field(
        default=None,
        alias="SSO_CLIENT_SECRET",
        description="OAuth2/OIDC client secret for Authentik (can be set via env or fetched from Vault)",
    )
    sso_issuer: str = Field(
        default="https://auth.astrabot.com/application/o/data-management/",
        alias="SSO_ISSUER",
        description="OIDC issuer URL",
    )
    sso_authorize_url: str = Field(
        default="https://auth.astrabot.com/application/o/authorize/",
        alias="SSO_AUTHORIZE_URL",
        description="OAuth2 authorization endpoint",
    )
    sso_token_url: str = Field(
        default="https://auth.astrabot.com/application/o/token/",
        alias="SSO_TOKEN_URL",
        description="OAuth2 token endpoint",
    )
    sso_userinfo_url: str = Field(
        default="https://auth.astrabot.com/application/o/userinfo/",
        alias="SSO_USERINFO_URL",
        description="OIDC userinfo endpoint",
    )
    sso_jwks_url: str = Field(
        default="https://auth.astrabot.com/application/o/data-management/jwks/",
        alias="SSO_JWKS_URL",
        description="OIDC JWKS endpoint",
    )

    # Redis Configuration
    redis_host: str = Field(
        default="localhost",
        alias="REDIS_HOST",
        description="Redis server hostname",
    )
    redis_port: int = Field(
        default=6379,
        alias="REDIS_PORT",
        description="Redis server port",
    )
    redis_password: Optional[str] = Field(
        default=None,
        alias="REDIS_PASSWORD",
        description="Redis password (can be set via env or fetched from Vault)",
    )
    redis_db: int = Field(
        default=0,
        alias="REDIS_DB",
        description="Redis database number",
    )
    redis_max_connections: int = Field(
        default=50,
        alias="REDIS_MAX_CONNECTIONS",
        description="Maximum Redis connections in pool",
    )

    @property
    def sso_redirect_uri(self) -> str:
        """Dynamically construct the redirect URI for backend OAuth callback"""
        return f"{self.backend_url}/api/v1/auth/sso/callback"

    def get_sso_credentials(self) -> dict[str, Optional[str]]:
        """Get SSO credentials from environment or Vault, with Vault taking precedence"""
        # First try to get from Vault
        vault_creds = self._fetch_credentials_from_vault()

        # Use Vault credentials if available, otherwise fall back to environment variables
        return {
            "client_id": (vault_creds.get("sso_client_id") if vault_creds else None)
            or self.sso_client_id,
            "client_secret": (
                vault_creds.get("sso_client_secret") if vault_creds else None
            )
            or self.sso_client_secret,
        }

    def _get_vault_client(self) -> Optional[hvac.Client]:
        """Create and authenticate a Vault client"""
        if not self.vault_token:
            return None

        try:
            client = hvac.Client(url=self.vault_url)
            client.token = self.vault_token

            if not client.is_authenticated():
                raise Exception("Failed to authenticate with Vault")

            return client
        except Exception as e:
            print(f"Warning: Could not connect to Vault: {e}")
            return None

    def _fetch_credentials_from_vault(self) -> Optional[dict[str, str]]:
        """Fetch S3, LakeFS, and SSO credentials from Vault"""
        client = self._get_vault_client()
        if not client:
            return None

        try:
            # Read secret from Vault KV v2 engine
            response = client.secrets.kv.v2.read_secret_version(
                path=self.vault_secret_path.replace("kv/", ""), mount_point="kv"
            )

            if not response or "data" not in response or "data" not in response["data"]:
                print("Warning: No data found in Vault secret")
                return None

            secret_data = response["data"]["data"]

            # Extract credentials from the Vault secret
            # bucket_name is used for both S3 bucket and LakeFS repository
            bucket_name = secret_data.get("bucket_name")

            return {
                # S3 credentials
                "s3_access_key": secret_data.get("access_key_id"),
                "s3_secret_key": secret_data.get("secret_access_key"),
                "s3_endpoint_url": secret_data.get("s3_endpoint"),
                "s3_bucket_name": bucket_name,
                # LakeFS uses same credentials and bucket_name as repository
                "lakefs_endpoint_url": secret_data.get("s3_endpoint"),
                "lakefs_access_key": secret_data.get("access_key_id"),
                "lakefs_secret_key": secret_data.get("secret_access_key"),
                "lakefs_repository_name": bucket_name,  # Same as S3 bucket
                # SSO/OAuth credentials (uppercase keys in Vault)
                "sso_client_id": secret_data.get("SSO_CLIENT_ID"),
                "sso_client_secret": secret_data.get("SSO_CLIENT_SECRET"),
                # Redis credentials
                "redis_password": secret_data.get("redis_password"),
                # JWT Secret Key
                "jwt_secret_key": secret_data.get("jwt_secret_key"),
                # Uptrace credentials
                "uptrace_dsn": secret_data.get("UPTRACE_DSN"),
            }

        except Exception as e:
            print(f"Warning: Could not fetch credentials from Vault: {e}")
            return None

    def get_s3_credentials(self) -> dict[str, Optional[str]]:
        """Get S3 credentials from Vault"""
        vault_creds = self._fetch_credentials_from_vault()
        if not vault_creds:
            raise ValueError(
                "Failed to fetch S3 credentials from Vault. "
                "Please ensure VAULT_TOKEN is set and the Vault secret exists at the configured path."
            )

        return {
            "access_key": vault_creds.get("s3_access_key"),
            "secret_key": vault_creds.get("s3_secret_key"),
            "region": vault_creds.get("s3_region"),
            "endpoint_url": vault_creds.get("s3_endpoint_url"),
            "bucket_name": vault_creds.get("s3_bucket_name"),
        }

    def create_s3_storage(self) -> S3Storage:
        """Create and return an S3Storage instance with current configuration"""
        try:
            # Get credentials from Vault
            credentials = self.get_s3_credentials()

            # Use bucket name from Vault if available, otherwise from config
            bucket_name = credentials.get("bucket_name")
            if not bucket_name:
                raise ValueError("S3_BUCKET_NAME is required in Vault secret")

            return S3Storage(
                bucket_name=bucket_name,
                access_key=credentials["access_key"],
                secret_key=credentials["secret_key"],
                endpoint_url=credentials["endpoint_url"],
            )
        except Exception as e:
            raise S3StorageException(f"Failed to create S3 storage: {str(e)}")

    def create_lakefs_storage(self) -> Optional[LakeFSStorage]:
        """Create and return a LakeFSStorage instance using credentials from Vault"""
        try:
            # Fetch credentials from Vault
            vault_creds = self._fetch_credentials_from_vault()
            if not vault_creds:
                print("Warning: Could not fetch LakeFS credentials from Vault")
                return None

            return LakeFSStorage(
                endpoint_url=vault_creds["lakefs_endpoint_url"],
                access_key_id=vault_creds["lakefs_access_key"],
                secret_access_key=vault_creds["lakefs_secret_key"],
                repository_name=vault_creds.get("lakefs_repository_name"),
            )
        except Exception as e:
            print(f"Warning: Failed to create LakeFS storage: {str(e)}")
            return None

    def get_redis_credentials(self) -> dict[str, Optional[str]]:
        """Get Redis credentials from environment or Vault, with Vault taking precedence"""
        # First try to get from Vault
        vault_creds = self._fetch_credentials_from_vault()

        # Use Vault credentials if available, otherwise fall back to environment variables
        return {
            "password": (vault_creds.get("redis_password") if vault_creds else None)
            or self.redis_password,
        }

    def create_redis_client(self) -> redis.Redis:
        """Create and return a Redis client with connection pooling"""
        try:
            # Get password from Vault or environment
            credentials = self.get_redis_credentials()

            # Create connection pool
            pool = redis.ConnectionPool(
                host=self.redis_host,
                port=self.redis_port,
                password=credentials.get("password"),
                db=self.redis_db,
                max_connections=self.redis_max_connections,
                decode_responses=True,  # Automatically decode bytes to strings
                socket_connect_timeout=5,
                socket_timeout=5,
            )

            # Create Redis client with the pool
            client = redis.Redis(connection_pool=pool)

            # Test connection
            client.ping()
            print(
                f"[REDIS] Successfully connected to Redis at {self.redis_host}:{self.redis_port}"
            )

            return client
        except Exception as e:
            print(f"Warning: Failed to create Redis client: {str(e)}")
            raise

    def get_jwt_secret_key(self) -> Optional[str]:
        """Get JWT secret key from Vault"""
        vault_creds = self._fetch_credentials_from_vault()
        if vault_creds:
            return vault_creds.get("jwt_secret_key")
        return None

    def get_uptrace_credentials(self) -> dict[str, Optional[str]]:
        """Get Uptrace credentials from Vault"""
        vault_creds = self._fetch_credentials_from_vault()
        if vault_creds:
            return {
                "uptrace_dsn": vault_creds.get("uptrace_dsn"),
            }
        return {
            "uptrace_dsn": None,
        }


# Global instances - initialized when first accessed
_config_instance: Optional[Config] = None
_storage_instance: Optional[S3Storage] = None
_lakefs_instance: Optional[LakeFSStorage] = None
_redis_instance: Optional[redis.Redis] = None
_uptrace_config_instance: Optional[UptraceConfig] = None


def get_config() -> Config:
    """
    Get the global Config instance, creating it if necessary.

    This function provides a singleton pattern for the configuration instance.
    """
    global _config_instance

    if _config_instance is None:
        _config_instance = Config()

    return _config_instance


def get_storage() -> S3Storage:
    """
    Get the global S3Storage instance, creating it if necessary.

    This function provides a singleton pattern for the storage instance,
    ensuring that S3 configuration is only validated once per application startup.
    """
    global _storage_instance

    if _storage_instance is None:
        config = get_config()
        _storage_instance = config.create_s3_storage()

    return _storage_instance


def get_lakefs_storage() -> Optional[LakeFSStorage]:
    """
    Get the global LakeFSStorage instance, creating it if necessary.

    Returns None if LakeFS is not configured.
    """
    global _lakefs_instance

    if _lakefs_instance is None:
        config = get_config()
        _lakefs_instance = config.create_lakefs_storage()

    return _lakefs_instance


def get_redis_client() -> redis.Redis:
    """
    Get the global Redis client instance, creating it if necessary.

    This function provides a singleton pattern for the Redis client,
    ensuring connection pooling is shared across the application.
    """
    global _redis_instance

    if _redis_instance is None:
        config = get_config()
        _redis_instance = config.create_redis_client()

    return _redis_instance


def get_uptrace_config() -> UptraceConfig:
    """
    Get the global UptraceConfig instance, creating it if necessary.

    This function provides a singleton pattern for the tracing configuration instance.
    The Uptrace DSN is fetched from Vault for security.
    """
    global _uptrace_config_instance

    if _uptrace_config_instance is None:
        # Get main config to fetch DSN from Vault
        config = get_config()
        uptrace_creds = config.get_uptrace_credentials()

        # Create UptraceConfig with DSN from Vault
        _uptrace_config_instance = UptraceConfig(
            uptrace_dsn=uptrace_creds.get("uptrace_dsn")
        )

    return _uptrace_config_instance


def reset_storage():
    """Reset the global storage instances - useful for testing"""
    global \
        _storage_instance, \
        _config_instance, \
        _lakefs_instance, \
        _redis_instance, \
        _uptrace_config_instance
    _storage_instance = None
    _config_instance = None
    _lakefs_instance = None
    _redis_instance = None
    _uptrace_config_instance = None
