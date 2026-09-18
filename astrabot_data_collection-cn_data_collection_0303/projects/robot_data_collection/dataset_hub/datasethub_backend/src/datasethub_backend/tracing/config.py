from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from enum import Enum


class LogLevel(str, Enum):
    """Log level enumeration for filtering"""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class DeploymentEnvironment(str, Enum):
    """Deployment environment enumeration"""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class UptraceConfig(BaseSettings):
    """Configuration for Uptrace OpenTelemetry integration"""

    model_config = SettingsConfigDict(
        env_file=f"{Path(__file__).parent.parent.parent.parent}/.env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",  # Allow other environment variables in the same .env file
    )

    # Uptrace DSN Configuration (fetched from Vault, not environment)
    uptrace_dsn: Optional[str] = Field(
        default=None,
        description="Uptrace Data Source Name (DSN) containing endpoint and auth token (from Vault)",
    )

    # Deployment Environment
    uptrace_deployment_environment: DeploymentEnvironment = Field(
        default=DeploymentEnvironment.DEVELOPMENT,
        alias="UPTRACE_DEPLOYMENT_ENVIRONMENT",
        description="Deployment environment (development, staging, production)",
    )

    # Enable/Disable Tracing
    uptrace_enabled: bool = Field(
        default=True,
        alias="UPTRACE_ENABLED",
        description="Enable or disable all tracing and logging to Uptrace",
    )

    # Trace Sampling Configuration
    uptrace_trace_sample_rate: float = Field(
        default=1.0,
        alias="UPTRACE_TRACE_SAMPLE_RATE",
        description="Trace sampling rate (0.0 to 1.0, where 1.0 = 100% of traces)",
    )

    # Log Filtering Configuration
    uptrace_log_level_filter: LogLevel = Field(
        default=LogLevel.WARNING,
        alias="UPTRACE_LOG_LEVEL_FILTER",
        description="Minimum log level to export to Uptrace",
    )

    # OTLP Export Configuration
    uptrace_export_timeout_seconds: int = Field(
        default=30,
        alias="UPTRACE_EXPORT_TIMEOUT_SECONDS",
        description="OTLP export timeout in seconds",
    )

    uptrace_export_max_batch_size: int = Field(
        default=512,
        alias="UPTRACE_EXPORT_MAX_BATCH_SIZE",
        description="Maximum number of spans/logs per batch export",
    )

    # Service Identification
    uptrace_service_name: str = Field(
        default="datasethub-backend",
        alias="UPTRACE_SERVICE_NAME",
        description="Service name to identify this application in traces",
    )

    @field_validator("uptrace_trace_sample_rate")
    @classmethod
    def validate_sample_rate(cls, v: float) -> float:
        """Validate that sample rate is between 0.0 and 1.0"""
        if not 0.0 <= v <= 1.0:
            raise ValueError("uptrace_trace_sample_rate must be between 0.0 and 1.0")
        return v

    @field_validator("uptrace_export_timeout_seconds")
    @classmethod
    def validate_timeout(cls, v: int) -> int:
        """Validate that timeout is positive"""
        if v <= 0:
            raise ValueError("uptrace_export_timeout_seconds must be positive")
        return v

    @field_validator("uptrace_export_max_batch_size")
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        """Validate that batch size is positive"""
        if v <= 0:
            raise ValueError("uptrace_export_max_batch_size must be positive")
        return v

    @field_validator("uptrace_dsn")
    @classmethod
    def validate_dsn_format(cls, v: Optional[str]) -> Optional[str]:
        """Validate DSN format if provided"""
        if v is None:
            return v

        # Basic validation: DSN should be a URL-like string
        if not v.startswith(("http://", "https://")):
            raise ValueError("uptrace_dsn must start with http:// or https://")

        return v

    def is_tracing_available(self) -> bool:
        """Check if tracing is enabled and properly configured"""
        return self.uptrace_enabled and self.uptrace_dsn is not None

    def get_otlp_endpoint(self) -> Optional[str]:
        """
        Parse the Uptrace DSN to extract the OTLP gRPC endpoint.

        The DSN format is: http(s)://token@host?grpc=port
        This extracts: http(s)://host:port
        """
        if not self.uptrace_dsn:
            return None

        try:
            # Parse DSN: http://token@host?grpc=port
            from urllib.parse import urlparse, parse_qs

            parsed = urlparse(self.uptrace_dsn)

            # Extract gRPC port from query parameters
            query_params = parse_qs(parsed.query)
            grpc_port = query_params.get("grpc", [None])[0]

            if not grpc_port:
                raise ValueError("DSN missing grpc parameter")

            # Construct OTLP endpoint
            scheme = parsed.scheme
            host = parsed.hostname
            endpoint = f"{scheme}://{host}:{grpc_port}"

            return endpoint

        except Exception as e:
            print(f"Warning: Failed to parse Uptrace DSN: {e}")
            return None

    def get_otlp_headers(self) -> dict[str, str]:
        """
        Extract authentication headers from the Uptrace DSN.

        The DSN format is: http(s)://token@host?grpc=port
        This extracts the token for the uptrace-dsn header.
        """
        if not self.uptrace_dsn:
            return {}

        try:
            from urllib.parse import urlparse

            parsed = urlparse(self.uptrace_dsn)

            # Extract token (username in the URL)
            token = parsed.username

            if not token:
                return {}

            # Uptrace expects the full DSN in the header
            return {"uptrace-dsn": self.uptrace_dsn}

        except Exception as e:
            print(f"Warning: Failed to extract Uptrace auth headers: {e}")
            return {}
