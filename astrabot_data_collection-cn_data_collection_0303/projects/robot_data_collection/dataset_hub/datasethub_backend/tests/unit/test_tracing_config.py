"""
Unit tests for Uptrace configuration validation.

This test verifies that configuration validation works correctly for all
configuration parameters.
"""

import pytest
from datasethub_backend.tracing.config import (
    UptraceConfig,
    LogLevel,
    DeploymentEnvironment,
)


def test_default_configuration():
    """Test that default configuration is valid"""
    config = UptraceConfig()

    assert config.uptrace_enabled is True
    assert config.uptrace_trace_sample_rate == 1.0
    assert config.uptrace_log_level_filter == LogLevel.WARNING
    assert config.uptrace_deployment_environment == DeploymentEnvironment.DEVELOPMENT
    assert config.uptrace_service_name == "datasethub-backend"
    assert config.uptrace_export_timeout_seconds == 30
    assert config.uptrace_export_max_batch_size == 512


def test_dsn_validation_with_http():
    """Test DSN validation with http:// prefix"""
    config = UptraceConfig(uptrace_dsn="http://token@uptrace.example.com?grpc=4317")
    assert config.uptrace_dsn.startswith("http://")


def test_dsn_validation_with_https():
    """Test DSN validation with https:// prefix"""
    config = UptraceConfig(uptrace_dsn="https://token@uptrace.example.com?grpc=4317")
    assert config.uptrace_dsn.startswith("https://")


def test_dsn_validation_invalid_scheme():
    """Test that DSN without http(s):// prefix fails validation"""
    with pytest.raises(ValueError, match="must start with http:// or https://"):
        UptraceConfig(uptrace_dsn="ftp://token@uptrace.example.com?grpc=4317")


def test_dsn_validation_missing_scheme():
    """Test that DSN without scheme fails validation"""
    with pytest.raises(ValueError, match="must start with http:// or https://"):
        UptraceConfig(uptrace_dsn="token@uptrace.example.com?grpc=4317")


def test_sample_rate_validation_valid_values():
    """Test that valid sample rates pass validation"""
    valid_rates = [0.0, 0.25, 0.5, 0.75, 1.0]

    for rate in valid_rates:
        config = UptraceConfig(uptrace_trace_sample_rate=rate)
        assert config.uptrace_trace_sample_rate == rate


def test_sample_rate_validation_invalid_high():
    """Test that sample rate > 1.0 fails validation"""
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        UptraceConfig(uptrace_trace_sample_rate=1.1)


def test_sample_rate_validation_invalid_low():
    """Test that sample rate < 0.0 fails validation"""
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        UptraceConfig(uptrace_trace_sample_rate=-0.1)


def test_timeout_validation_positive():
    """Test that positive timeout values are valid"""
    config = UptraceConfig(uptrace_export_timeout_seconds=60)
    assert config.uptrace_export_timeout_seconds == 60


def test_timeout_validation_zero():
    """Test that timeout = 0 fails validation"""
    with pytest.raises(ValueError, match="must be positive"):
        UptraceConfig(uptrace_export_timeout_seconds=0)


def test_timeout_validation_negative():
    """Test that negative timeout fails validation"""
    with pytest.raises(ValueError, match="must be positive"):
        UptraceConfig(uptrace_export_timeout_seconds=-10)


def test_batch_size_validation_positive():
    """Test that positive batch size values are valid"""
    config = UptraceConfig(uptrace_export_max_batch_size=1024)
    assert config.uptrace_export_max_batch_size == 1024


def test_batch_size_validation_zero():
    """Test that batch size = 0 fails validation"""
    with pytest.raises(ValueError, match="must be positive"):
        UptraceConfig(uptrace_export_max_batch_size=0)


def test_batch_size_validation_negative():
    """Test that negative batch size fails validation"""
    with pytest.raises(ValueError, match="must be positive"):
        UptraceConfig(uptrace_export_max_batch_size=-100)


def test_log_level_enum_values():
    """Test that log level enum has expected values"""
    assert LogLevel.DEBUG.value == "DEBUG"
    assert LogLevel.INFO.value == "INFO"
    assert LogLevel.WARNING.value == "WARNING"
    assert LogLevel.ERROR.value == "ERROR"
    assert LogLevel.CRITICAL.value == "CRITICAL"


def test_deployment_environment_enum_values():
    """Test that deployment environment enum has expected values"""
    assert DeploymentEnvironment.DEVELOPMENT.value == "development"
    assert DeploymentEnvironment.STAGING.value == "staging"
    assert DeploymentEnvironment.PRODUCTION.value == "production"


def test_is_tracing_available_with_dsn():
    """Test is_tracing_available returns True when enabled with DSN"""
    config = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn="http://token@uptrace.example.com?grpc=4317",
    )
    assert config.is_tracing_available() is True


def test_is_tracing_available_disabled():
    """Test is_tracing_available returns False when disabled"""
    config = UptraceConfig(
        uptrace_enabled=False,
        uptrace_dsn="http://token@uptrace.example.com?grpc=4317",
    )
    assert config.is_tracing_available() is False


def test_is_tracing_available_no_dsn():
    """Test is_tracing_available returns False when DSN is None"""
    config = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn=None,
    )
    assert config.is_tracing_available() is False


def test_get_otlp_endpoint_parsing():
    """Test OTLP endpoint extraction from DSN"""
    config = UptraceConfig(uptrace_dsn="http://token@uptrace.example.com?grpc=4317")
    endpoint = config.get_otlp_endpoint()

    assert endpoint == "http://uptrace.example.com:4317"


def test_get_otlp_endpoint_with_https():
    """Test OTLP endpoint extraction with HTTPS"""
    config = UptraceConfig(uptrace_dsn="https://token@uptrace.example.com?grpc=4318")
    endpoint = config.get_otlp_endpoint()

    assert endpoint == "https://uptrace.example.com:4318"


def test_get_otlp_endpoint_none_when_no_dsn():
    """Test that get_otlp_endpoint returns None when DSN is not set"""
    config = UptraceConfig(uptrace_dsn=None)
    endpoint = config.get_otlp_endpoint()

    assert endpoint is None


def test_get_otlp_headers_extraction():
    """Test authentication headers extraction from DSN"""
    dsn = "http://token123@uptrace.example.com?grpc=4317"
    config = UptraceConfig(uptrace_dsn=dsn)
    headers = config.get_otlp_headers()

    assert "uptrace-dsn" in headers
    assert headers["uptrace-dsn"] == dsn


def test_get_otlp_headers_empty_when_no_dsn():
    """Test that get_otlp_headers returns empty dict when DSN is None"""
    config = UptraceConfig(uptrace_dsn=None)
    headers = config.get_otlp_headers()

    assert headers == {}


def test_custom_service_name():
    """Test that custom service name can be configured"""
    config = UptraceConfig(uptrace_service_name="my-custom-service")
    assert config.uptrace_service_name == "my-custom-service"


def test_custom_deployment_environment():
    """Test that custom deployment environment can be configured"""
    config = UptraceConfig(
        uptrace_deployment_environment=DeploymentEnvironment.PRODUCTION
    )
    assert config.uptrace_deployment_environment == DeploymentEnvironment.PRODUCTION


def test_custom_log_level_filter():
    """Test that custom log level filter can be configured"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.ERROR)
    assert config.uptrace_log_level_filter == LogLevel.ERROR
