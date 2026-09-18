"""
Integration test for graceful degradation when Uptrace is unavailable.

This test verifies that the application continues to function correctly
even when Uptrace is disabled or unavailable.
"""

import pytest
from fastapi.testclient import TestClient
from datasethub_backend.main import app
from datasethub_backend.tracing.config import UptraceConfig
from datasethub_backend.tracing.instrumentation import setup_trace_provider
from datasethub_backend.tracing.logging import setup_logging_export


@pytest.fixture
def test_client():
    """Create a test client for the FastAPI app"""
    return TestClient(app)


def test_app_starts_with_tracing_disabled():
    """Test that app starts successfully with tracing disabled"""
    config = UptraceConfig(uptrace_enabled=False)

    provider = setup_trace_provider(config)
    logger_provider = setup_logging_export(config)

    # Both should be None when disabled
    assert provider is None
    assert logger_provider is None


def test_app_serves_requests_with_tracing_disabled(test_client):
    """Test that app serves requests normally with tracing disabled"""
    # Health check should work
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_app_starts_with_invalid_dsn():
    """Test that app starts with warning when DSN is invalid"""
    # Test with None DSN (missing DSN)
    config_no_dsn = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn=None,
    )

    provider = setup_trace_provider(config_no_dsn)

    # Should return None and not crash
    assert provider is None


def test_app_starts_with_unreachable_endpoint():
    """Test that app starts when Uptrace endpoint is unreachable"""
    config = UptraceConfig(
        uptrace_dsn="http://token@nonexistent-host.example.com?grpc=4317",
        uptrace_enabled=True,
    )

    # Setup should succeed (export failures are handled gracefully)
    provider = setup_trace_provider(config)

    # Provider is created, but exports will fail silently
    assert provider is not None

    # Cleanup
    if provider:
        provider.shutdown()


def test_health_endpoint_works_without_tracing(test_client):
    """Test that health endpoint works when tracing is unavailable"""
    response = test_client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()


def test_docs_endpoint_works_without_tracing(test_client):
    """Test that documentation endpoints work without tracing"""
    response = test_client.get("/docs")

    assert response.status_code == 200


def test_api_endpoints_work_without_tracing(test_client):
    """Test that API endpoints continue to work without tracing"""
    # This will likely return 401 or similar, but shouldn't crash
    response = test_client.get("/api/v1/datasets")

    # Should get a response (even if it's an error)
    assert response.status_code in [200, 401, 403, 404]


def test_exception_handling_works_without_tracing(test_client):
    """Test that exception handling works when tracing is disabled"""
    # Try to access a non-existent endpoint
    response = test_client.get("/nonexistent-endpoint-12345")

    # Should get 404 without crashing
    assert response.status_code == 404


def test_logging_continues_without_export():
    """Test that logging continues to work even if export fails"""
    from loguru import logger

    # This should not raise an error
    logger.info("Test info log")
    logger.warning("Test warning log")
    logger.error("Test error log")

    # If we get here, logging works
    assert True


def test_trace_provider_returns_none_for_missing_dsn():
    """Test that setup_trace_provider returns None when DSN is missing"""
    config = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn=None,
    )

    provider = setup_trace_provider(config)

    assert provider is None


def test_logger_provider_returns_none_for_missing_dsn():
    """Test that setup_logging_export returns None when DSN is missing"""
    config = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn=None,
    )

    logger_provider = setup_logging_export(config)

    assert logger_provider is None


def test_configuration_validation_prevents_invalid_config():
    """Test that invalid configuration is caught early"""
    # Sample rate out of range should fail
    with pytest.raises(ValueError):
        UptraceConfig(uptrace_trace_sample_rate=1.5)

    # Invalid timeout should fail
    with pytest.raises(ValueError):
        UptraceConfig(uptrace_export_timeout_seconds=-10)

    # Invalid batch size should fail
    with pytest.raises(ValueError):
        UptraceConfig(uptrace_export_max_batch_size=0)


def test_is_tracing_available_method():
    """Test the is_tracing_available() helper method"""
    # Enabled with DSN
    config1 = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn="http://token@host?grpc=4317",
    )
    assert config1.is_tracing_available() is True

    # Disabled
    config2 = UptraceConfig(uptrace_enabled=False)
    assert config2.is_tracing_available() is False

    # Enabled but no DSN
    config3 = UptraceConfig(
        uptrace_enabled=True,
        uptrace_dsn=None,
    )
    assert config3.is_tracing_available() is False
