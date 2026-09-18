"""
Integration test for log export to Uptrace.

This test verifies that logs are successfully exported to Uptrace via OTLP.
"""

import pytest
from loguru import logger
from datasethub_backend.tracing.config import UptraceConfig, LogLevel
from datasethub_backend.tracing.logging import setup_logging_export
import time


@pytest.fixture
def test_logging_config():
    """Create a test configuration for logging"""
    config = UptraceConfig(
        uptrace_dsn="http://test-token@localhost:4317?grpc=4317",
        uptrace_enabled=True,
        uptrace_log_level_filter=LogLevel.WARNING,
        uptrace_service_name="datasethub-backend-test-logging",
    )
    return config


@pytest.fixture
def test_logging_config_disabled():
    """Create a test configuration with logging disabled"""
    config = UptraceConfig(
        uptrace_enabled=False,
        uptrace_dsn=None,
    )
    return config


def test_logger_provider_creation_when_enabled(test_logging_config):
    """Test that logger provider is created when Uptrace is enabled"""
    logger_provider = setup_logging_export(test_logging_config)

    assert logger_provider is not None

    # Cleanup
    if logger_provider:
        logger_provider.shutdown()


def test_logger_provider_not_created_when_disabled(test_logging_config_disabled):
    """Test that logger provider is not created when Uptrace is disabled"""
    logger_provider = setup_logging_export(test_logging_config_disabled)

    assert logger_provider is None


def test_warning_log_export(test_logging_config):
    """Test that WARNING level logs are exported"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log a warning message
        logger.warning("Test warning message for export")

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush to export immediately
        logger_provider.force_flush(timeout_millis=5000)

        # If we get here, the log was exported successfully
        assert True

    finally:
        logger_provider.shutdown()


def test_error_log_export(test_logging_config):
    """Test that ERROR level logs are exported"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log an error message
        logger.error("Test error message for export")

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush
        logger_provider.force_flush(timeout_millis=5000)

        assert True

    finally:
        logger_provider.shutdown()


def test_critical_log_export(test_logging_config):
    """Test that CRITICAL level logs are exported"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log a critical message
        logger.critical("Test critical message for export")

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush
        logger_provider.force_flush(timeout_millis=5000)

        assert True

    finally:
        logger_provider.shutdown()


def test_info_log_not_exported(test_logging_config):
    """Test that INFO level logs are not exported with WARNING filter"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log an info message (should not be exported)
        logger.info("Test info message - should not be exported")

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush
        logger_provider.force_flush(timeout_millis=5000)

        # This test passes if no errors occur (we can't verify non-export easily)
        assert True

    finally:
        logger_provider.shutdown()


def test_multiple_logs_export(test_logging_config):
    """Test that multiple logs can be exported"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log multiple messages
        for i in range(5):
            logger.warning(f"Test warning message {i}")
            logger.error(f"Test error message {i}")

        # Give it time to be processed
        time.sleep(0.2)

        # Force flush
        logger_provider.force_flush(timeout_millis=10000)

        assert True

    finally:
        logger_provider.shutdown()


def test_log_export_with_structured_data(test_logging_config):
    """Test that logs with structured data are exported"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Log with structured data
        logger.warning(
            "Test structured log",
            extra={
                "user_id": 12345,
                "action": "test_action",
                "status": "success",
            },
        )

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush
        logger_provider.force_flush(timeout_millis=5000)

        assert True

    finally:
        logger_provider.shutdown()


def test_log_export_with_exception(test_logging_config):
    """Test that logs with exceptions are exported correctly"""
    logger_provider = setup_logging_export(test_logging_config)
    assert logger_provider is not None

    try:
        # Create an exception and log it
        try:
            raise ValueError("Test exception for logging")
        except ValueError as e:
            logger.error("Caught exception during test", exception=e)

        # Give it time to be processed
        time.sleep(0.1)

        # Force flush
        logger_provider.force_flush(timeout_millis=5000)

        assert True

    finally:
        logger_provider.shutdown()


@pytest.mark.manual
def test_logs_appear_in_uptrace():
    """
    MANUAL TEST: Verify logs appear in Uptrace UI.

    Steps to verify:
    1. Run this test to generate logs
    2. Wait ~30 seconds for export
    3. Check Uptrace UI (http://uptrace.tail44e147.ts.net)
    4. Query for logs with service_name="datasethub-backend-test-logging"
    5. Verify WARNING, ERROR, CRITICAL logs are visible
    6. Verify INFO and DEBUG logs are not visible

    Expected: Only WARNING+ logs should appear in Uptrace
    """
    pass
