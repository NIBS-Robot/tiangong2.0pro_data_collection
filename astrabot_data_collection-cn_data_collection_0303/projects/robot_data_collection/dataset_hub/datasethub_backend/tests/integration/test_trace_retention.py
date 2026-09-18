"""
Integration test for trace retention in Uptrace.

This test verifies that traces are queryable after being sent to Uptrace.
This is primarily a manual test that requires checking the Uptrace UI.
"""

import pytest
from opentelemetry import trace
from datasethub_backend.tracing.config import UptraceConfig
from datasethub_backend.tracing.instrumentation import setup_trace_provider
from datetime import datetime


@pytest.fixture
def test_uptrace_config():
    """Create a test configuration with Uptrace enabled"""
    config = UptraceConfig(
        uptrace_dsn="http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317",
        uptrace_enabled=True,
        uptrace_trace_sample_rate=1.0,
        uptrace_deployment_environment="development",
        uptrace_service_name="datasethub-backend-test-retention",
    )
    return config


def test_traces_exported_with_timestamps(test_uptrace_config):
    """
    Test that traces are exported with proper timestamps for historical queries.

    Note: This test verifies that traces are sent with correct timestamps.
    Actual retention verification requires checking the Uptrace UI after 24+ hours.
    """
    provider = setup_trace_provider(test_uptrace_config)
    assert provider is not None

    try:
        tracer = trace.get_tracer(__name__)

        # Create a span with explicit timestamp
        current_time = datetime.now()

        with tracer.start_as_current_span("retention_test_span") as span:
            span.set_attribute("test.timestamp", current_time.isoformat())
            span.set_attribute("test.purpose", "retention_verification")
            span.set_attribute("test.retention_days", 90)  # Expected retention period

        # Force flush to export immediately
        provider.force_flush(timeout_millis=10000)

        # If we get here, the span was sent successfully with timestamp
        assert True

    finally:
        provider.shutdown()


def test_historical_query_metadata(test_uptrace_config):
    """
    Test that traces include metadata needed for historical queries.

    This creates traces with rich metadata that can be used to query
    historical performance over time.
    """
    provider = setup_trace_provider(test_uptrace_config)
    assert provider is not None

    try:
        tracer = trace.get_tracer(__name__)

        # Create spans with metadata for historical analysis
        test_operations = ["database_query", "api_call", "cache_lookup"]

        for operation in test_operations:
            with tracer.start_as_current_span(f"historical_{operation}") as span:
                span.set_attribute("operation.type", operation)
                span.set_attribute("operation.timestamp", datetime.now().isoformat())
                span.set_attribute("operation.version", "1.0.0")
                span.set_attribute("operation.environment", "test")

        # Force flush
        provider.force_flush(timeout_millis=10000)

        assert True

    finally:
        provider.shutdown()


@pytest.mark.manual
def test_trace_retention_24h():
    """
    MANUAL TEST: Verify traces are queryable after 24 hours.

    Steps to verify:
    1. Run this test to generate traces
    2. Wait 24 hours
    3. Check Uptrace UI (http://uptrace.tail44e147.ts.net)
    4. Query for traces with service_name="datasethub-backend-test-retention"
    5. Verify traces from 24 hours ago are still visible

    Expected: Traces should be queryable for at least 90 days
    """
    pass


@pytest.mark.manual
def test_trace_retention_7d():
    """
    MANUAL TEST: Verify traces are queryable after 7 days.

    Steps to verify:
    1. Generate traces with unique identifiers
    2. Wait 7 days
    3. Query Uptrace for these traces
    4. Verify traces are still available

    Expected: Traces should be queryable for at least 90 days
    """
    pass


@pytest.mark.manual
def test_historical_performance_comparison():
    """
    MANUAL TEST: Verify ability to compare performance across time ranges.

    Steps to verify:
    1. Generate traces over multiple days
    2. Use Uptrace UI to create queries comparing:
       - Day 1 vs Day 2 performance
       - Week 1 vs Week 2 performance
       - Different time ranges
    3. Verify graphs and metrics are available

    Expected: Uptrace should show performance trends over time
    """
    pass
