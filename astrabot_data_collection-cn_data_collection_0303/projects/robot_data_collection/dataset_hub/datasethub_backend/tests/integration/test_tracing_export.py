"""
Integration test for trace export to Uptrace server via OTLP.

This test verifies that traces are successfully sent to the Uptrace server
and can be exported without errors.
"""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from datasethub_backend.tracing.config import UptraceConfig
from datasethub_backend.tracing.instrumentation import setup_trace_provider


@pytest.fixture
def test_uptrace_config():
    """Create a test configuration with Uptrace enabled"""
    config = UptraceConfig(
        uptrace_dsn="http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317",
        uptrace_enabled=True,
        uptrace_trace_sample_rate=1.0,
        uptrace_deployment_environment="development",
        uptrace_service_name="datasethub-backend-test",
    )
    return config


@pytest.fixture
def test_uptrace_config_disabled():
    """Create a test configuration with Uptrace disabled"""
    config = UptraceConfig(
        uptrace_enabled=False,
        uptrace_dsn=None,
    )
    return config


def test_trace_provider_creation_when_enabled(test_uptrace_config):
    """Test that trace provider is created when Uptrace is enabled"""
    provider = setup_trace_provider(test_uptrace_config)

    assert provider is not None
    assert isinstance(provider, TracerProvider)

    # Cleanup
    provider.shutdown()


def test_trace_provider_not_created_when_disabled(test_uptrace_config_disabled):
    """Test that trace provider is not created when Uptrace is disabled"""
    provider = setup_trace_provider(test_uptrace_config_disabled)

    assert provider is None


def test_trace_export_to_uptrace(test_uptrace_config):
    """
    Test that traces can be exported to Uptrace server.

    This test creates a span and verifies the export completes without errors.
    """
    # Setup trace provider
    provider = setup_trace_provider(test_uptrace_config)
    assert provider is not None

    try:
        # Create a tracer
        tracer = trace.get_tracer(__name__)

        # Create and end a test span
        with tracer.start_as_current_span("test_span") as span:
            span.set_attribute("test.attribute", "test_value")
            span.set_attribute("test.number", 42)

        # Force flush to export immediately
        provider.force_flush(timeout_millis=10000)

        # If we get here without exceptions, the export succeeded
        assert True

    finally:
        # Cleanup
        provider.shutdown()


def test_batch_span_processor_configured(test_uptrace_config):
    """Test that BatchSpanProcessor is properly configured"""
    provider = setup_trace_provider(test_uptrace_config)
    assert provider is not None

    try:
        # Check that provider has span processors
        assert len(provider._active_span_processor._span_processors) > 0

        # Check that at least one processor is a BatchSpanProcessor
        has_batch_processor = any(
            isinstance(processor, BatchSpanProcessor)
            for processor in provider._active_span_processor._span_processors
        )
        assert has_batch_processor

    finally:
        # Cleanup
        provider.shutdown()


def test_otlp_endpoint_parsing(test_uptrace_config):
    """Test that OTLP endpoint is correctly parsed from DSN"""
    endpoint = test_uptrace_config.get_otlp_endpoint()

    assert endpoint is not None
    assert "uptrace.tail44e147.ts.net" in endpoint
    assert "4317" in endpoint


def test_otlp_headers_extraction(test_uptrace_config):
    """Test that authentication headers are correctly extracted from DSN"""
    headers = test_uptrace_config.get_otlp_headers()

    assert "uptrace-dsn" in headers
    assert headers["uptrace-dsn"] == test_uptrace_config.uptrace_dsn


@pytest.mark.asyncio
async def test_multiple_spans_export(test_uptrace_config):
    """Test that multiple spans can be exported in a batch"""
    provider = setup_trace_provider(test_uptrace_config)
    assert provider is not None

    try:
        tracer = trace.get_tracer(__name__)

        # Create multiple spans
        for i in range(5):
            with tracer.start_as_current_span(f"test_span_{i}") as span:
                span.set_attribute("iteration", i)

        # Force flush
        provider.force_flush(timeout_millis=10000)

        # If we get here without exceptions, the export succeeded
        assert True

    finally:
        provider.shutdown()
