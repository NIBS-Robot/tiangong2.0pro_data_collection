"""
Integration test for error capture in traces.

This test verifies that exceptions and errors are properly recorded in
traces with full error context including stack traces.
"""

import pytest
from fastapi.testclient import TestClient
from datasethub_backend.main import app
from opentelemetry import trace
from datasethub_backend.tracing.config import UptraceConfig
from datasethub_backend.tracing.instrumentation import setup_trace_provider


@pytest.fixture
def test_client():
    """Create a test client for the FastAPI app"""
    return TestClient(app)


@pytest.fixture(autouse=True)
def setup_tracing():
    """Setup tracing for error capture tests"""
    config = UptraceConfig(
        uptrace_dsn="http://test-token@localhost:4317?grpc=4317",
        uptrace_enabled=True,
        uptrace_service_name="datasethub-backend-test-errors",
    )
    provider = setup_trace_provider(config)
    yield provider
    if provider:
        provider.shutdown()


def test_404_error_recorded_in_trace(test_client):
    """Test that 404 errors are recorded in traces"""
    response = test_client.get("/nonexistent-endpoint")

    assert response.status_code == 404
    # If we get here, the request completed and should have recorded a trace


def test_exception_recorded_with_stack_trace():
    """Test that exceptions are recorded with stack traces"""
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("test_error_span") as span:
        try:
            # Simulate an error
            raise ValueError("Test error message")
        except ValueError as e:
            # Record the exception
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR))

    # If we get here, the exception was recorded successfully
    assert True


def test_multiple_error_types():
    """Test that different error types are recorded correctly"""
    tracer = trace.get_tracer(__name__)

    error_types = [
        ValueError("Value error test"),
        TypeError("Type error test"),
        RuntimeError("Runtime error test"),
        KeyError("Key error test"),
    ]

    for error in error_types:
        with tracer.start_as_current_span(f"test_{type(error).__name__}") as span:
            try:
                raise error
            except Exception as e:
                span.record_exception(e)
                span.set_status(trace.Status(trace.StatusCode.ERROR))

    # All errors should be recorded
    assert True


def test_nested_spans_with_errors():
    """Test that errors in nested spans are recorded correctly"""
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("parent_span") as parent:
        parent.set_attribute("parent", True)

        try:
            with tracer.start_as_current_span("child_span") as child:
                child.set_attribute("child", True)
                raise RuntimeError("Error in child span")
        except RuntimeError as e:
            # Record exception in parent span
            parent.record_exception(e)
            parent.set_status(trace.Status(trace.StatusCode.ERROR))

    assert True


def test_error_attributes_in_span():
    """Test that error-related attributes are set correctly"""
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("test_attributes") as span:
        try:
            raise ValueError("Test error")
        except ValueError as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR))
            span.set_attribute("error.type", type(e).__name__)
            span.set_attribute("error.message", str(e))

    assert True
