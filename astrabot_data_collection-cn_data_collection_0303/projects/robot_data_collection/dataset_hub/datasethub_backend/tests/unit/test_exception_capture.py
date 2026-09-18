"""
Unit tests for exception recording in spans.

This test verifies that span.record_exception() is called correctly
and that span status is set to ERROR appropriately.
"""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, InMemorySpanExporter


@pytest.fixture
def in_memory_tracer():
    """Create an in-memory tracer for testing"""
    # Create tracer provider with in-memory exporter
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)

    # Set as global provider
    trace.set_tracer_provider(provider)

    # Create tracer
    tracer = trace.get_tracer(__name__)

    yield tracer, exporter

    # Cleanup
    provider.shutdown()


def test_record_exception_called(in_memory_tracer):
    """Test that record_exception captures exception details"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        try:
            raise ValueError("Test exception")
        except ValueError as e:
            span.record_exception(e)

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check that exception was recorded as an event
    span = spans[0]
    assert len(span.events) > 0

    # Check exception event attributes
    exception_event = span.events[0]
    assert exception_event.name == "exception"
    assert "exception.type" in exception_event.attributes
    assert "exception.message" in exception_event.attributes
    assert exception_event.attributes["exception.type"] == "ValueError"
    assert exception_event.attributes["exception.message"] == "Test exception"


def test_span_status_set_to_error(in_memory_tracer):
    """Test that span status is set to ERROR when exception occurs"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        try:
            raise RuntimeError("Test error")
        except RuntimeError as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR))

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check span status
    span = spans[0]
    assert span.status.status_code == trace.StatusCode.ERROR


def test_exception_stacktrace_recorded(in_memory_tracer):
    """Test that exception stacktrace is included"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        try:
            raise KeyError("Test key error")
        except KeyError as e:
            span.record_exception(e)

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check that stacktrace is included in exception event
    span = spans[0]
    exception_event = span.events[0]
    assert "exception.stacktrace" in exception_event.attributes
    assert len(exception_event.attributes["exception.stacktrace"]) > 0


def test_multiple_exceptions_recorded(in_memory_tracer):
    """Test that multiple exceptions can be recorded in one span"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        # Record first exception
        try:
            raise ValueError("First error")
        except ValueError as e:
            span.record_exception(e)

        # Record second exception
        try:
            raise TypeError("Second error")
        except TypeError as e:
            span.record_exception(e)

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check that both exceptions were recorded
    span = spans[0]
    assert len(span.events) == 2


def test_exception_with_custom_attributes(in_memory_tracer):
    """Test recording exception with custom attributes"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        try:
            raise ValueError("Custom error")
        except ValueError as e:
            span.record_exception(e)
            span.set_attribute("custom.error_code", 12345)
            span.set_attribute("custom.error_category", "validation")

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check custom attributes
    span = spans[0]
    assert span.attributes["custom.error_code"] == 12345
    assert span.attributes["custom.error_category"] == "validation"


def test_span_ok_status_without_error(in_memory_tracer):
    """Test that span status is OK when no error occurs"""
    tracer, exporter = in_memory_tracer

    with tracer.start_as_current_span("test_span") as span:
        # No error raised
        span.set_attribute("test", "success")

    # Get the recorded span
    spans = exporter.get_finished_spans()
    assert len(spans) == 1

    # Check span status is unset (default OK)
    span = spans[0]
    assert span.status.status_code == trace.StatusCode.UNSET
