"""
Error handling integration with OpenTelemetry tracing.

This module provides utilities for recording errors in traces with full context.
"""

from typing import Optional
from opentelemetry import trace
from fastapi import Request, status
from fastapi.responses import JSONResponse
import traceback


async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Global exception handler that records exceptions in traces.

    This handler:
    - Records the exception with full stack trace in the current span
    - Sets the span status to ERROR
    - Adds request context attributes to the span
    - Returns a JSON error response

    Args:
        request: The FastAPI request object
        exc: The exception that was raised

    Returns:
        JSONResponse with error details
    """
    # Get current span
    current_span = trace.get_current_span()

    if current_span and current_span.is_recording():
        # Record the exception
        current_span.record_exception(exc)

        # Set span status to ERROR
        current_span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))

        # Add request context attributes
        current_span.set_attribute("http.method", request.method)
        current_span.set_attribute("http.url", str(request.url))
        current_span.set_attribute("http.route", request.url.path)

        # Add exception details
        current_span.set_attribute("error.type", type(exc).__name__)
        current_span.set_attribute("error.message", str(exc))

        # Add request headers (excluding sensitive ones)
        safe_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ["authorization", "cookie", "x-api-key"]
        }
        for key, value in safe_headers.items():
            current_span.set_attribute(f"http.request.header.{key}", value)

    # Log the exception
    print(f"[ERROR] Unhandled exception: {type(exc).__name__}: {exc}")
    print(f"[ERROR] Request: {request.method} {request.url}")
    print(f"[ERROR] Traceback:\n{traceback.format_exc()}")

    # Return error response
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "path": request.url.path,
            }
        },
    )


def record_error_in_span(
    exc: Exception,
    span: Optional[trace.Span] = None,
    additional_attributes: Optional[dict] = None,
) -> None:
    """
    Record an error in a span with optional additional attributes.

    Args:
        exc: The exception to record
        span: The span to record in (uses current span if None)
        additional_attributes: Optional dict of additional attributes to add
    """
    target_span = span or trace.get_current_span()

    if target_span and target_span.is_recording():
        # Record the exception
        target_span.record_exception(exc)

        # Set span status to ERROR
        target_span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))

        # Add error details
        target_span.set_attribute("error.type", type(exc).__name__)
        target_span.set_attribute("error.message", str(exc))

        # Add additional attributes if provided
        if additional_attributes:
            for key, value in additional_attributes.items():
                target_span.set_attribute(key, value)


def set_span_error_status_for_http(
    status_code: int, span: Optional[trace.Span] = None
) -> None:
    """
    Set span status to ERROR for HTTP error status codes.

    Args:
        status_code: HTTP status code
        span: The span to update (uses current span if None)
    """
    target_span = span or trace.get_current_span()

    if target_span and target_span.is_recording():
        # Set error status for 4xx and 5xx codes
        if status_code >= 400:
            if status_code >= 500:
                target_span.set_status(
                    trace.Status(
                        trace.StatusCode.ERROR, f"HTTP {status_code} Server Error"
                    )
                )
            else:
                # For 4xx errors, set attributes but status OK (client error, not server error)
                target_span.set_attribute("http.status_code", status_code)
                target_span.set_attribute("http.status_class", "4xx")
