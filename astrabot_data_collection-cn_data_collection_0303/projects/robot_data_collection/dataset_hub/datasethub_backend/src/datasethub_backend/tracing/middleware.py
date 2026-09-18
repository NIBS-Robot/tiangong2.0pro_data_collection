"""
Tracing middleware for HTTP error status handling.

This middleware sets span error status based on HTTP response status codes.
"""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from opentelemetry import trace


class HTTPErrorTracingMiddleware(BaseHTTPMiddleware):
    """
    Middleware to set span error status for HTTP error codes.

    This middleware checks the response status code and sets the span
    status to ERROR for 5xx codes, and adds attributes for 4xx codes.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and set span error status based on response code.

        Args:
            request: The incoming request
            call_next: The next middleware or endpoint handler

        Returns:
            The response from the endpoint
        """
        # Process the request
        response = await call_next(request)

        # Get current span
        current_span = trace.get_current_span()

        if current_span and current_span.is_recording():
            status_code = response.status_code

            # Add status code attribute
            current_span.set_attribute("http.status_code", status_code)

            # Handle error status codes
            if status_code >= 500:
                # 5xx: Server errors - set span to ERROR
                current_span.set_status(
                    trace.Status(
                        trace.StatusCode.ERROR, f"HTTP {status_code} Server Error"
                    )
                )
                current_span.set_attribute("http.status_class", "5xx")

            elif status_code >= 400:
                # 4xx: Client errors - add attributes but don't set ERROR status
                # (client errors are not server failures)
                current_span.set_attribute("http.status_class", "4xx")
                current_span.set_attribute("http.client_error", True)

            elif status_code >= 300:
                # 3xx: Redirects
                current_span.set_attribute("http.status_class", "3xx")

            elif status_code >= 200:
                # 2xx: Success
                current_span.set_attribute("http.status_class", "2xx")

        return response
