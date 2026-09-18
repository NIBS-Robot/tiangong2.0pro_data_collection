"""Performance monitoring middleware for FastAPI."""

import time
import logging
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from typing import Dict, List
from collections import defaultdict
import statistics

logger = logging.getLogger(__name__)


class PerformanceMetrics:
    """Store and calculate performance metrics."""

    def __init__(self):
        self.request_times: Dict[str, List[float]] = defaultdict(list)
        self.request_counts: Dict[str, int] = defaultdict(int)
        self.error_counts: Dict[str, int] = defaultdict(int)

    def add_request(self, endpoint: str, duration: float, status_code: int):
        """Record a request's performance data."""
        self.request_times[endpoint].append(duration)
        self.request_counts[endpoint] += 1
        if status_code >= 400:
            self.error_counts[endpoint] += 1

    def get_stats(self, endpoint: str = None) -> dict:
        """Get performance statistics for an endpoint or all endpoints."""
        if endpoint:
            times = self.request_times.get(endpoint, [])
            if not times:
                return {}
            return self._calculate_stats(endpoint, times)

        # Return stats for all endpoints
        return {
            ep: self._calculate_stats(ep, times)
            for ep, times in self.request_times.items()
        }

    def _calculate_stats(self, endpoint: str, times: List[float]) -> dict:
        """Calculate statistics for a set of timing data."""
        if not times:
            return {}

        sorted_times = sorted(times)
        n = len(sorted_times)

        return {
            "endpoint": endpoint,
            "count": self.request_counts[endpoint],
            "errors": self.error_counts[endpoint],
            "min_ms": round(min(sorted_times) * 1000, 2),
            "max_ms": round(max(sorted_times) * 1000, 2),
            "mean_ms": round(statistics.mean(sorted_times) * 1000, 2),
            "median_ms": round(statistics.median(sorted_times) * 1000, 2),
            "p95_ms": round(sorted_times[int(n * 0.95)] * 1000, 2) if n > 0 else 0,
            "p99_ms": round(sorted_times[int(n * 0.99)] * 1000, 2) if n > 0 else 0,
        }

    def reset(self):
        """Clear all metrics."""
        self.request_times.clear()
        self.request_counts.clear()
        self.error_counts.clear()


# Global metrics instance
metrics = PerformanceMetrics()


class PerformanceMiddleware(BaseHTTPMiddleware):
    """Middleware to track request performance."""

    async def dispatch(self, request: Request, call_next):
        """Process request and track timing."""
        # Skip metrics for health and metrics endpoints to avoid noise
        if request.url.path in ["/health", "/metrics", "/performance"]:
            return await call_next(request)

        start_time = time.time()

        try:
            response = await call_next(request)
            duration = time.time() - start_time

            # Normalize endpoint path (remove IDs for grouping)
            endpoint = self._normalize_endpoint(request.url.path, request.method)

            # Record metrics
            metrics.add_request(endpoint, duration, response.status_code)

            # Add timing header
            response.headers["X-Process-Time"] = f"{duration:.4f}"

            # Log slow requests (> 1 second)
            if duration > 1.0:
                logger.warning(
                    f"Slow request: {request.method} {request.url.path} "
                    f"took {duration:.2f}s (status: {response.status_code})"
                )

            return response

        except Exception as e:
            duration = time.time() - start_time
            endpoint = self._normalize_endpoint(request.url.path, request.method)
            metrics.add_request(endpoint, duration, 500)
            logger.error(
                f"Request error: {request.method} {request.url.path} - {str(e)}"
            )
            raise

    def _normalize_endpoint(self, path: str, method: str) -> str:
        """Normalize endpoint path for grouping similar requests."""
        # Remove trailing slashes
        path = path.rstrip("/")

        # Group by common patterns
        if "/dataset/" in path:
            if "/episodes/" in path and path.count("/episodes/") > 0:
                if path.endswith("/episodes/bulk"):
                    return f"{method} /api/v1/dataset/*/episodes/bulk"
                elif path.endswith("/episodes"):
                    return f"{method} /api/v1/dataset/*/episodes"
                else:
                    return f"{method} /api/v1/dataset/*/episodes/*"
            else:
                return f"{method} /api/v1/dataset/*"

        if "/files/" in path:
            if path.endswith("/stream"):
                return f"{method} /api/v1/files/*/stream"
            elif path.endswith("/stream-presigned"):
                return f"{method} /api/v1/files/*/stream-presigned"
            else:
                return f"{method} /api/v1/files/*"

        if "/repos" in path or "/branches" in path or "/inspection" in path:
            parts = path.split("/")
            if len(parts) >= 3:
                return f"{method} /{parts[1]}/{parts[2]}/*"

        return f"{method} {path}"


def get_metrics() -> PerformanceMetrics:
    """Get the global metrics instance."""
    return metrics
