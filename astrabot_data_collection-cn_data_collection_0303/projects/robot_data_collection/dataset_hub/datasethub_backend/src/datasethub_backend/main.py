from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from contextlib import asynccontextmanager
import uvicorn
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from .routers import dataset_router, files_router
from .auth.router import auth_router
from .branches.router import branches_router
from .repos.router import repos_router
from .inspection import inspection_router
from .repo_inspection import repo_inspection_router
from .performance_middleware import PerformanceMiddleware, get_metrics
from .tracing.error_handler import global_exception_handler
from .tracing.middleware import HTTPErrorTracingMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[STARTUP] DatasetHub backend starting (database-free, SSO-only)")

    # Initialize tracing
    from .config import get_uptrace_config
    from .tracing.instrumentation import setup_trace_provider
    from .tracing.logging import setup_logging_export

    uptrace_config = get_uptrace_config()
    trace_provider = setup_trace_provider(uptrace_config)
    logger_provider = setup_logging_export(uptrace_config)

    yield
    # Shutdown - cleanup all resources
    print("[SHUTDOWN] Cleaning up resources...")

    # Shutdown tracing
    if trace_provider:
        trace_provider.shutdown()
    if logger_provider:
        logger_provider.shutdown()

    # Cleanup storage connections
    from .config import _lakefs_instance, _storage_instance

    if _lakefs_instance:
        _lakefs_instance.close()

    if _storage_instance:
        await _storage_instance.close()

    # Shutdown process pools to avoid semaphore leaks
    from .inspection.job_manager import job_manager

    job_manager.shutdown()

    print("[SHUTDOWN] Cleanup complete")


class LakeFSCleanupMiddleware(BaseHTTPMiddleware):
    """Middleware to cleanup idle LakeFS connections after requests."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        # Cleanup idle connections after request completes
        try:
            from .config import _lakefs_instance

            if _lakefs_instance:
                _lakefs_instance.cleanup_idle_connections()
        except Exception:
            pass  # Don't fail the request if cleanup fails
        return response


app = FastAPI(
    title="Data Label Backend API",
    description="FastAPI backend for data labeling operations",
    version="0.1.0",
    docs_url="/docs",  # Swagger UI endpoint
    redoc_url="/redoc",  # ReDoc endpoint
    lifespan=lifespan,
)

# Instrument FastAPI with OpenTelemetry
FastAPIInstrumentor.instrument_app(app)

# Add global exception handler for tracing
app.add_exception_handler(Exception, global_exception_handler)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add LakeFS cleanup middleware (before performance middleware to ensure cleanup happens)
app.add_middleware(LakeFSCleanupMiddleware)

# Add HTTP error tracing middleware
app.add_middleware(HTTPErrorTracingMiddleware)

# Add performance monitoring middleware
app.add_middleware(PerformanceMiddleware)

# Include routers
app.include_router(auth_router)
app.include_router(dataset_router)
app.include_router(files_router)
app.include_router(branches_router)
app.include_router(repos_router)
app.include_router(inspection_router)
app.include_router(repo_inspection_router)


@app.get("/")
async def root():
    """Root endpoint that redirects to the API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health_check():
    """Health check endpoint with tracing status."""
    from .config import get_uptrace_config

    uptrace_config = get_uptrace_config()

    return {
        "status": "healthy",
        "message": "Data Label Backend is running",
        "tracing": {
            "enabled": uptrace_config.is_tracing_available(),
            "service_name": uptrace_config.uptrace_service_name,
            "environment": uptrace_config.uptrace_deployment_environment.value,
            "sample_rate": uptrace_config.uptrace_trace_sample_rate,
        },
    }


@app.get("/performance")
async def performance_stats():
    """Get performance metrics for all endpoints."""
    metrics = get_metrics()
    return {
        "endpoints": metrics.get_stats(),
        "summary": {
            "total_requests": sum(metrics.request_counts.values()),
            "total_errors": sum(metrics.error_counts.values()),
        },
    }


@app.post("/performance/reset")
async def reset_performance_stats():
    """Reset performance metrics."""
    metrics = get_metrics()
    metrics.reset()
    return {"status": "success", "message": "Performance metrics reset"}


def main():
    """Run the FastAPI application with uvicorn."""
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


if __name__ == "__main__":
    main()
