# Research: Uptrace Integration

**Feature**: 002-uptrace-integration
**Date**: 2025-10-24
**Purpose**: Research technical approach for integrating Uptrace observability with FastAPI backend

## Overview

This document captures research findings and technical decisions for implementing distributed tracing and centralized logging using Uptrace and OpenTelemetry.

## Technology Stack Decisions

### 1. Tracing Protocol: OpenTelemetry OTLP

**Decision**: Use OpenTelemetry SDK with OTLP (OpenTelemetry Protocol) exporter

**Rationale**:
- Uptrace is built on OpenTelemetry standards and natively supports OTLP
- OpenTelemetry is vendor-neutral, allowing future migration to other observability platforms if needed
- OTLP supports both gRPC and HTTP protocols; gRPC chosen for better performance
- Auto-instrumentation available for FastAPI via `opentelemetry-instrumentation-fastapi`
- Rich ecosystem with Python SDK maturity (GA since 2021)

**Alternatives Considered**:
- **Direct Uptrace SDK**: Rejected - vendor lock-in, less mature Python support
- **Jaeger client**: Rejected - older standard, Uptrace recommends OpenTelemetry
- **Zipkin**: Rejected - requires custom integration, less feature-rich

### 2. FastAPI Instrumentation Approach

**Decision**: Use automatic instrumentation with `FastAPIInstrumentor`

**Rationale**:
- Minimal code changes - single call to `FastAPIInstrumentor.instrument_app(app)`
- Automatically captures all HTTP requests as spans with standard attributes
- Handles request/response metadata (method, path, status code, duration)
- Propagates trace context across service boundaries automatically
- Integrates with existing middleware chain without conflicts

**Implementation Pattern**:
```python
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry import trace

# Initialize tracing provider first
provider = setup_trace_provider()
trace.set_tracer_provider(provider)

# Instrument FastAPI app
FastAPIInstrumentor.instrument_app(app)
```

**Alternatives Considered**:
- **Manual span creation**: Rejected - tedious, error-prone, misses automatic context propagation
- **Middleware-based instrumentation**: Rejected - FastAPIInstrumentor already provides this

### 3. Logging Integration: Loguru Handler Bridge

**Decision**: Create custom Loguru sink that forwards logs to OpenTelemetry LogEmitter

**Rationale**:
- Existing codebase uses Loguru (loguru>=0.7.3 in dependencies)
- Loguru doesn't natively support OpenTelemetry, requires custom sink
- OpenTelemetry Logs API allows log-trace correlation (same trace_id)
- Custom sink can filter by severity level (warning+ only per FR-011)
- Preserves existing Loguru usage patterns - no code refactoring needed

**Implementation Pattern**:
```python
from loguru import logger
from opentelemetry.sdk._logs import LoggingHandler

def create_otel_sink(logger_provider):
    """Create Loguru sink that forwards to OpenTelemetry."""
    handler = LoggingHandler(
        logger_provider=logger_provider,
        level=logging.WARNING  # Warning and above only
    )

    def sink(message):
        record = message.record
        if record["level"].no >= logger.level("WARNING").no:
            # Convert Loguru record to Python logging record
            handler.emit(record)

    logger.add(sink, level="WARNING")
```

**Alternatives Considered**:
- **Replace Loguru with stdlib logging**: Rejected - major refactoring, breaks existing code
- **Duplicate logs to both Loguru and OpenTelemetry**: Rejected - unnecessary overhead
- **Use Loguru's existing sinks only**: Rejected - no trace correlation, no centralized storage

### 4. Configuration Management

**Decision**: Extend existing Pydantic Settings with Uptrace-specific configuration

**Rationale**:
- Existing codebase uses `pydantic-settings>=2.0.0` for configuration
- Type-safe configuration with validation
- Environment variable support built-in
- Keeps all config in one place (`config.py`)

**Configuration Schema**:
```python
from pydantic_settings import BaseSettings

class UptraceConfig(BaseSettings):
    # Connection
    uptrace_dsn: str  # Format: https://<token>@uptrace.dev/<project_id>
    uptrace_enabled: bool = True

    # Sampling
    trace_sample_rate: float = 1.0  # 100% default

    # Logging
    log_level_filter: str = "WARNING"  # WARNING, ERROR, CRITICAL

    # Performance
    export_timeout_seconds: int = 30
    export_max_batch_size: int = 512

    # Metadata
    service_name: str = "datasethub-backend"
    deployment_environment: str  # development, staging, production

    class Config:
        env_prefix = "UPTRACE_"
        env_file = ".env"
```

**Alternatives Considered**:
- **Separate config file (YAML/JSON)**: Rejected - adds complexity, less secure for DSN
- **Hardcoded configuration**: Rejected - inflexible, violates 12-factor app principles

### 5. Trace Sampling Strategy

**Decision**: Implement configurable sampling with 100% default (per clarifications)

**Rationale**:
- Clarification Q3 specifies "always sample 100% of all traces (no sampling)"
- FR-007 requires configurable sampling rates for high-traffic scenarios
- OpenTelemetry supports TraceIdRatioBased sampler (percentage-based)
- Simple to configure via environment variable

**Implementation Pattern**:
```python
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased

def create_sampler(sample_rate: float = 1.0) -> Sampler:
    """Create sampler with configurable rate (0.0 to 1.0)."""
    return TraceIdRatioBased(sample_rate)
```

**Alternatives Considered**:
- **Always-on sampler only**: Rejected - doesn't satisfy FR-007 configurability
- **Adaptive sampling**: Rejected - complex, overkill for current scale
- **Priority-based sampling (errors vs success)**: Rejected - clarification Q3 chose option A (100% all)

### 6. Graceful Degradation Strategy

**Decision**: Use BatchSpanProcessor with non-blocking export and error suppression

**Rationale**:
- FR-006: "System MUST continue normal operation if tracing fails or Uptrace is unavailable"
- BatchSpanProcessor exports spans asynchronously in background thread
- Failed exports are logged but don't raise exceptions to request handler
- Configurable retry logic with exponential backoff
- Request processing remains unaffected if Uptrace is down

**Implementation Pattern**:
```python
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

def create_trace_processor():
    exporter = OTLPSpanExporter(
        endpoint="uptrace-endpoint:4317",
        timeout=30,  # Fail fast, don't block
    )

    return BatchSpanProcessor(
        exporter,
        max_queue_size=2048,
        schedule_delay_millis=5000,  # Export every 5 seconds
        export_timeout_millis=30000,  # 30s timeout
    )
```

**Alternatives Considered**:
- **SimpleSpanProcessor**: Rejected - synchronous, blocks request processing
- **Manual retry logic**: Rejected - BatchSpanProcessor has built-in retry
- **Circuit breaker pattern**: Deferred - can add later if needed

### 7. Error Tracking Enhancement

**Decision**: Automatically record exceptions as span events with full context

**Rationale**:
- FR-003: "System MUST capture and report errors with full error details"
- OpenTelemetry supports span.record_exception() for structured error capture
- Automatically includes exception type, message, stack trace
- Integrates with existing FastAPI exception handlers

**Implementation Pattern**:
```python
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

@app.exception_handler(Exception)
async def exception_handler(request, exc):
    span = trace.get_current_span()
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)))
    # Continue with normal error handling
    return JSONResponse(...)
```

**Alternatives Considered**:
- **Manual exception logging only**: Rejected - loses trace correlation
- **Third-party error tracker (Sentry)**: Deferred - Uptrace provides error tracking

### 8. Development Environment Setup

**Decision**: Use shared development Uptrace server via Tailscale network

**Rationale**:
- Simplified setup - no local Docker containers required
- Shared team visibility into all development traces
- Reduced local resource usage (no ClickHouse, no Uptrace containers)
- Tailscale provides secure, private network access
- Easier onboarding - just configure DSN and connect to Tailscale

**Configuration**:
```bash
# Development DSN (via Tailscale)
UPTRACE_DSN=http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317
```

**Tradeoffs**:
- ✅ Faster setup time (5 minutes vs 10+ minutes with Docker)
- ✅ Lower resource usage (no local ClickHouse database)
- ✅ Shared team visibility (see other developers' traces)
- ⚠️ Requires Tailscale network access
- ⚠️ Requires network connectivity (offline development not possible with tracing)
- ⚠️ Shared instance means potential trace volume from multiple developers

**Mitigation**:
- Service name filtering allows isolating individual developer traces
- `UPTRACE_ENABLED=false` allows offline development without tracing
- Trace sampling can be adjusted per developer if volume becomes an issue

**Alternatives Considered**:
- **Local Docker Uptrace**: Rejected - more complex setup, higher resource usage
- **Mock OTLP endpoint**: Rejected - doesn't allow UI testing
- **Production Uptrace for dev**: Rejected - security risk, data mixing

### 9. Performance Monitoring Integration

**Decision**: Coordinate with existing PerformanceMiddleware, avoid duplication

**Rationale**:
- Existing `performance_middleware.py` tracks endpoint metrics
- OpenTelemetry tracing provides similar metrics automatically
- Keep PerformanceMiddleware for backward compatibility
- Document eventual migration path to rely solely on Uptrace

**Integration Approach**:
- Run both systems in parallel initially
- Compare metrics for validation
- Deprecate PerformanceMiddleware in future release once Uptrace proven

**Alternatives Considered**:
- **Remove PerformanceMiddleware immediately**: Rejected - risky, no fallback
- **Disable tracing metrics**: Rejected - loses valuable data
- **Merge both into single system**: Rejected - out of scope for this feature

### 10. Testing Strategy

**Decision**: Three-tier testing approach matching Constitution Principle I

**Test Tiers**:

1. **Unit Tests** (tests/unit/):
   - Sampling logic (test_sampling.py)
   - Log severity filtering (test_log_filtering.py)
   - Configuration validation (test_config.py)
   - Mock OTLP exporter, verify correct span/log generation

2. **Integration Tests** (tests/integration/):
   - End-to-end trace export to real Uptrace instance
   - Log export with severity filtering
   - Graceful degradation when Uptrace unavailable
   - Use testcontainers for Uptrace instance

3. **Performance Tests** (Locust):
   - Verify <5% latency overhead (SC-003)
   - Load test with tracing enabled vs disabled
   - Validate trace sampling under high load

**Test Infrastructure**:
```python
# Integration test example
import pytest
from testcontainers.compose import DockerCompose

@pytest.fixture(scope="session")
def uptrace_server():
    with DockerCompose("docker-compose.test.yml") as compose:
        compose.wait_for("http://localhost:14319/health")
        yield compose.get_service_host("uptrace", 14317)

def test_trace_export(uptrace_server, test_client):
    response = test_client.get("/health")
    assert response.status_code == 200

    # Wait for trace export
    time.sleep(2)

    # Verify trace in Uptrace via API
    traces = query_uptrace_traces(uptrace_server)
    assert len(traces) > 0
    assert traces[0]["service"] == "datasethub-backend"
```

## Implementation Dependencies

**Required Python Packages** (add to pyproject.toml):
```toml
dependencies = [
    # Existing dependencies...
    "opentelemetry-api>=1.20.0",
    "opentelemetry-sdk>=1.20.0",
    "opentelemetry-instrumentation-fastapi>=0.41b0",
    "opentelemetry-exporter-otlp-proto-grpc>=1.20.0",
]

[project.optional-dependencies]
test = [
    "testcontainers>=3.7.0",  # For integration tests
]
```

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Tracing overhead >5% | Medium | High | Thorough load testing, tunable sampling |
| Uptrace unavailability breaks app | Low | Critical | Graceful degradation, async export, timeouts |
| Log volume overwhelms Uptrace | Medium | Medium | Severity filtering (warning+), configurable sampling |
| Trace context lost across async | Low | Medium | OpenTelemetry context propagation handles this automatically |
| Sensitive data in traces | Medium | High | Developer training, code review (per clarification Q2) |

## Open Questions

None - all technical decisions resolved through research.

## References

- [OpenTelemetry Python Documentation](https://opentelemetry.io/docs/instrumentation/python/)
- [Uptrace Documentation](https://uptrace.dev/get/)
- [FastAPI OpenTelemetry Instrumentation](https://opentelemetry-python-contrib.readthedocs.io/en/latest/instrumentation/fastapi/fastapi.html)
- [OTLP Specification](https://opentelemetry.io/docs/specs/otlp/)
- [Loguru Documentation](https://loguru.readthedocs.io/)
