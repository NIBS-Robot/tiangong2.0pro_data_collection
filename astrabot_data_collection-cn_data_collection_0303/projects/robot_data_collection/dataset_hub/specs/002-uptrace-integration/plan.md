# Implementation Plan: Uptrace Application Tracing

**Branch**: `002-uptrace-integration` | **Date**: 2025-10-24 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/002-uptrace-integration/spec.md`

## Summary

Integrate Uptrace observability platform to provide distributed tracing and centralized logging for the FastAPI backend. This enables real-time monitoring of API request performance, error tracking with full context, and historical performance analysis. The implementation will instrument the existing FastAPI application to send traces and logs to a self-hosted Uptrace server using OpenTelemetry standards.

## Technical Context

**Language/Version**: Python 3.10.13 (strictly <3.11 per pyproject.toml)
**Primary Dependencies**:
- FastAPI 0.104.0+ (existing)
- OpenTelemetry SDK for Python (new: opentelemetry-api, opentelemetry-sdk, opentelemetry-instrumentation-fastapi)
- OpenTelemetry OTLP Exporter (new: opentelemetry-exporter-otlp-proto-grpc)
- Loguru 0.7.3+ (existing, will integrate with OpenTelemetry)
**Storage**: N/A (traces/logs sent to external Uptrace server via OTLP protocol)
**Testing**: pytest (existing), integration tests for tracing instrumentation
**Target Platform**: Linux server (Docker deployment)
**Project Type**: Web application (FastAPI backend + Next.js frontend)
**Performance Goals**:
- Tracing overhead <5% latency impact on API requests
- Trace visibility within 10 seconds
- Log delivery within 30 seconds
**Constraints**:
- Must not block request processing (async export)
- Must gracefully handle Uptrace unavailability
- 100% trace sampling by default (configurable)
- Warning-level and above logs only
**Scale/Scope**: Backend instrumentation only (frontend out of scope per clarifications)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

### I. Test-First Development ✅ PASS

**Assessment**: TDD will be applied appropriately for this feature.

- **Contract Tests**: Configuration validation for Uptrace connection settings
- **Integration Tests**: Verify traces/logs appear in Uptrace, test graceful degradation when Uptrace unavailable
- **Unit Tests**: Test sampling logic, log filtering by severity level
- **Rationale**: Observability infrastructure is critical for production monitoring. Tests ensure tracing doesn't break request handling and works correctly under failure conditions.

### II. Backend-First API Contracts ✅ PASS (N/A)

**Assessment**: No new API endpoints introduced by this feature.

- Tracing is transparent middleware instrumentation
- No frontend API contract changes required
- Configuration exposed via environment variables only

### III. Integration Testing for Data Flows ✅ PASS

**Assessment**: Integration tests mandatory for:

- Trace export to Uptrace server (verify OTLP protocol communication)
- Log export with severity filtering (warning+ only)
- Request lifecycle tracing (startup → request → shutdown)
- Graceful degradation when Uptrace unavailable (traces dropped, app continues)
- Sampling configuration (100% default, configurable rates)

### IV. Isolated Development Environments ⚠️ MODIFIED

**Assessment**: Development environment uses shared Uptrace server (intentional deviation):

- Shared development Uptrace server via Tailscale (not local Docker)
- Configuration via .env (UPTRACE_DSN, sampling rates, log levels)
- **Rationale for shared approach**: Faster setup, lower resource usage, team visibility
- **Isolation maintained via**: Service name filtering, separate production instance
- **Offline capability**: `UPTRACE_ENABLED=false` for local development without network
- CI/CD will use mock/test Uptrace endpoint

### V. Code Quality Gates ✅ PASS

**Assessment**: Standard quality gates apply:

- **Linting**: Ruff configuration exists (pyproject.toml)
- **Type Checking**: Type hints required for all tracing functions
- **Test Coverage**: Target 80% for tracing logic, 60% overall
- **Security**: Uptrace DSN (containing auth token) stored in .env, never committed
- **Performance**: Locust load tests will verify <5% overhead requirement
- **Documentation**: Document Uptrace setup, configuration options, troubleshooting

### VI. Observability and Debugging ✅ PASS

**Assessment**: This feature IS observability infrastructure.

- Integration with existing Loguru logging (export to Uptrace)
- Structured trace context (trace_id, span_id) for request correlation
- Error reporting includes full stack traces (FR-003)
- Health checks will include tracing system status

**Overall Gate Status**: ✅ PASS with justification - One principle modified with valid rationale (shared dev server).

## Project Structure

### Documentation (this feature)

```text
specs/002-uptrace-integration/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output (OpenTelemetry patterns, Uptrace integration)
├── data-model.md        # Phase 1 output (tracing configuration model)
├── quickstart.md        # Phase 1 output (local Uptrace setup, testing guide)
├── contracts/           # Phase 1 output (configuration schema, environment variables)
└── tasks.md             # Phase 2 output (/speckit.tasks command - NOT created yet)
```

### Source Code (repository root)

```text
datasethub_backend/
├── src/datasethub_backend/
│   ├── main.py                    # Add tracing middleware initialization
│   ├── config.py                  # Add Uptrace configuration settings
│   ├── tracing/                   # NEW: Tracing infrastructure module
│   │   ├── __init__.py
│   │   ├── config.py              # Uptrace/OTLP configuration
│   │   ├── instrumentation.py    # OpenTelemetry setup, FastAPI instrumentation
│   │   ├── logging.py             # Loguru → OpenTelemetry bridge
│   │   └── sampling.py            # Trace sampling logic
│   ├── routers.py                 # No changes (auto-instrumented)
│   └── performance_middleware.py  # May need coordination with tracing
└── tests/
    ├── integration/
    │   ├── test_tracing_export.py      # Verify traces sent to Uptrace
    │   ├── test_logging_export.py      # Verify logs sent to Uptrace
    │   └── test_graceful_degradation.py # Test Uptrace unavailable scenario
    └── unit/
        ├── test_sampling.py             # Test sampling logic
        └── test_log_filtering.py        # Test log severity filtering

.env.example                # Add UPTRACE_DSN (shared dev server), sampling, log level config
README.md                   # Update with Tailscale prerequisite for development
```

**Structure Decision**: Web application structure selected (existing FastAPI backend + Next.js frontend). New `tracing/` module added to backend to encapsulate all observability logic. This keeps tracing concerns isolated and testable while integrating cleanly with existing FastAPI middleware chain.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Shared dev Uptrace (violates Principle IV: Isolated Environments) | Faster onboarding (5 min vs 10+ min), lower resource usage, team trace visibility for collaboration | Local Docker Uptrace per developer would require: 1) ClickHouse container (high memory), 2) Uptrace container, 3) Volume management, 4) Increased setup complexity. Shared approach maintains isolation via service name filtering and separate production instance. |
