# Data Model: Uptrace Integration

**Feature**: 002-uptrace-integration
**Date**: 2025-10-24

## Overview

This document defines the data structures and configuration models for Uptrace tracing and logging integration. Since this feature involves observability instrumentation rather than application data, the "data model" focuses on configuration entities and telemetry metadata structures.

## Configuration Entities

### 1. UptraceConfig

**Purpose**: Centralized configuration for Uptrace connection and behavior

**Attributes**:

| Field | Type | Required | Default | Description | Validation |
|-------|------|----------|---------|-------------|------------|
| `uptrace_dsn` | `str` | Yes | - | Uptrace Data Source Name containing endpoint and auth token | Must match format: `https://<token>@<host>/<project>` |
| `uptrace_enabled` | `bool` | No | `True` | Master switch to enable/disable all tracing | - |
| `trace_sample_rate` | `float` | No | `1.0` | Percentage of traces to sample (0.0-1.0) | Must be between 0.0 and 1.0 inclusive |
| `log_level_filter` | `str` | No | `"WARNING"` | Minimum log severity to export | Must be one of: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `export_timeout_seconds` | `int` | No | `30` | Timeout for OTLP export operations | Must be positive integer |
| `export_max_batch_size` | `int` | No | `512` | Maximum spans/logs per batch export | Must be positive integer |
| `service_name` | `str` | No | `"datasethub-backend"` | Service identifier in traces | Non-empty string |
| `deployment_environment` | `str` | Yes | - | Environment name (development, staging, production) | Must be one of: `development`, `staging`, `production` |

**Lifecycle**: Loaded once at application startup, immutable during runtime

**State Transitions**: N/A (configuration is static)

**Example**:
```python
{
    "uptrace_dsn": "https://abc123@uptrace.dev/1",
    "uptrace_enabled": True,
    "trace_sample_rate": 1.0,
    "log_level_filter": "WARNING",
    "export_timeout_seconds": 30,
    "export_max_batch_size": 512,
    "service_name": "datasethub-backend",
    "deployment_environment": "production"
}
```

### 2. TraceContext

**Purpose**: Runtime trace context propagated through request lifecycle

**Attributes**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `trace_id` | `str` | Yes | Unique identifier for the entire trace (128-bit hex string) |
| `span_id` | `str` | Yes | Unique identifier for current span (64-bit hex string) |
| `parent_span_id` | `str` | No | Span ID of parent operation (for nested spans) |
| `trace_flags` | `int` | Yes | Sampling decision and other flags (8-bit integer) |

**Lifecycle**: Created at request start, propagated through all operations, exported at request end

**Relationships**: One TraceContext per HTTP request; multiple Spans belong to one Trace

**Example**:
```python
{
    "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
    "span_id": "00f067aa0ba902b7",
    "parent_span_id": None,  # Root span
    "trace_flags": 1  # Sampled
}
```

### 3. SpanData

**Purpose**: Structured representation of a single operation within a trace

**Attributes**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `str` | Yes | Human-readable operation name (e.g., "GET /api/v1/datasets") |
| `start_time` | `datetime` | Yes | Operation start timestamp (UTC) |
| `end_time` | `datetime` | Yes | Operation end timestamp (UTC) |
| `status_code` | `int` | Yes | HTTP status code or operation result |
| `attributes` | `dict[str, Any]` | Yes | Key-value metadata (method, path, user_id, etc.) |
| `events` | `list[SpanEvent]` | No | Timeline events (exceptions, logs) within span |
| `links` | `list[SpanLink]` | No | References to related traces |

**Validation Rules**:
- `end_time` must be >= `start_time`
- `name` must not be empty
- `status_code` must match HTTP status code range (100-599) for HTTP spans

**Example**:
```python
{
    "name": "GET /api/v1/datasets",
    "start_time": "2025-10-24T12:00:00.000Z",
    "end_time": "2025-10-24T12:00:00.123Z",
    "status_code": 200,
    "attributes": {
        "http.method": "GET",
        "http.route": "/api/v1/datasets",
        "http.status_code": 200,
        "net.host.name": "api.datasethub.com",
        "user.id": "user-123"
    },
    "events": [],
    "links": []
}
```

### 4. LogRecord

**Purpose**: Structured log entry with trace correlation

**Attributes**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `timestamp` | `datetime` | Yes | Log entry timestamp (UTC) |
| `severity` | `str` | Yes | Log level (WARNING, ERROR, CRITICAL per FR-011) |
| `message` | `str` | Yes | Log message text |
| `trace_id` | `str` | No | Associated trace ID for correlation |
| `span_id` | `str` | No | Associated span ID for correlation |
| `attributes` | `dict[str, Any]` | No | Contextual metadata (file, line, function, etc.) |

**Validation Rules**:
- `severity` must be WARNING or above (per clarification Q1)
- `message` must not be empty
- If `trace_id` provided, must be valid 128-bit hex string

**Example**:
```python
{
    "timestamp": "2025-10-24T12:00:00.100Z",
    "severity": "ERROR",
    "message": "Failed to connect to S3 bucket",
    "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
    "span_id": "00f067aa0ba902b7",
    "attributes": {
        "file": "storage.py",
        "line": 123,
        "function": "upload_file",
        "bucket_name": "datasets"
    }
}
```

### 5. SpanEvent

**Purpose**: Represents a point-in-time event within a span (typically exceptions)

**Attributes**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `str` | Yes | Event name (e.g., "exception") |
| `timestamp` | `datetime` | Yes | Event occurrence time |
| `attributes` | `dict[str, Any]` | Yes | Event-specific data (exception type, message, stacktrace) |

**Example** (Exception Event):
```python
{
    "name": "exception",
    "timestamp": "2025-10-24T12:00:00.100Z",
    "attributes": {
        "exception.type": "ValueError",
        "exception.message": "Invalid dataset ID",
        "exception.stacktrace": "Traceback (most recent call last):\n  File..."
    }
}
```

## Entity Relationships

```text
UptraceConfig (1)
    ↓ configures
TracingSystem (1)
    ↓ creates
TraceContext (many)
    ↓ contains
SpanData (many)
    ↓ contains
SpanEvent (many)

LogRecord (many)
    ↓ references (optional)
TraceContext (1)
```

**Relationship Descriptions**:

1. **UptraceConfig → TracingSystem**: One-to-one. Configuration loaded once at startup.
2. **TracingSystem → TraceContext**: One-to-many. System creates one TraceContext per HTTP request.
3. **TraceContext → SpanData**: One-to-many. A trace contains multiple spans (request → handler → DB query, etc.)
4. **SpanData → SpanEvent**: One-to-many. A span can have zero or more events (exceptions, annotations).
5. **LogRecord → TraceContext**: Many-to-one (optional). Logs may reference a trace for correlation, but can exist independently.

## State Machines

### Span Lifecycle

```text
[Created] → [Started] → [Active] → [Ended] → [Exported]
                          ↓
                    [record_exception()]
                          ↓
                      [ERROR status]
```

**States**:
- **Created**: Span object instantiated, not yet started
- **Started**: `start_time` recorded, span becomes current context
- **Active**: Operations executing, events can be recorded
- **Ended**: `end_time` recorded, span immutable
- **Exported**: Span sent to Uptrace via OTLP

**Transitions**:
- `span.start()` → Created to Started
- Request processing → Started to Active
- `span.record_exception()` → Adds ERROR status (stays Active)
- `span.end()` → Active to Ended
- BatchSpanProcessor → Ended to Exported

### Tracing System Lifecycle

```text
[Uninitialized] → [Initializing] → [Ready] → [Exporting] → [Shutdown]
                                      ↓          ↑
                                      └──────────┘
                                    (continuous export)
```

**States**:
- **Uninitialized**: Application starting, config not loaded
- **Initializing**: Loading config, setting up OTLP exporter, instrumenting FastAPI
- **Ready**: Accepting traces/logs, exporting in background
- **Exporting**: Batch export in progress (non-blocking)
- **Shutdown**: Flushing remaining spans/logs, closing connections

**Transitions**:
- Application startup → Uninitialized to Initializing
- Config validated + exporter connected → Initializing to Ready
- Timer triggers (every 5s) → Ready to Exporting (and back)
- Application shutdown → Ready to Shutdown

## Validation Rules Summary

**Global Constraints**:
- All timestamps must be UTC timezone
- All IDs (trace_id, span_id) must be hex strings of specified bit length
- No null/empty required fields
- No sensitive data in attributes (per clarification Q2 - developer responsibility)

**Configuration Constraints**:
- `uptrace_dsn` must be valid URL with authentication token
- `trace_sample_rate` must be 0.0 ≤ rate ≤ 1.0
- `deployment_environment` must be whitelisted value (dev/staging/prod)

**Runtime Constraints**:
- Span `end_time` ≥ `start_time`
- Log `severity` ≥ WARNING (per FR-011)
- Trace export timeout must not exceed `export_timeout_seconds`

## Volume Estimates

**Per Request**:
- 1 TraceContext
- 1-10 SpanData (depends on operations: DB queries, external APIs, etc.)
- 0-5 LogRecord (only warnings/errors)

**Daily Volume** (assuming 1000 req/hour, 10% error rate):
- Traces: ~24,000
- Spans: ~240,000 (avg 10 spans/trace)
- Logs: ~14,400 (avg 0.6 logs/request @ warning+)

**Storage Implications**:
- Uptrace handles retention (SC-006: minimum 7 days)
- Sampling can reduce volume if needed (FR-007)
