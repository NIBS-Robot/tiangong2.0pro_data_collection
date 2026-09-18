# Environment Variables Contract

**Feature**: 002-uptrace-integration
**Date**: 2025-10-24

## Overview

This document defines the environment variable contract for configuring Uptrace tracing and logging. All variables follow the `UPTRACE_` prefix convention.

## Required Variables

### UPTRACE_DSN

**Description**: Uptrace Data Source Name containing endpoint URL, authentication token, and project ID

**Format**: `https://<token>@<host>/<project_id>`

**Example**:
```bash
UPTRACE_DSN=https://abc123def456@uptrace.dev/1
```

**Validation**:
- Must be valid HTTPS URL
- Must contain authentication token in URL format
- Must include project ID as path component

**Security**: This value contains sensitive authentication credentials. Never commit to version control.

---

### UPTRACE_DEPLOYMENT_ENVIRONMENT

**Description**: Deployment environment identifier for trace metadata

**Allowed Values**: `development`, `staging`, `production`

**Example**:
```bash
UPTRACE_DEPLOYMENT_ENVIRONMENT=production
```

**Validation**:
- Must be exactly one of the allowed values
- Case-sensitive

---

## Optional Variables

### UPTRACE_ENABLED

**Description**: Master switch to enable/disable all tracing and logging

**Type**: Boolean

**Default**: `true`

**Example**:
```bash
UPTRACE_ENABLED=false  # Disable tracing for local debugging
```

**Validation**:
- Accepts: `true`, `false`, `1`, `0`, `yes`, `no` (case-insensitive)

---

### UPTRACE_TRACE_SAMPLE_RATE

**Description**: Percentage of traces to sample (0.0 to 1.0)

**Type**: Float

**Default**: `1.0` (100% sampling per clarification Q3)

**Example**:
```bash
UPTRACE_TRACE_SAMPLE_RATE=0.1  # Sample 10% of traces
```

**Validation**:
- Must be number between 0.0 and 1.0 inclusive
- 0.0 = no traces sampled, 1.0 = all traces sampled

---

### UPTRACE_LOG_LEVEL_FILTER

**Description**: Minimum log severity level to export to Uptrace

**Type**: String (enum)

**Default**: `WARNING` (per clarification Q1)

**Allowed Values**: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`

**Example**:
```bash
UPTRACE_LOG_LEVEL_FILTER=ERROR  # Only send ERROR and CRITICAL logs
```

**Validation**:
- Must be one of the allowed values
- Case-insensitive (will be uppercased)

---

### UPTRACE_EXPORT_TIMEOUT_SECONDS

**Description**: Timeout for OTLP export operations in seconds

**Type**: Integer

**Default**: `30`

**Range**: 1 to 300

**Example**:
```bash
UPTRACE_EXPORT_TIMEOUT_SECONDS=60
```

**Validation**:
- Must be positive integer
- Recommended: 10-60 seconds for production

---

### UPTRACE_EXPORT_MAX_BATCH_SIZE

**Description**: Maximum number of spans/logs per batch export

**Type**: Integer

**Default**: `512`

**Range**: 1 to 10000

**Example**:
```bash
UPTRACE_EXPORT_MAX_BATCH_SIZE=1000
```

**Validation**:
- Must be positive integer
- Higher values = more efficient but higher memory usage

---

### UPTRACE_SERVICE_NAME

**Description**: Service identifier in traces and logs

**Type**: String

**Default**: `datasethub-backend`

**Example**:
```bash
UPTRACE_SERVICE_NAME=datasethub-api-v2
```

**Validation**:
- Length: 1-255 characters
- Allowed characters: alphanumeric, dash, underscore
- Pattern: `^[a-zA-Z0-9-_]+$`

---

## Complete Example Configuration

### Development Environment (.env)

```bash
# Required - Shared Development Uptrace Server (via Tailscale)
UPTRACE_DSN=http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317
UPTRACE_DEPLOYMENT_ENVIRONMENT=development

# Optional (with defaults shown)
UPTRACE_ENABLED=true
UPTRACE_TRACE_SAMPLE_RATE=1.0
UPTRACE_LOG_LEVEL_FILTER=WARNING
UPTRACE_EXPORT_TIMEOUT_SECONDS=30
UPTRACE_EXPORT_MAX_BATCH_SIZE=512
UPTRACE_SERVICE_NAME=datasethub-backend
```

### Production Environment (.env.production)

```bash
# Required
UPTRACE_DSN=https://prod_token_xyz789@uptrace.company.com/prod-project
UPTRACE_DEPLOYMENT_ENVIRONMENT=production

# Optional (production tuning)
UPTRACE_ENABLED=true
UPTRACE_TRACE_SAMPLE_RATE=1.0  # 100% sampling for production monitoring
UPTRACE_LOG_LEVEL_FILTER=WARNING  # Warning and above only
UPTRACE_EXPORT_TIMEOUT_SECONDS=30
UPTRACE_EXPORT_MAX_BATCH_SIZE=1000  # Higher for production traffic
UPTRACE_SERVICE_NAME=datasethub-backend
```

### Disabled/Testing Configuration

```bash
# Disable tracing entirely
UPTRACE_ENABLED=false
UPTRACE_DSN=http://dummy@dummy.example.com/test  # Still required but unused when disabled
UPTRACE_DEPLOYMENT_ENVIRONMENT=development
```

## Environment Variable Loading

**Loading Order** (via pydantic-settings):
1. Environment variables (highest priority)
2. `.env` file in current directory
3. Default values in code (lowest priority)

**Override Example**:
```bash
# .env file has UPTRACE_TRACE_SAMPLE_RATE=1.0
# Override from command line:
UPTRACE_TRACE_SAMPLE_RATE=0.1 python -m uvicorn main:app
```

## Validation Behavior

**On Startup**:
- All variables are validated against schema
- Missing required variables → application fails to start with clear error message
- Invalid format/range → application fails to start with validation error
- Invalid optional variables → use default value and log warning

**Error Messages**:
```python
# Missing required variable
ConfigValidationError: UPTRACE_DSN is required but not set

# Invalid format
ConfigValidationError: UPTRACE_DSN must match pattern https://<token>@<host>/<project>

# Out of range
ConfigValidationError: UPTRACE_TRACE_SAMPLE_RATE must be between 0.0 and 1.0, got 1.5

# Invalid enum
ConfigValidationError: UPTRACE_LOG_LEVEL_FILTER must be one of [DEBUG, INFO, WARNING, ERROR, CRITICAL], got TRACE
```

## Security Considerations

**Sensitive Variables**:
- `UPTRACE_DSN` contains authentication token → NEVER commit to git
- Add to `.gitignore`: `.env`, `.env.local`, `.env.*.local`
- Use secrets management in production (Vault, AWS Secrets Manager, etc.)

**Least Privilege**:
- Uptrace token should have minimal permissions (write traces/logs only)
- Separate tokens for dev/staging/prod environments
- Rotate tokens periodically

**Audit Trail**:
- Log configuration on startup (mask sensitive values)
- Example: `UPTRACE_DSN=https://***@uptrace.dev/1 (masked)`
