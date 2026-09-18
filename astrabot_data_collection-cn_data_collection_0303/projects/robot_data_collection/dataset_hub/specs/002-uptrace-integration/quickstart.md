# Quickstart: Uptrace Integration

**Feature**: 002-uptrace-integration
**Date**: 2025-10-24
**Audience**: Developers setting up local development environment

## Prerequisites

- Docker and Docker Compose installed
- Python 3.10.13 (strictly <3.11)
- Existing datasethub_backend codebase
- Basic understanding of distributed tracing concepts

## Local Setup (5 minutes)

### Step 1: Configure Backend Environment Variables

**Note**: This setup uses a shared development Uptrace server - no local Docker containers required!

Create or update `datasethub_backend/.env`:

```bash
# Uptrace Configuration - Shared Development Server
UPTRACE_DSN=http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317
UPTRACE_DEPLOYMENT_ENVIRONMENT=development
UPTRACE_ENABLED=true
UPTRACE_TRACE_SAMPLE_RATE=1.0
UPTRACE_LOG_LEVEL_FILTER=WARNING
```

**Note**: This DSN connects to a shared development Uptrace server via Tailscale network. Ensure you have Tailscale running and access to the `tail44e147.ts.net` network.

### Step 2: Install OpenTelemetry Dependencies

Update `datasethub_backend/pyproject.toml`:

```toml
dependencies = [
    # ... existing dependencies ...
    "opentelemetry-api>=1.20.0",
    "opentelemetry-sdk>=1.20.0",
    "opentelemetry-instrumentation-fastapi>=0.41b0",
    "opentelemetry-exporter-otlp-proto-grpc>=1.20.0",
]
```

Install dependencies:
```bash
cd datasethub_backend
pip install -e .
```

### Step 3: Verify Installation

Start the backend:
```bash
cd datasethub_backend
python -m uvicorn src.datasethub_backend.main:app --reload
```

Expected startup logs:
```
[STARTUP] Initializing Uptrace tracing...
[STARTUP] Connected to Uptrace at uptrace.tail44e147.ts.net:4317
[STARTUP] Tracing enabled with 100% sampling
[STARTUP] DatasetHub backend starting...
```

Make a test request:
```bash
curl http://localhost:8000/health
```

### Step 4: View Traces in Uptrace UI

1. Open browser to Uptrace web UI (URL provided by team)
2. Navigate to "Traces" section
3. Filter by service: "datasethub-backend"
4. You should see the `/health` request trace

Expected trace details:
- **Service**: datasethub-backend
- **Operation**: GET /health
- **Duration**: ~1-10ms
- **Status**: OK (200)

**Note**: All team members share the same Uptrace instance, so you may see traces from other developers. Use the service name filter and timestamp to find your traces.

## Testing Trace Export

### Generate Sample Traces

```bash
# Make multiple API requests
for i in {1..10}; do
  curl http://localhost:8000/health
  curl http://localhost:8000/docs
  sleep 0.5
done
```

### Verify in Uptrace UI

1. Refresh Uptrace UI
2. Navigate to "Traces" → filter by:
   - Service: "datasethub-backend"
   - Time range: last 5 minutes
3. You should see 20 traces (10 /health + 10 /docs)
4. Click on a trace to see:
   - Request duration
   - HTTP method, path, status code
   - Span timeline

### Test Error Tracking

Trigger an error (if error endpoint exists):
```bash
curl http://localhost:8000/non-existent-endpoint
# Expected: 404 Not Found
```

In Uptrace UI:
- Trace should be marked with ERROR status
- Error details should include:
  - Exception type: HTTPException
  - Status code: 404
  - Message: "Not Found"

## Testing Log Export

### Generate Sample Logs

```python
# In Python shell or add to any endpoint temporarily
from loguru import logger

logger.warning("This is a warning log")
logger.error("This is an error log")
logger.debug("This is a debug log (should not appear in Uptrace)")
```

### Verify in Uptrace UI

1. Navigate to "Logs" section in Uptrace UI
2. You should see:
   - ✅ Warning log
   - ✅ Error log
   - ❌ Debug log (filtered out per FR-011)

## Testing Graceful Degradation

### Scenario: Uptrace Server Unavailable

1. Temporarily disable tracing in `.env`:
```bash
UPTRACE_ENABLED=false
```

2. Restart backend and make API requests:
```bash
curl http://localhost:8000/health
# Expected: Still returns 200 OK (no errors, no traces sent)
```

3. Re-enable tracing:
```bash
UPTRACE_ENABLED=true
```

4. Restart backend and verify traces resume:
```bash
curl http://localhost:8000/health
# Check Uptrace UI - new traces should appear
```

**Note**: To test actual network failures (Uptrace server unreachable), you would need to disconnect from Tailscale network temporarily. The application should continue functioning with logged warnings about export failures.

## Configuration Testing

### Test Different Sampling Rates

Edit `.env`:
```bash
UPTRACE_TRACE_SAMPLE_RATE=0.1  # 10% sampling
```

Restart backend and make 100 requests:
```bash
for i in {1..100}; do curl -s http://localhost:8000/health > /dev/null; done
```

Check Uptrace UI - you should see ~10 traces (10% of 100).

### Test Log Level Filtering

Edit `.env`:
```bash
UPTRACE_LOG_LEVEL_FILTER=ERROR  # Only errors and above
```

Restart backend and generate logs:
```python
logger.warning("Warning")  # Should NOT appear in Uptrace
logger.error("Error")      # Should appear in Uptrace
```

### Disable Tracing

Edit `.env`:
```bash
UPTRACE_ENABLED=false
```

Restart backend - no traces should be sent to Uptrace (but app still works).

## Performance Testing

### Measure Tracing Overhead

**Without tracing** (baseline):
```bash
# Disable tracing
UPTRACE_ENABLED=false python -m uvicorn src.datasethub_backend.main:app

# Run load test
locust -f locustfile.py --headless -u 100 -r 10 -t 1m --host http://localhost:8000
# Note: Median response time
```

**With tracing** (FR-003 requires <5% overhead):
```bash
# Enable tracing
UPTRACE_ENABLED=true python -m uvicorn src.datasethub_backend.main:app

# Run same load test
locust -f locustfile.py --headless -u 100 -r 10 -t 1m --host http://localhost:8000
# Note: Median response time
```

**Validation**:
```
Overhead % = ((tracing_time - baseline_time) / baseline_time) * 100
Expected: < 5%
```

## Troubleshooting

### Issue: "UPTRACE_DSN is required but not set"

**Solution**: Ensure `.env` file exists in `datasethub_backend/` directory with valid UPTRACE_DSN.

---

### Issue: "Failed to connect to Uptrace server"

**Check**:
1. Tailscale is running: `tailscale status`
2. Can reach Uptrace host: `ping uptrace.tail44e147.ts.net`
3. Port 4317 is accessible: `telnet uptrace.tail44e147.ts.net 4317`
4. DSN format is correct in `.env`

**Solution**:
```bash
# Ensure Tailscale is connected
tailscale status

# Check network connectivity
ping uptrace.tail44e147.ts.net

# Verify DSN in .env matches:
# http://MKYAKjG3awj-gXpMXafmKQ@uptrace.tail44e147.ts.net?grpc=4317
```

---

### Issue: "No traces appearing in Uptrace UI"

**Check**:
1. Tracing is enabled: `UPTRACE_ENABLED=true`
2. Sampling rate is not 0: `UPTRACE_TRACE_SAMPLE_RATE=1.0`
3. Wait 10 seconds for export (traces are batched)

**Debug**:
```bash
# Enable debug logging
export OTEL_LOG_LEVEL=DEBUG
python -m uvicorn src.datasethub_backend.main:app
# Check logs for "Exporting spans" messages
```

---

### Issue: "Traces appear but no logs"

**Check**:
1. Log level filter: `UPTRACE_LOG_LEVEL_FILTER=WARNING`
2. Logs are at warning+ severity: `logger.warning()` not `logger.info()`

**Test**:
```python
# In any endpoint
logger.error("Test error log")
# Should appear in Uptrace within 30 seconds
```

---

### Issue: "Tracing slowing down requests significantly"

**Check**:
1. Batch size too small: Increase `UPTRACE_EXPORT_MAX_BATCH_SIZE=1000`
2. Timeout too long: Reduce `UPTRACE_EXPORT_TIMEOUT_SECONDS=10`
3. Network latency to Uptrace server

**Solution**:
```bash
# Reduce sampling during development
UPTRACE_TRACE_SAMPLE_RATE=0.1
```

## Next Steps

After successful local setup:

1. **Run Tests**: `pytest tests/integration/test_tracing_export.py`
2. **Review Configuration**: See [environment-variables.md](./contracts/environment-variables.md)
3. **Understand Data Model**: See [data-model.md](./data-model.md)
4. **Production Setup**: See production deployment section (added during implementation)

## Production Deployment Notes

**For production**:
- Use dedicated production Uptrace instance (separate from dev/staging)
- HTTPS DSN with valid SSL certificate (not HTTP as in dev)
- Secure token storage (Vault, AWS Secrets Manager)
- Adjust sampling rate based on traffic volume
- Monitor Uptrace storage usage (7-day retention minimum per SC-006)
- Different service names per environment to separate traces

**Example production DSN**:
```bash
UPTRACE_DSN=https://prod_token_secure123@uptrace.production.company.com/prod-datasethub
UPTRACE_DEPLOYMENT_ENVIRONMENT=production
UPTRACE_SERVICE_NAME=datasethub-backend-prod
```

## Development Environment Setup

**Prerequisites for Development**:
- Tailscale installed and authenticated
- Access to `tail44e147.ts.net` network
- Network connectivity to shared Uptrace server

**Tailscale Setup** (if not already configured):
```bash
# Install Tailscale (Linux)
curl -fsSL https://tailscale.com/install.sh | sh

# Authenticate
sudo tailscale up

# Verify connectivity
tailscale status
ping uptrace.tail44e147.ts.net
```

## References

- [Uptrace Documentation](https://uptrace.dev/get/)
- [OpenTelemetry Python Docs](https://opentelemetry.io/docs/instrumentation/python/)
- [Feature Specification](./spec.md)
- [Implementation Plan](./plan.md)
