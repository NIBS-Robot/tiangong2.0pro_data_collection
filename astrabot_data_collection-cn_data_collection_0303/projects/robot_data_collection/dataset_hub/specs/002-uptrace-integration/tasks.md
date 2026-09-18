# Tasks: Uptrace Application Tracing

**Input**: Design documents from `/specs/002-uptrace-integration/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Tests**: Integration tests and unit tests are included per Constitution Principle I (Test-First Development)

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

Backend-only feature: `datasethub_backend/src/datasethub_backend/`, `datasethub_backend/tests/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and OpenTelemetry dependencies

- [ ] T001 Add OpenTelemetry dependencies to datasethub_backend/pyproject.toml (opentelemetry-api>=1.20.0, opentelemetry-sdk>=1.20.0, opentelemetry-instrumentation-fastapi>=0.41b0, opentelemetry-exporter-otlp-proto-grpc>=1.20.0)
- [ ] T002 [P] Create tracing module directory structure in datasethub_backend/src/datasethub_backend/tracing/ with __init__.py
- [ ] T003 [P] Add Uptrace configuration variables to datasethub_backend/.env.example (UPTRACE_DSN, UPTRACE_DEPLOYMENT_ENVIRONMENT, UPTRACE_ENABLED, etc.)
- [ ] T004 [P] Update datasethub_backend/README.md with Tailscale prerequisite and Uptrace setup instructions

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core tracing infrastructure that MUST be complete before ANY user story can be implemented

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [ ] T005 Implement UptraceConfig Pydantic model in datasethub_backend/src/datasethub_backend/tracing/config.py with all configuration fields (uptrace_dsn, trace_sample_rate, log_level_filter, etc.)
- [ ] T006 Create trace sampling logic in datasethub_backend/src/datasethub_backend/tracing/sampling.py (TraceIdRatioBased sampler with configurable rate)
- [ ] T007 Implement OpenTelemetry trace provider setup in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (setup_trace_provider(), create BatchSpanProcessor, OTLP exporter)
- [ ] T008 Implement Loguru to OpenTelemetry bridge in datasethub_backend/src/datasethub_backend/tracing/logging.py (custom sink for log export with severity filtering)
- [ ] T009 Integrate tracing configuration into datasethub_backend/src/datasethub_backend/config.py (load UptraceConfig from environment)
- [ ] T010 Initialize tracing system in datasethub_backend/src/datasethub_backend/main.py lifespan function (call setup_trace_provider before app startup)

**Checkpoint**: Foundation ready - user story implementation can now begin in parallel

---

## Phase 3: User Story 1 - Real-time Request Monitoring (Priority: P1) 🎯 MVP

**Goal**: Enable real-time monitoring of all backend API requests with traces visible in Uptrace showing endpoint, duration, and status code

**Independent Test**: Make backend API requests (GET /health, GET /docs) and verify traces appear in Uptrace dashboard within 10 seconds with request metadata

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T011 [P] [US1] Create integration test for trace export in datasethub_backend/tests/integration/test_tracing_export.py (verify traces sent to Uptrace server via OTLP)
- [ ] T012 [P] [US1] Create unit test for sampling logic in datasethub_backend/tests/unit/test_sampling.py (verify 100% default rate, configurable sampling)
- [ ] T013 [P] [US1] Create unit test for configuration validation in datasethub_backend/tests/unit/test_tracing_config.py (validate DSN format, sample rate bounds, etc.)

### Implementation for User Story 1

- [ ] T014 [US1] Instrument FastAPI application with OpenTelemetry in datasethub_backend/src/datasethub_backend/main.py (call FastAPIInstrumentor.instrument_app(app) after tracing setup)
- [ ] T015 [US1] Add service name and environment metadata to trace provider in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (Resource with service.name, deployment.environment attributes)
- [ ] T016 [US1] Configure OTLP exporter endpoint from DSN in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (parse uptrace_dsn to extract gRPC endpoint)
- [ ] T017 [US1] Add startup logging for tracing initialization in datasethub_backend/src/datasethub_backend/main.py (log connection status, sampling rate, enabled/disabled state)
- [ ] T018 [US1] Verify traces for all existing endpoints appear in Uptrace (manual testing: /health, /docs, dataset endpoints, file endpoints)

**Checkpoint**: At this point, User Story 1 should be fully functional - all API requests generate traces in Uptrace with metadata (FR-001, FR-002, SC-001)

---

## Phase 4: User Story 2 - Error Tracking and Diagnostics (Priority: P2)

**Goal**: Capture and report errors in traces with full error details including exception type, message, and stack trace

**Independent Test**: Trigger various error conditions (404, 500, validation errors) and verify error traces appear in Uptrace with complete error context

### Tests for User Story 2

- [ ] T019 [P] [US2] Create integration test for error capture in datasethub_backend/tests/integration/test_error_tracing.py (verify exceptions recorded as span events with stack traces)
- [ ] T020 [P] [US2] Create unit test for exception recording in datasethub_backend/tests/unit/test_exception_capture.py (verify span.record_exception() called correctly)

### Implementation for User Story 2

- [ ] T021 [US2] Add global exception handler with trace integration in datasethub_backend/src/datasethub_backend/main.py (catch all exceptions, record with span.record_exception(), set span status to ERROR)
- [ ] T022 [US2] Add span error status for HTTP error codes in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (detect 4xx/5xx status codes, set span status accordingly)
- [ ] T023 [US2] Enhance exception handler to include request context in datasethub_backend/src/datasethub_backend/main.py (add request path, method, headers as span attributes on error)
- [ ] T024 [US2] Test error traces for various failure scenarios (404 not found, 500 internal error, validation errors, unhandled exceptions)

**Checkpoint**: User Stories 1 AND 2 should both work independently - errors are fully traced with context (FR-003, SC-002)

---

## Phase 5: User Story 3 - Historical Performance Analysis (Priority: P3)

**Goal**: Ensure trace data is retained and queryable for historical performance analysis over time

**Independent Test**: Generate API traffic over time period, query historical traces in Uptrace, verify data retention and ability to compare performance across time ranges

### Tests for User Story 3

- [ ] T025 [P] [US3] Create integration test for trace retention in datasethub_backend/tests/integration/test_trace_retention.py (verify traces queryable after 24+ hours)
- [ ] T026 [P] [US3] Create performance test for tracing overhead in datasethub_backend/tests/integration/test_tracing_performance.py (use Locust to verify <5% latency impact)

### Implementation for User Story 3

- [ ] T027 [US3] Configure batch export parameters for optimal performance in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (set export_max_batch_size=512, schedule_delay_millis=5000)
- [ ] T028 [US3] Add trace export timeout handling in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (set export_timeout from config, default 30s)
- [ ] T029 [US3] Verify historical traces are queryable in Uptrace UI (manual testing: generate traffic, wait 24+ hours, query by time range)
- [ ] T030 [US3] Run Locust load tests to validate <5% overhead requirement per SC-003 (compare baseline vs tracing enabled)

**Checkpoint**: All user stories should now be independently functional - traces retained for historical analysis (SC-006)

---

## Phase 6: Logging Integration

**Purpose**: Route application logs to Uptrace (FR-011)

- [ ] T031 [P] Create unit test for log filtering in datasethub_backend/tests/unit/test_log_filtering.py (verify only WARNING+ logs exported)
- [ ] T032 [P] Create integration test for log export in datasethub_backend/tests/integration/test_logging_export.py (verify logs appear in Uptrace within 30s)
- [ ] T033 Implement Loguru sink in datasethub_backend/src/datasethub_backend/tracing/logging.py (forward WARNING+ logs to OpenTelemetry LogEmitter)
- [ ] T034 Configure log level filter from environment in datasethub_backend/src/datasethub_backend/tracing/config.py (respect UPTRACE_LOG_LEVEL_FILTER)
- [ ] T035 Register Loguru sink in datasethub_backend/src/datasethub_backend/main.py lifespan function (add sink after tracing initialization)
- [ ] T036 Test log export for various severity levels (verify WARNING, ERROR, CRITICAL appear; DEBUG, INFO do not)

---

## Phase 7: Graceful Degradation

**Purpose**: Ensure system continues functioning when Uptrace unavailable (FR-006, SC-004)

- [ ] T037 Create integration test for graceful degradation in datasethub_backend/tests/integration/test_graceful_degradation.py (disable Uptrace, verify app still serves requests without errors)
- [ ] T038 Add error suppression for export failures in datasethub_backend/src/datasethub_backend/tracing/instrumentation.py (catch and log export exceptions without propagating)
- [ ] T039 Add startup resilience for invalid configuration in datasethub_backend/src/datasethub_backend/tracing/config.py (validate config, fall back to disabled if invalid)
- [ ] T040 Test application behavior with UPTRACE_ENABLED=false (verify no traces sent, app functions normally)
- [ ] T041 Test application behavior with invalid UPTRACE_DSN (verify app starts with warning, tracing disabled)

---

## Phase 8: Configuration & Documentation

**Purpose**: Complete configuration management and documentation

- [ ] T042 [P] Add configuration validation in datasethub_backend/src/datasethub_backend/tracing/config.py (validate DSN format, sample rate bounds 0.0-1.0, environment enum)
- [ ] T043 [P] Add health check endpoint enhancement in datasethub_backend/src/datasethub_backend/main.py (include tracing status in /health response)
- [ ] T044 [P] Create Uptrace setup guide in datasethub_backend/README.md (Tailscale setup, DSN configuration, testing instructions)
- [ ] T045 [P] Document environment variables in datasethub_backend/.env.example (add comments explaining each variable)
- [ ] T046 Update CLAUDE.md to document tracing feature usage and development workflow

---

## Phase 9: Polish & Cross-Cutting Concerns

**Purpose**: Final improvements and validation

- [ ] T047 [P] Add type hints to all tracing module functions in datasethub_backend/src/datasethub_backend/tracing/ (ensure mypy/pyright compliance)
- [ ] T048 [P] Run Ruff linting on tracing module and fix any issues
- [ ] T049 Verify all success criteria met (SC-001 through SC-007 per spec.md)
- [ ] T050 Run quickstart.md validation (follow quickstart guide, verify all steps work)
- [ ] T051 Performance profiling to confirm <5% overhead (run load tests with detailed metrics)
- [ ] T052 Security review of configuration handling (ensure DSN not logged, sensitive data not traced)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup (Phase 1) completion - BLOCKS all user stories
- **User Stories (Phase 3, 4, 5)**: All depend on Foundational (Phase 2) completion
  - User stories can then proceed in parallel (if staffed)
  - Or sequentially in priority order (P1 → P2 → P3)
- **Logging Integration (Phase 6)**: Depends on Foundational (Phase 2) completion
- **Graceful Degradation (Phase 7)**: Depends on User Story 1 (Phase 3) completion
- **Configuration & Documentation (Phase 8)**: Can start in parallel with user stories after Foundational
- **Polish (Phase 9)**: Depends on all previous phases being complete

### User Story Dependencies

- **User Story 1 (P1)**: Can start after Foundational (Phase 2) - No dependencies on other stories
- **User Story 2 (P2)**: Can start after Foundational (Phase 2) - Builds on US1 instrumentation but independently testable
- **User Story 3 (P3)**: Can start after Foundational (Phase 2) - Extends US1/US2 with performance validation

### Within Each User Story

- Tests MUST be written and FAIL before implementation (Constitution Principle I)
- Configuration before instrumentation
- Instrumentation before integration
- Core tracing before error handling before logging
- Story complete before moving to next priority

### Parallel Opportunities

- All Setup tasks marked [P] can run in parallel (T002, T003, T004)
- All tests for a user story marked [P] can run in parallel
  - User Story 1: T011, T012, T013
  - User Story 2: T019, T020
  - User Story 3: T025, T026
- Logging Integration tests (T031, T032) can run in parallel
- Configuration & Documentation tasks (T042-T046) can run in parallel
- Polish tasks (T047, T048) can run in parallel
- Once Foundational phase (Phase 2) completes, User Stories 1-3 AND Logging Integration can start in parallel (if team capacity allows)

---

## Parallel Example: User Story 1

```bash
# Launch all tests for User Story 1 together:
Task: "Create integration test for trace export in datasethub_backend/tests/integration/test_tracing_export.py"
Task: "Create unit test for sampling logic in datasethub_backend/tests/unit/test_sampling.py"
Task: "Create unit test for configuration validation in datasethub_backend/tests/unit/test_tracing_config.py"
```

---

## Parallel Example: Setup Phase

```bash
# Launch all parallelizable setup tasks together:
Task: "Create tracing module directory structure in datasethub_backend/src/datasethub_backend/tracing/"
Task: "Add Uptrace configuration variables to datasethub_backend/.env.example"
Task: "Update datasethub_backend/README.md with Tailscale prerequisite"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup (T001-T004)
2. Complete Phase 2: Foundational (T005-T010) - CRITICAL, blocks all stories
3. Complete Phase 3: User Story 1 (T011-T018)
4. **STOP and VALIDATE**: Test User Story 1 independently
   - Make API requests
   - Verify traces in Uptrace dashboard
   - Check endpoint metadata, duration, status codes
5. Deploy/demo if ready

**Deliverable**: Real-time request monitoring working end-to-end (FR-001, FR-002, SC-001)

### Incremental Delivery

1. **Foundation** (Phases 1-2): Setup + Core tracing infrastructure → T001-T010 complete
2. **MVP** (Phase 3): User Story 1 → Real-time monitoring working → Deploy/Demo
3. **Error Tracking** (Phase 4): User Story 2 → Error diagnostics working → Deploy/Demo
4. **Performance Analysis** (Phase 5): User Story 3 → Historical analysis validated → Deploy/Demo
5. **Logging** (Phase 6): Log export working → Deploy/Demo
6. **Resilience** (Phase 7): Graceful degradation verified → Deploy/Demo
7. **Polish** (Phases 8-9): Documentation + Final validation → Production ready

Each phase adds value without breaking previous phases.

### Parallel Team Strategy

With multiple developers:

1. **Team completes Setup + Foundational together** (Phases 1-2)
2. **Once Foundational is done**, assign in parallel:
   - Developer A: User Story 1 (Phase 3) - T011-T018
   - Developer B: User Story 2 (Phase 4) - T019-T024
   - Developer C: Logging Integration (Phase 6) - T031-T036
   - Developer D: Configuration & Documentation (Phase 8) - T042-T046
3. Stories complete and integrate independently
4. Reconvene for User Story 3 (Phase 5), Graceful Degradation (Phase 7), and Polish (Phase 9)

---

## Task Summary

**Total Tasks**: 52

**Tasks by Phase**:
- Phase 1 (Setup): 4 tasks
- Phase 2 (Foundational): 6 tasks (BLOCKING)
- Phase 3 (User Story 1): 8 tasks (3 tests + 5 implementation)
- Phase 4 (User Story 2): 6 tasks (2 tests + 4 implementation)
- Phase 5 (User Story 3): 6 tasks (2 tests + 4 implementation)
- Phase 6 (Logging Integration): 6 tasks (2 tests + 4 implementation)
- Phase 7 (Graceful Degradation): 5 tasks (1 test + 4 implementation)
- Phase 8 (Configuration & Documentation): 5 tasks
- Phase 9 (Polish): 6 tasks

**Parallel Opportunities**: 18 tasks marked [P] can run in parallel within their phases

**Independent Tests per Story**:
- User Story 1: Can be tested by making API requests and verifying traces in Uptrace
- User Story 2: Can be tested by triggering errors and verifying error traces
- User Story 3: Can be tested by generating traffic and querying historical data

**Suggested MVP Scope**: Phases 1-3 (T001-T018) = Real-time request monitoring working

---

## Notes

- [P] tasks = different files, no dependencies within phase
- [Story] label maps task to specific user story for traceability
- Each user story is independently completable and testable
- Tests written FIRST per Constitution Principle I (Test-First Development)
- Commit after each task or logical group
- Stop at any checkpoint to validate story independently
- All tasks follow strict checklist format: `- [ ] [ID] [P?] [Story?] Description with file path`
