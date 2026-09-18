<!--
Sync Impact Report:
Version: 0.0.0 → 1.0.0
Change Type: MAJOR (Initial constitution creation)
Modified Principles: N/A (new document)
Added Sections:
  - Core Principles (6 principles)
  - Development Workflow
  - Code Quality Standards
  - Governance
Templates Requiring Updates:
  - ✅ plan-template.md (reviewed - Constitution Check section aligns)
  - ✅ spec-template.md (reviewed - requirements and testing sections align)
  - ✅ tasks-template.md (reviewed - testing discipline and task categorization align)
Follow-up TODOs: None
-->

# DatasetHub Constitution

## Core Principles

### I. Test-First Development (NON-NEGOTIABLE)

Every feature implementation MUST follow Test-Driven Development (TDD):

- Tests are written FIRST and approved by stakeholders before implementation begins
- Tests MUST fail initially (Red phase)
- Implementation proceeds until tests pass (Green phase)
- Code is refactored while maintaining passing tests (Refactor phase)
- No code is merged without corresponding tests

**Rationale**: TDD ensures requirements are clearly understood before implementation, reduces bugs, enables confident refactoring, and provides living documentation. For a data-intensive application managing robot datasets, correctness is paramount.

### II. Backend-First API Contracts

All API endpoints MUST be designed and documented before frontend implementation:

- OpenAPI/Swagger specifications define the contract
- Backend implements and validates against the contract
- Contract tests verify API behavior matches specification
- Frontend consumes the documented API without assumption
- Breaking changes require explicit versioning and migration plan

**Rationale**: Clear API contracts prevent integration issues, enable parallel frontend/backend development, and ensure the data layer (FastAPI backend with S3/LakeFS) remains the authoritative source of truth.

### III. Integration Testing for Data Flows

Integration tests are MANDATORY for:

- S3/LakeFS storage operations (upload, download, versioning)
- Redis caching and session management
- Authentication flows (SSO/OAuth integration)
- Episode and dataset metadata operations
- File streaming and directory listing
- Cross-service data consistency

**Rationale**: This application's core value is reliable dataset management. Integration tests ensure the complex interactions between FastAPI, S3, LakeFS, Redis, and Vault work correctly end-to-end.

### IV. Isolated Development Environments

Every developer MUST have a fully isolated development environment:

- Local docker-compose setup with all dependencies (Redis, LakeFS, Vault mock)
- Environment variables managed via .env (never committed)
- Test data generators for realistic scenarios
- No shared development databases or storage
- CI/CD pipeline mirrors production architecture

**Rationale**: Isolated environments prevent "works on my machine" issues, enable fearless experimentation, and ensure tests are reproducible. Critical for a team working with large robot datasets.

### V. Code Quality Gates

All code MUST pass quality gates before merge:

- **Linting**: Python (Ruff), TypeScript (ESLint) with zero warnings
- **Type Checking**: Python (Pyright/mypy), TypeScript strict mode
- **Test Coverage**: Minimum 80% for business logic, 60% overall
- **Security**: No secrets in code, dependency vulnerability scanning
- **Performance**: Load tests for API endpoints (Locust configuration exists)
- **Documentation**: All public APIs and complex logic documented

**Rationale**: Consistent code quality reduces cognitive load, prevents bugs, and enables sustainable long-term development. The existing Locust configuration indicates performance is a concern.

### VI. Observability and Debugging

All production code MUST be observable:

- Structured logging (Loguru already integrated) at appropriate levels
- Request/response tracing for API calls
- Error reporting with context (user, dataset, operation)
- Performance metrics for storage operations
- Health checks for all dependencies (S3, Redis, LakeFS, Vault)

**Rationale**: With distributed systems (FastAPI, S3, Redis, LakeFS), debugging production issues requires comprehensive observability. Loguru is already in place - must be used consistently.

## Development Workflow

### Branch Strategy

- `main`: Production-ready code, protected branch
- `develop`: Integration branch for features (optional)
- `cc/feature-name` or `###-feature-name`: Feature branches from main
- Feature branches deleted after merge

### Commit Standards

- Conventional commits: `type(scope): description`
- Types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`
- Scope: `backend`, `frontend`, `infra`, `docs`, `tests`
- Commits are atomic and focused on single logical changes
- Commit after each completed task or logical milestone

### Code Review Requirements

- All PRs require at least one approval
- PRs must pass all CI checks (tests, linting, type checking)
- No force pushes to main or develop
- Reviewers verify constitution compliance
- Large changes require design review before implementation

### Testing Requirements by Phase

**Phase 1: Setup**
- No tests required for project scaffolding

**Phase 2: Foundational**
- Unit tests for core utilities and models
- Integration tests for database/storage connections
- Contract tests for base API structure

**Phase 3+: User Stories**
- Contract tests for all new API endpoints (backend)
- Integration tests for user journeys (full stack)
- Unit tests for complex business logic
- Component tests for UI components (frontend)

## Code Quality Standards

### Python (Backend)

- Python 3.10.13, strictly < 3.11 (per pyproject.toml)
- Type hints on all function signatures
- Ruff for linting and formatting (configuration in pyproject.toml)
- Pydantic models for all data validation
- Async/await for I/O operations (FastAPI, aioboto3)
- Error handling with custom exceptions and proper HTTP status codes

### TypeScript (Frontend)

- TypeScript 5.x with strict mode enabled
- ESLint with Next.js configuration
- React Server Components by default, Client Components when necessary
- TailwindCSS for styling (v4 configured)
- Type-safe API client (generated from OpenAPI spec preferred)

### File Organization

- **Backend**: Feature-based modules (auth/, repos/, branches/, inspection/)
- **Frontend**: Page-based organization with shared components/
- **Tests**: Mirror source structure (tests/unit/, tests/integration/, tests/contract/)
- **Docs**: README.md per module, API docs auto-generated

### Naming Conventions

- **Python**: snake_case for files, functions, variables; PascalCase for classes
- **TypeScript**: camelCase for files, functions, variables; PascalCase for components
- **API routes**: kebab-case in URLs (/api/v1/dataset-info)
- **Database**: snake_case for tables and columns
- **Environment variables**: UPPER_SNAKE_CASE

## Governance

### Amendment Process

1. Propose constitution change with rationale
2. Document impact on existing code and processes
3. Require team consensus for MAJOR version changes
4. Update version following semantic versioning:
   - **MAJOR**: Backward-incompatible changes (e.g., removing a principle)
   - **MINOR**: New principles or significant expansions
   - **PATCH**: Clarifications, wording improvements, typo fixes
5. Propagate changes to all templates (plan, spec, tasks, commands)
6. Commit with message: `docs: amend constitution to vX.Y.Z (description)`

### Compliance Verification

- All PRs MUST reference constitution principles in description
- Code reviews verify adherence to principles
- Automated checks enforce quality gates (CI/CD)
- Monthly retrospectives assess constitution effectiveness
- Violations require explicit justification in plan.md Complexity Tracking section

### Conflict Resolution

- Constitution supersedes all other practices and conventions
- When principles conflict, prioritize in order: Testing → Quality → Observability → Workflow
- Unclear cases escalate to team discussion
- Document resolutions as amendments for future clarity

### Living Document

- Constitution reviewed quarterly
- Principles updated based on team learnings
- Deprecated practices explicitly marked and removed
- Version history maintained in git
- All team members notified of changes

**Version**: 1.0.0 | **Ratified**: 2025-10-23 | **Last Amended**: 2025-10-23
