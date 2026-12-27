# NeuroTwin Cloud — Technical Architecture

**Status:** Architecture baseline, Phase 1 implementation branch  
**Product:** Research and education platform; not a medical diagnostic or treatment system.

## 1. Existing repository assessment

The current `main` branch is a Python/Streamlit research prototype, not a SaaS application.

Reusable research assets identified:
- `src/preprocessing.py`: PhysioNet EEGMMIDB loading, EEGBCI standardization, average reference, filtering, epoch creation.
- `src/features.py`: Welch-based log spectral features.
- `src/csp_features.py`: CSP feature extraction.
- `src/evaluation.py`: subject-grouped cross-validation using GroupKFold.
- `src/neurotwin.py` and `src/adaptive_model.py`: computational profile and adaptive simulation research modules.
- `app.py`: existing Streamlit research dashboard.
- `data/`, `models/`, `results/`: research data instructions, a serialized baseline model, and experiment outputs.

The existing code is preserved. Cloud code must live in new `cloud/` paths and consume research modules through explicit adapters; it must not import Streamlit UI code into the API.

## 2. Target architecture

Use a modular monolith for the first release. This is simpler to operate than microservices while leaving clean service boundaries for later extraction.

```text
Browser
  React + TypeScript + Vite + Tailwind
       |
       | HTTPS / JSON / multipart upload
       v
FastAPI application
  ├── Authentication & RBAC
  ├── Users / workspaces / subscriptions
  ├── Dataset API
  ├── Experiment API
  ├── Analysis API
  └── Report API
       |
       ├── PostgreSQL (metadata, ownership, experiment records)
       ├── Private filesystem/object storage (EEG files, reports)
       └── Scientific service layer
             ├── MNE / NumPy / SciPy
             ├── scikit-learn
             └── PyTorch (later phase)
```

### Frontend
- React, TypeScript, Vite, Tailwind CSS.
- React Router for navigation.
- TanStack Query for API state and caching.
- Recharts initially; Plotly can be introduced for dense EEG traces and spectrograms.
- Lucide icons.
- API client generated or typed from FastAPI's OpenAPI schema.

### Backend
- FastAPI with versioned routes under `/api/v1`.
- Pydantic request/response schemas.
- SQLAlchemy 2.x and Alembic migrations.
- PostgreSQL in deployed environments; SQLite may be used only for isolated unit tests.
- Password hashing with Argon2id.
- Short-lived access tokens and rotating, revocable refresh sessions stored hashed in the database; secure, HttpOnly, SameSite cookies in browser deployments.
- Role checks and ownership checks enforced in service/query layers, not only in the UI.

### File storage and processing
- Store uploads outside the web root, under opaque generated identifiers.
- Never trust filename extensions or client MIME types; validate extension, signature/parser compatibility, size, and content.
- Stream uploads to disk with a configured maximum size and per-user quota.
- Keep immutable original files separate from derived/processed artifacts.
- Record preprocessing parameters, software versions, and input file hash for reproducibility.
- Run expensive parsing/training outside request handlers; a worker queue can be added after the initial synchronous, bounded Phase 2 path.
- Do not expose raw file paths or public URLs.

## 3. Initial data model

- `User`: id, email (normalized/unique), password_hash, display_name, status, created_at.
- `Session`: id, user_id, refresh_token_hash, expires_at, revoked_at, created_at.
- `Workspace`: id, owner_id, name, created_at.
- `WorkspaceMember`: workspace_id, user_id, role.
- `Dataset`: id, owner_id, workspace_id nullable, original_name, storage_key, format, size_bytes, sha256, status, metadata_json, created_at, deleted_at.
- `ProcessingRun`: id, dataset_id, owner_id, config_json, software_versions_json, output_storage_key, status, created_at.
- `Experiment`: id, owner_id, workspace_id nullable, dataset_id, task, model_config_json, split_config_json, metrics_json, status, seed, created_at.
- `Report`: id, owner_id, experiment_id nullable, dataset_id nullable, storage_key, created_at.
- `AuditEvent`: id, actor_id nullable, action, resource_type, resource_id, timestamp, metadata_json.
- `Subscription`: id, owner_id, plan_code, status, quota_json, period_start, period_end. Local development uses a mock/manual entitlement provider; no payment integration is required.

All user-owned records must be filtered by authenticated ownership or workspace membership in every query. UUID identifiers are preferred for externally visible resources.

## 4. API surface (initial)

- `GET /api/v1/health` — liveness/readiness information without secrets.
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `POST /api/v1/auth/refresh`.
- `GET /api/v1/users/me`, `PATCH /api/v1/users/me`.
- `GET /api/v1/dashboard/summary`.
- Later: `/datasets`, `/processing-runs`, `/experiments`, `/reports`, `/workspaces`.

Use consistent error envelopes, request IDs, pagination, and OpenAPI documentation. Never return password hashes, token material, storage keys, or another user's metadata.

## 5. Scientific integrity rules

- The uploaded recording is immutable; preprocessing always creates a separately identified derivative.
- Validate Nyquist constraints before filtering or computing frequency bands.
- Band edges are configuration, not universal physiological truths; document protocol-specific choices.
- Report PSD units, windowing, overlap, frequency resolution, and channel selection.
- Missing channels/samples and annotations must be reported, not silently fabricated.
- Split by subject/group when the research question requires subject-independent generalization. Fit scalers, feature selection, and other learned transforms only on training folds.
- Record random seeds and package versions.
- Clearly label synthetic demo data as synthetic.
- No dashboard score or model output may be described as a diagnosis, treatment recommendation, or clinically validated result.

## 6. Security and privacy baseline

- TLS at deployment; secure cookie settings; CSRF protection for cookie-authenticated state-changing requests.
- Argon2id password hashing, rate limits on authentication and upload endpoints, and generic login failure messages.
- Strict CORS allowlist, trusted-host configuration, security headers, request size/time limits.
- Validate uploads with allowlists and parser-level checks; protect against path traversal, decompression bombs, and parser abuse.
- Private storage with least-privilege filesystem permissions; encryption at rest supplied by the deployment/storage layer.
- Audit authentication, upload, download, sharing, and deletion events without logging EEG content or credentials.
- Consent confirmation and dataset provenance fields before upload; clear deletion controls and retention policy.
- Treat EEG and associated metadata as potentially identifying/sensitive data. Do not enable public sharing by default.

## 7. Repository migration strategy

Keep the current research prototype intact:
- Existing root `app.py`, `src/`, `data/`, `models/`, and `results/` remain untouched.
- Add the SaaS application under `cloud/` initially, then consider promoting it to root only after a deliberate migration and compatibility review.
- Create adapters around existing scientific functions; do not copy research logic into API routes.
- Do not load arbitrary user-supplied serialized model files.

## 8. Proposed cloud directory

```text
cloud/
  frontend/
  backend/
    app/
      api/v1/
      core/
      db/
      models/
      schemas/
      services/
      eeg/
      ml/
      dl/
      reports/
    tests/
  docker-compose.yml
  .env.example
  README.md
```

## 9. Definition of done for Phase 1

- Frontend and API start locally with documented commands.
- Registration, login, logout, session refresh, and current-user endpoint work.
- Passwords are hashed; browser tokens are not stored in localStorage.
- Dashboard loads real account summary data from the API.
- Database migrations create the schema from an empty database.
- Tests cover auth success/failure, session revocation, RBAC/ownership, and dashboard isolation.
- Existing Streamlit prototype still launches unchanged.
