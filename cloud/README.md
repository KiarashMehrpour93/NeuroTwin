# NeuroTwin Cloud (Phase 1 foundation)

NeuroTwin Cloud is the planned SaaS research workspace for EEG education and computational neuroscience. It is not a medical diagnostic or treatment system.

> **Important:** This branch adds a new application under `cloud/`. The existing root-level Streamlit research prototype and its `src/`, `data/`, `models/`, and `results/` directories are intentionally preserved.

## Repository audit

The existing prototype includes PhysioNet EEGMMIDB preprocessing, Welch spectral features, CSP, subject-grouped evaluation, adaptive computational modeling, and a Streamlit research dashboard. See:
- [Technical architecture](../docs/NEUROTWIN_CLOUD_ARCHITECTURE.md)
- [Development roadmap](../docs/NEUROTWIN_CLOUD_ROADMAP.md)

## Phase 1 status

Implemented in this branch:
- FastAPI API with health, registration, login, refresh, logout, profile, and dashboard summary endpoints.
- Argon2 password hashing.
- Short-lived JWT access cookie and rotating opaque refresh sessions stored as SHA-256 hashes.
- SQLAlchemy user/session persistence.
- Rate limits on authentication endpoints and configurable CORS.
- React + TypeScript + Vite + Tailwind dashboard shell with login/register states and responsive navigation.
- Docker Compose PostgreSQL and API services.
- Initial auth integration tests.

Not implemented yet: dataset upload, EEG visualization, preprocessing endpoints, ML/DL jobs, reports, team collaboration, payment integration, production migration deployment, and a complete security audit. Dashboard counts are intentionally zero until those services exist; they are not research results.

## Local development

### API + PostgreSQL using Docker

From the repository root:

```bash
cd cloud
cp .env.example .env
```

Edit `.env` and replace `JWT_SECRET` and `POSTGRES_PASSWORD` with unique local values. Then:

```bash
docker compose up --build
```

API docs: http://localhost:8000/docs  
Health: http://localhost:8000/api/v1/health

### Frontend

In a second terminal:

```bash
cd cloud/frontend
npm install
npm run dev
```

Open http://localhost:5173. The frontend calls the API at `http://localhost:8000` by default. For another API host, define `VITE_API_URL` before starting Vite.

### Run backend tests

```bash
cd cloud/backend
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The test module uses an isolated SQLite database. Local API execution without Docker also defaults to SQLite. Docker Compose uses PostgreSQL.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/auth/register` | Create account |
| POST | `/api/v1/auth/login` | Start session |
| POST | `/api/v1/auth/refresh` | Rotate refresh session |
| POST | `/api/v1/auth/logout` | Revoke refresh session and clear cookies |
| GET | `/api/v1/users/me` | Current profile |
| PATCH | `/api/v1/users/me` | Update display name |
| GET | `/api/v1/dashboard/summary` | Current account summary |

FastAPI publishes the interactive OpenAPI specification at `/docs`.

## Security and deployment caveats

This is an early development baseline, not a production security certification. Before deployment:
- Configure HTTPS, `COOKIE_SECURE=true`, a strong unique `JWT_SECRET`, strict CORS, trusted hosts, and a CSRF strategy appropriate to the final cookie-based browser flow.
- Replace `Base.metadata.create_all` startup behavior with reviewed Alembic migrations.
- Add email verification, password reset, session/device management, account deletion, audit event persistence, and stronger abuse controls.
- Add per-user storage quotas and private object storage before accepting EEG uploads.
- Review applicable privacy, consent, data-protection, and research-ethics obligations for each deployment.
- Do not upload identifiable EEG recordings until the data governance and access controls have been reviewed.

## Scientific integrity

Synthetic data must be visibly labeled as synthetic. Preserve original recordings and create separate, provenance-tracked derivatives. Record filter settings, sampling rate, software versions, seeds, and validation strategy. Prefer subject-independent evaluation when required by the study design, and fit learned transformations only on training folds. No output is a clinical finding or treatment recommendation.
