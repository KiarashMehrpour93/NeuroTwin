# NeuroTwin Cloud — Development Roadmap

This roadmap is incremental. Each phase must pass its acceptance checks before the next phase is treated as complete.

## Phase 0 — Repository audit and architecture
- [x] Inspect current repository and identify reusable EEG/research modules.
- [x] Document target architecture and security/scientific boundaries.
- [x] Establish a separate cloud application namespace to protect the working prototype.
- [ ] Review license implications before reusing or distributing existing research code.

## Phase 1 — SaaS foundation
- [ ] React + TypeScript + Vite + Tailwind application shell.
- [ ] FastAPI application factory, settings, structured logging, request IDs.
- [ ] PostgreSQL + SQLAlchemy models + Alembic migrations.
- [ ] Argon2id password hashing and secure session lifecycle.
- [ ] Registration, login, logout, refresh, profile endpoints.
- [ ] Role-based authorization and user/workspace data isolation.
- [ ] Dashboard backed by real API data (empty states are valid; no invented metrics).
- [ ] Health endpoint, rate limiting, CORS allowlist, error handling.
- [ ] Unit/integration tests and local Docker Compose.
- **Acceptance:** fresh clone can start from documented instructions; auth lifecycle and ownership tests pass; existing Streamlit app remains unaffected.

## Phase 2 — Dataset upload and visualization
- [ ] Secure upload endpoint for EDF, BDF, FIF, and CSV.
- [ ] Configurable file-size and user-quota limits.
- [ ] Parser-based validation and metadata extraction with MNE where supported.
- [ ] Private storage, SHA-256 integrity hash, deletion lifecycle.
- [ ] Dataset list/detail UI and metadata panel.
- [ ] Synthetic EEG generator with unmistakable synthetic labeling.
- [ ] Multichannel viewer with channel selection and bounded time windows.
- **Acceptance:** malformed, oversized, and unauthorized uploads are rejected; original files remain immutable; dataset ownership is enforced.

## Phase 3 — Signal processing and spectral analysis
- [ ] Immutable processing runs with complete configuration provenance.
- [ ] Band-pass/notch filters, resampling, channel selection, annotation-aware artifact handling.
- [ ] Explicit validation for sampling frequency and Nyquist limits.
- [ ] Welch PSD, configurable band power, relative power, spectrogram.
- [ ] Raw-versus-derived comparison and exportable processing metadata.
- **Acceptance:** numerical tests against known signals pass; invalid frequency configurations fail clearly; no silent overwrite.

## Phase 4 — Classical machine learning
- [ ] Feature extraction service and configurable Logistic Regression, SVM, Random Forest, Gradient Boosting, MLP baselines.
- [ ] Subject/group-aware split strategies where appropriate.
- [ ] Fold-local preprocessing to prevent leakage.
- [ ] Accuracy, precision, recall, F1, ROC-AUC (when defined), confusion matrix.
- [ ] Class distribution and limitations displayed with every run.
- **Acceptance:** deterministic tests, leakage checks, and metric edge-case tests pass.

## Phase 5 — Deep learning laboratory
- [ ] Modular PyTorch training interface.
- [ ] CNN, EEGNet, LSTM, CNN-LSTM model definitions.
- [ ] Training/validation history, checkpointing, seed control.
- [ ] Resource limits, cancellation, and job status tracking.
- [ ] Experiment comparison with validation caveats.
- **Acceptance:** smoke-training tests run on synthetic data; checkpoints are isolated by user; no claims of external/clinical validation.

## Phase 6 — Research reports and subscription entitlements
- [ ] PDF reports with dataset provenance, configuration, plots, features, model details, metrics, and limitations.
- [ ] FREE / RESEARCHER / LAB entitlement model and quota enforcement.
- [ ] Team workspaces, member roles, shared experiment access.
- [ ] Local mock/manual subscription management; payment gateway remains optional.
- **Acceptance:** reports reproduce recorded experiment settings; quota and role tests pass.

## Phase 7 — Hardening and release
- [ ] End-to-end tests, dependency audit, static checks, security review.
- [ ] Backup/restore and retention/deletion procedures.
- [ ] Docker production profile, reverse proxy/TLS guidance, health checks.
- [ ] Operational documentation, threat model, privacy notice, consent workflow.
- [ ] Load tests for upload, signal rendering, and experiment scheduling.
- **Acceptance:** release checklist signed off; no known critical/high security issue; recovery and deletion procedures verified.

## Cross-cutting rules
- Preserve root-level NeuroTwin research code until a reviewed migration is approved.
- Never use fabricated performance metrics in the product.
- Label all synthetic data and demo outputs.
- Keep original EEG recordings immutable and private.
- Log provenance, seeds, versions, and preprocessing settings.
- Present the product as research/education software, not diagnosis or treatment.
