# Contributing to NeuroTwin

Thank you for your interest in NeuroTwin.

## Before contributing

NeuroTwin is currently a computational research prototype. It is not a medical
device, diagnostic system, or treatment tool. Please read
[docs/scientific_scope.md](docs/scientific_scope.md) before proposing scientific
or clinical claims.

**License note:** the current repository license reserves copyright and does
not grant general permission to reuse, modify, or redistribute the code.
A public GitHub repository is not automatically open source. Until the project
owner publishes a license that permits contributions and reuse, please open an
Issue to discuss ideas rather than submitting copied or derivative code.

## Suggest an improvement

1. Search existing Issues to avoid duplicates.
2. Open an Issue describing the problem or proposed feature.
3. Include a small reproducible example when reporting a bug.
4. For scientific changes, cite the method or paper and explain the assumptions.

## Development setup

Use Python 3.10 or newer.

```bash
git clone https://github.com/KiarashMehrpour93/NeuroTwin.git
cd NeuroTwin
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Run tests

```bash
pytest
```

## Code quality

```bash
ruff check src tests
```

## Pull request expectations

When code contributions are authorized under a suitable project license:

- Keep pull requests focused and explain the reason for the change.
- Add or update tests for changed behavior.
- Do not commit raw EEG recordings, credentials, or large generated files.
- Do not report synthetic or computational scores as clinical outcomes.
- Record dataset sources, licenses, preprocessing choices, and random seeds.
