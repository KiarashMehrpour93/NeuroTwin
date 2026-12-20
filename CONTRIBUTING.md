# Contributing to NeuroTwin

Thank you for your interest in NeuroTwin. Contributions that improve scientific
clarity, reproducibility, testing, accessibility, and usability are welcome.

## Before opening an issue

- Search existing issues to avoid duplicates.
- Include your Python version, operating system, and a minimal reproduction.
- Never upload private, identifiable, or otherwise sensitive EEG/medical data.

## Pull requests

1. Keep changes focused and explain the research or engineering reason.
2. Add or update tests for changed behavior.
3. Run the test suite with `python -m pytest -q`.
4. Update documentation when commands, outputs, or scientific claims change.
5. Clearly distinguish measured results from simulated or illustrative results.

## Scientific standards

- Do not describe computational simulation scores as clinical outcomes.
- Do not claim diagnostic, treatment, or rehabilitation effectiveness without
  appropriate independent clinical evidence.
- Document dataset versions, subject splits, preprocessing, random seeds, and
  evaluation metrics when reporting experiments.
- Avoid data leakage: fit preprocessing and feature-selection steps on training
  data only.

## Data and privacy

Do not commit raw EEG recordings, clinical records, credentials, or personal data.
Use public dataset links and small synthetic fixtures for tests.

## License

Please review the repository's current copyright and license terms before
submitting contributions. Opening a pull request does not grant permission to
reuse code outside those terms.
