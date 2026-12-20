# Changelog

## Unreleased — NeuroTwin 3.2 foundation

- Correct the EEG preprocessing passband to preserve the frequency ranges
  extracted by the feature pipeline.
- Replace duplicated alpha/mu band-power columns with distinct delta, theta,
  alpha, beta, and low-gamma bands.
- Add validation for malformed, non-finite, or incompatible EEG inputs.
- Add the missing NetworkX runtime dependency and development dependencies.
- Add scientific-scope documentation, contribution guidance, packaging
  metadata, and automated tests.
- Previously reported model metrics remain historical until experiments are
  rerun with the updated preprocessing and feature definitions.
