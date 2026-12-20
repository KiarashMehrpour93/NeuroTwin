# Scientific scope and reproducibility

NeuroTwin is an experimental computational-neuroscience software project. Its
current components process EEG recordings, derive signal features, estimate
statistical functional connectivity, build graph representations, and explore
simplified network dynamics.

## What the outputs mean

- EEG features describe properties of recorded signals after the documented
  preprocessing pipeline.
- PLV and coherence describe statistical relationships between signals. They
  do not establish anatomical connections or causality.
- Graph metrics describe the graph produced by the selected connectivity
  measure and threshold; they are sensitive to those choices.
- Neural dynamics are mathematical simulations, not a complete biophysical
  model of a human brain.
- Perturbation strategies are hypothetical computational experiments, not
  rehabilitation interventions or treatment recommendations.
- A validation metric computed from supplied labels and predictions is not,
  by itself, evidence of clinical validity or utility.

## Reporting experiments

Every result intended for comparison should state:

1. Dataset name, version, access date, and included subjects/runs.
2. Inclusion and exclusion rules and preprocessing parameters.
3. Feature definitions and units.
4. Subject-independent or within-subject split strategy.
5. Random seeds and number of repetitions.
6. Metrics, uncertainty intervals, and baseline comparisons.
7. Known limitations and whether the result is measured or simulated.

Avoid comparing results from different splits or preprocessing pipelines as if
they were directly equivalent. Keep test subjects separate from model fitting
and hyperparameter selection.

## Current limitations

NeuroTwin is a research prototype. It is not a medical device, diagnostic tool,
clinical decision-support system, or validated treatment system. It does not
predict an individual's recovery or prescribe care. Clinical claims would
require appropriate prospective studies, independent validation, and clinical
and regulatory oversight.
