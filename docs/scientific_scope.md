# Scientific scope and limitations

## What NeuroTwin is

NeuroTwin is an experimental computational neuroscience framework. It currently
explores EEG preprocessing, frequency-domain features, machine-learning
baselines, functional-connectivity estimates, graph representations, and
simplified neural-state simulations.

The term **digital brain twin** refers to a limited computational abstraction
of selected measurements and model states. It does not mean that the software
reconstructs or simulates a complete biological human brain.

## What NeuroTwin is not

NeuroTwin is not:

- a medical device or clinical decision-support system;
- a diagnostic, prognostic, or treatment recommendation system;
- evidence that a simulated intervention improves a person's health;
- a complete biological brain simulation.

Computational perturbation strategies are hypothetical model experiments.
They must not be described as medical treatments or as evidence of clinical
benefit.

## EEG processing notes

The current feature pipeline uses a 1–40 Hz passband and computes log-mean
Welch power in delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta
(13–30 Hz), and low-gamma (30–40 Hz) bands.

The conventional mu rhythm overlaps the alpha frequency range. It should not
be represented as an independent duplicate band-power feature without a
clearly defined sensorimotor/topographic method.

Changing preprocessing or feature definitions changes the model inputs.
Previously reported metrics must therefore be treated as results from the
older pipeline and must not be compared directly with results from the new
pipeline without rerunning the experiments.

## Research reporting requirements

For every experiment, aim to report:

- dataset name, version, source, and license;
- participant/subject split strategy;
- preprocessing and feature definitions;
- model configuration and random seeds;
- sample counts and class balance;
- metrics with uncertainty where appropriate;
- limitations and reproducibility instructions.

Avoid data leakage: fit transformations only on training data, and use
subject-wise splits when making cross-subject generalization claims.
