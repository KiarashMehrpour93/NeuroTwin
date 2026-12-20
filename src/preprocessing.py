"""EEG data loading and preprocessing utilities for NeuroTwin."""

from pathlib import Path

import mne

DATA_DIR = Path("data/raw")
LOW_CUTOFF_HZ = 1.0
HIGH_CUTOFF_HZ = 40.0


def load_subject(subject: int):
    """Load and preprocess EEG-BMI data for one EEGBCI subject.

    The 1–40 Hz passband preserves the conventional delta, theta, alpha,
    beta, and low-gamma ranges used by the feature extractor.
    """
    if not isinstance(subject, int) or subject < 1:
        raise ValueError("subject must be a positive integer")

    files = mne.datasets.eegbci.load_data(
        subjects=subject,
        runs=[4, 8, 12],
        path=str(DATA_DIR),
        update_path=False,
        verbose=False,
    )

    raws = []
    for file_path in files:
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        mne.datasets.eegbci.standardize(raw)
        raw.set_eeg_reference("average", projection=False)

        nyquist = float(raw.info["sfreq"]) / 2.0
        high_cutoff = min(HIGH_CUTOFF_HZ, nyquist - 1.0)
        if high_cutoff <= LOW_CUTOFF_HZ:
            raise ValueError(
                "Sampling frequency is too low for the configured EEG filter."
            )

        raw.filter(
            LOW_CUTOFF_HZ,
            high_cutoff,
            fir_design="firwin",
            verbose=False,
        )
        raws.append(raw)

    if not raws:
        raise RuntimeError(f"No EEG files were found for subject {subject}.")

    return raws


def create_epochs(raw_list):
    """Create T1/T2 epochs from preprocessed raw recordings."""
    all_epochs = []

    for raw in raw_list:
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        selected = {key: event_id[key] for key in ("T1", "T2") if key in event_id}
        if not selected:
            continue

        epochs = mne.Epochs(
            raw,
            events,
            event_id=selected,
            tmin=1.0,
            tmax=4.0,
            baseline=None,
            preload=True,
            reject_by_annotation=True,
            verbose=False,
        )
        all_epochs.append(epochs)

    if not all_epochs:
        raise RuntimeError("No valid T1/T2 epochs found.")

    return mne.concatenate_epochs(all_epochs)


def preprocess_subject(subject: int):
    """Load a subject's recordings and return concatenated T1/T2 epochs."""
    return create_epochs(load_subject(subject))
