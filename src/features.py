"""Frequency-domain feature extraction for EEG epochs."""

import numpy as np
from scipy.signal import welch

# These bands are distinct and compatible with the 1–40 Hz preprocessing
# passband. Mu is not duplicated as a separate feature: its usual 8–13 Hz
# range overlaps alpha and needs sensorimotor/topographic handling to be
# meaningfully distinguished.
FREQUENCY_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}


def extract_features(epochs):
    """Return log-mean-PSD features for each epoch and EEG channel.

    Output shape: (n_epochs, n_channels * n_frequency_bands).
    """
    data = np.asarray(epochs.get_data(), dtype=np.float64)
    sfreq = float(epochs.info["sfreq"])

    if data.ndim != 3:
        raise ValueError(
            "epochs.get_data() must return (n_epochs, n_channels, n_times)."
        )
    if data.shape[0] == 0 or data.shape[1] == 0 or data.shape[2] < 2:
        raise ValueError("EEG data must contain epochs, channels, and time samples.")
    if not np.isfinite(data).all():
        raise ValueError("EEG data contains NaN or infinite values.")
    if sfreq <= 0:
        raise ValueError("Sampling frequency must be positive.")
    if sfreq / 2.0 < max(high for _, high in FREQUENCY_BANDS.values()):
        raise ValueError(
            "Sampling frequency must be at least 80 Hz to extract all "
            "configured frequency bands up to 40 Hz."
        )

    nperseg = min(256, data.shape[-1])
    features = []

    for epoch in data:
        row = []
        for channel in epoch:
            freqs, psd = welch(channel, fs=sfreq, nperseg=nperseg)
            for low, high in FREQUENCY_BANDS.values():
                mask = (freqs >= low) & (freqs < high)
                if not np.any(mask):
                    raise ValueError(
                        f"No Welch frequency bins available for band {low}-{high} Hz."
                    )
                row.append(float(np.log(np.mean(psd[mask]) + 1e-12)))
        features.append(row)

    return np.asarray(features, dtype=np.float64)


def get_labels(epochs):
    """Map the two event IDs present in an Epochs object to labels 0 and 1."""
    labels = np.asarray(epochs.events[:, -1])
    unique = np.unique(labels)
    if len(unique) != 2:
        raise ValueError(f"Expected 2 classes, found {len(unique)}.")

    mapping = {unique[0]: 0, unique[1]: 1}
    return np.asarray([mapping[value] for value in labels], dtype=np.int64)
