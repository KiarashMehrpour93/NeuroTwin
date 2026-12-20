import numpy as np
import pytest

from src.features import FREQUENCY_BANDS, extract_features, get_labels


class FakeEpochs:
    def __init__(self, data, sfreq=160.0, labels=(2, 2, 3, 3)):
        self._data = np.asarray(data, dtype=float)
        self.info = {"sfreq": sfreq}
        self.events = np.column_stack(
            [np.arange(len(labels)), np.zeros(len(labels), dtype=int), labels]
        )

    def get_data(self):
        return self._data


def test_frequency_bands_are_distinct_and_cover_expected_ranges():
    bands = list(FREQUENCY_BANDS.values())
    assert len(bands) == 5
    assert len(set(bands)) == 5
    assert bands[0] == (1.0, 4.0)
    assert bands[-1] == (30.0, 40.0)


def test_extract_features_returns_finite_epoch_channel_band_matrix():
    rng = np.random.default_rng(42)
    epochs = FakeEpochs(rng.normal(size=(4, 3, 512)))

    features = extract_features(epochs)

    assert features.shape == (4, 3 * len(FREQUENCY_BANDS))
    assert np.isfinite(features).all()


def test_extract_features_rejects_sampling_rate_too_low_for_all_bands():
    epochs = FakeEpochs(np.ones((2, 2, 256)), sfreq=100.0)

    with pytest.raises(ValueError, match="at least 80 Hz"):
        extract_features(epochs)


def test_extract_features_rejects_non_finite_data():
    data = np.ones((2, 2, 256))
    data[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_features(FakeEpochs(data))


def test_get_labels_maps_two_event_ids_to_zero_and_one():
    epochs = FakeEpochs(np.ones((4, 2, 256)), labels=(10, 10, 20, 20))

    np.testing.assert_array_equal(get_labels(epochs), [0, 0, 1, 1])


def test_get_labels_rejects_more_or_fewer_than_two_classes():
    epochs = FakeEpochs(np.ones((3, 2, 256)), labels=(10, 10, 10))

    with pytest.raises(ValueError, match="Expected 2 classes"):
        get_labels(epochs)
