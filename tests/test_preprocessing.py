from unittest.mock import patch

import pytest

from src.preprocessing import load_subject


class FakeRaw:
    def __init__(self, sfreq=160.0):
        self.info = {"sfreq": sfreq}
        self.reference_set = False
        self.filter_args = None

    def set_eeg_reference(self, *args, **kwargs):
        self.reference_set = True
        return self

    def filter(self, low, high, **kwargs):
        self.filter_args = (low, high, kwargs)
        return self


def test_load_subject_uses_passband_compatible_with_feature_bands():
    fake_raw = FakeRaw()
    with (
        patch("src.preprocessing.mne.datasets.eegbci.load_data", return_value=["fake.edf"]),
        patch("src.preprocessing.mne.io.read_raw_edf", return_value=fake_raw),
        patch("src.preprocessing.mne.datasets.eegbci.standardize"),
    ):
        raws = load_subject(1)

    assert raws == [fake_raw]
    assert fake_raw.reference_set
    assert fake_raw.filter_args[0:2] == (1.0, 40.0)


def test_load_subject_rejects_invalid_subject_id():
    with pytest.raises(ValueError, match="positive integer"):
        load_subject(0)
