import numpy as np
import pytest

from src.adaptive_model import AdaptiveNeuroTwin


def test_build_profile_summarizes_features():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    twin = AdaptiveNeuroTwin()

    profile = twin.build_profile(7, X)

    assert profile.subject_id == 7
    assert profile.samples == 3
    np.testing.assert_allclose(profile.feature_mean, [3.0, 4.0])
    np.testing.assert_allclose(profile.feature_std, np.std(X, axis=0))
    assert 0.0 < profile.stability <= 1.0


def test_update_profile_matches_combined_batch_statistics():
    first = np.array([[1.0, 2.0], [2.0, 3.0]])
    second = np.array([[5.0, 6.0], [8.0, 9.0]])
    twin = AdaptiveNeuroTwin()

    twin.build_profile(1, first)
    updated = twin.update_profile(1, second)
    combined = np.vstack([first, second])

    assert updated.samples == len(combined)
    np.testing.assert_allclose(updated.feature_mean, combined.mean(axis=0))
    np.testing.assert_allclose(updated.feature_std, combined.std(axis=0))


def test_update_creates_profile_when_subject_is_new():
    X = np.array([[2.0, 4.0], [4.0, 8.0]])
    twin = AdaptiveNeuroTwin()

    profile = twin.update_profile(3, X)

    assert profile.subject_id == 3
    assert profile.samples == 2


def test_similarity_is_one_for_profile_mean():
    X = np.array([[1.0, 2.0], [3.0, 6.0]])
    twin = AdaptiveNeuroTwin()
    twin.build_profile(2, X)

    assert twin.similarity(2, X) == pytest.approx(1.0)


def test_similarity_requires_existing_profile():
    twin = AdaptiveNeuroTwin()

    with pytest.raises(ValueError, match="No profile exists"):
        twin.similarity(99, np.ones((2, 3)))


def test_profile_export_is_serializable():
    twin = AdaptiveNeuroTwin()
    twin.build_profile(4, np.array([[1.0, 3.0], [3.0, 5.0]]))

    exported = twin.export_profile(4)

    assert exported["subject_id"] == 4
    assert isinstance(exported["feature_mean"], list)
    assert isinstance(exported["feature_std"], list)
