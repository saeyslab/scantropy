"""Tests for scantropy.core.test_anisotropy."""

import numpy as np

from scantropy import core  # not "from ... import test_anisotropy": pytest would collect it as a test


def make_cloud(stds, n=300, seed=0):
    """n points, one column per entry of stds, each with that standard deviation."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, len(stds))) * np.array(stds)


def test_round_cloud_rejects_nothing():
    """A cloud equally wide in every dimension has no anisotropic dimension."""
    x = make_cloud([1] * 10)

    Es, rejected, pvals = core.test_anisotropy(x)

    assert not rejected.any()


def test_stretched_cloud_rejects_the_stretched_dimension():
    """A cloud stretched along one dimension is anisotropic in that dimension."""
    x = make_cloud([5] + [1] * 9)  # dimension 0 is 5x wider than the rest

    Es, rejected, pvals = core.test_anisotropy(x)

    assert rejected[0]
    assert Es[0] < 0.9


def test_fewer_than_20_points_is_not_tested():
    """Below 20 points the test is skipped and every dimension reads as isotropic."""
    x = make_cloud([5] + [1] * 9, n=19)

    Es, rejected, pvals = core.test_anisotropy(x)

    assert np.all(Es == 1)
    assert not rejected.any()
    assert np.all(pvals == 1)
