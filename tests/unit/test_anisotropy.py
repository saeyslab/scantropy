"""Tests for scantropy.anisotropy.group_anisotropy."""

from collections.abc import Sequence

import anndata as ad
import numpy as np
import pytest

from scantropy import group_anisotropy


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray]:
    """600 cells in 10 dimensions: 3 groups of 200 with increasing anisotropy."""
    rng = np.random.default_rng(0)

    def cloud(stds: Sequence[float]) -> np.ndarray:
        return rng.normal(size=(200, 10)) * np.array(stds)

    gaussian = cloud([1] * 10)
    mild = cloud([2.5] * 3 + [1] * 7)  # 3 dimensions a bit wider
    cigar = cloud([6] + [1] * 9)       # 1 dimension much wider

    data = np.vstack([gaussian, mild, cigar])
    groups = np.repeat(["gaussian", "mild", "cigar"], 200)
    return data, groups


@pytest.fixture
def toy_adata(toy: tuple[np.ndarray, np.ndarray]) -> ad.AnnData:
    data, groups = toy
    adata = ad.AnnData(np.zeros(data.shape))  # X is not used, only the PCA is
    adata.obsm["X_pca"] = data
    adata.obs["group"] = groups
    return adata


def test_stretched_scores_above_mild_above_gaussian_numpy(toy: tuple[np.ndarray, np.ndarray]) -> None:
    """On a numpy array, the more stretched a group, the higher its index, and a round group scores 0."""
    data, groups = toy

    scores = group_anisotropy(data, groups, plot=False)["group_scores"]

    assert scores["cigar"] > scores["mild"] > scores["gaussian"]
    assert scores["gaussian"] == pytest.approx(0)


def test_stretched_scores_above_mild_above_gaussian_anndata(toy_adata: ad.AnnData) -> None:
    """On an AnnData, the more stretched a group, the higher its index, and a round group scores 0."""
    group_anisotropy(toy_adata, "group", plot=False)

    scores = toy_adata.uns["scantropy"]["group_anisotropy"]["group_scores"]

    assert scores["cigar"] > scores["mild"] > scores["gaussian"]
    assert scores["gaussian"] == pytest.approx(0)


def test_one_score_per_cell_shared_within_group(toy: tuple[np.ndarray, np.ndarray]) -> None:
    """Every cell gets the index of its group."""
    data, groups = toy

    result = group_anisotropy(data, groups, plot=False)

    assert result["scores"].shape == (600,)
    for group, score in result["group_scores"].items():
        assert np.all(result["scores"][groups == group] == score)


def test_anndata_gets_results_stored_and_returns_none(toy_adata: ad.AnnData) -> None:
    """On an AnnData, the results are stored in .obs and .uns and nothing is returned."""
    out = group_anisotropy(toy_adata, "group", plot=False)

    assert out is None
    assert "anisotropy_index" in toy_adata.obs
    assert "group_anisotropy" in toy_adata.uns["scantropy"]


def test_bad_input_raises_value_error(toy: tuple[np.ndarray, np.ndarray], toy_adata: ad.AnnData) -> None:
    """Labels of the wrong type or length raise a ValueError."""
    data, groups = toy

    with pytest.raises(ValueError):  # numpy needs an array of labels, not a list
        group_anisotropy(data, list(groups), plot=False)  # type: ignore[call-overload] # the wrong type is tested
    with pytest.raises(ValueError):  # one label per cell
        group_anisotropy(data, groups[:-1], plot=False)
    with pytest.raises(ValueError):  # AnnData needs the name of an .obs column
        group_anisotropy(toy_adata, groups, plot=False)  # type: ignore[call-overload] # the wrong type is tested
