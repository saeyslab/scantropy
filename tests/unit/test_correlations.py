"""Tests for scantropy.correlations."""

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from scantropy.correlations import pearson_corr_coeff, top_corr, top_corr_by_dim

Toy = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # PCs, genes, gene names, groups


@pytest.fixture
def toy() -> Toy:
    """100 cells in 2 reduced dimensions, and 5 genes built from them."""
    rng = np.random.default_rng(0)
    pcs = rng.uniform(size=(100, 2))

    rare = np.zeros(100)
    rare[:3] = 1  # expressed in 3 cells only

    genes = np.column_stack([pcs[:, 0],              # copy of dimension 0
                             1 - pcs[:, 0],          # flipped copy of dimension 0
                             rng.uniform(size=100),  # noise
                             np.ones(100),           # constant
                             rare])
    names = np.array(["copy", "flipped", "noise", "constant", "rare"])
    groups = np.repeat("A", 100)
    return pcs, genes, names, groups


def test_copy_flipped_and_noise_genes(toy: Toy) -> None:
    """A copy of a dimension correlates 1 with it, a flipped copy -1, and noise close to 0."""
    pcs, genes, names, groups = toy

    r = pearson_corr_coeff(pcs, genes, groups, names)["correlations"]["A"]

    assert r.shape == (5, 2)  # genes x dimensions
    row = dict(zip(names, r, strict=True))
    assert row["copy"][0] == pytest.approx(1)
    assert row["flipped"][0] == pytest.approx(-1)
    assert abs(row["noise"][0]) < 0.3


def test_matches_numpy_corrcoef(toy: Toy) -> None:
    """The correlations of the genes that pass QC match numpy's, up to rounding."""
    pcs, genes, names, groups = toy
    good = genes[:, :3]  # copy, flipped, noise: the genes that pass QC

    r = pearson_corr_coeff(pcs, genes, groups, names)["correlations"]["A"]

    expected = np.corrcoef(good, pcs, rowvar=False)[:3, 3:]  # the genes x dimensions block
    assert r[:3] == pytest.approx(expected, abs=1e-3)  # the function rounds to 3 decimals


def test_sparse_input_gives_the_same_result(toy: Toy) -> None:
    """A sparse expression matrix gives the same correlations as a dense one."""
    pcs, genes, names, groups = toy

    dense = pearson_corr_coeff(pcs, genes, groups, names)["correlations"]["A"]
    sparse = pearson_corr_coeff(pcs, sp.csr_matrix(genes), groups, names)["correlations"]["A"]

    assert sparse == pytest.approx(dense, abs=1e-3)


def test_constant_and_rare_genes_get_zero_not_nan(toy: Toy) -> None:
    """Genes filtered out by QC get correlations of 0 instead of NaN."""
    pcs, genes, names, groups = toy

    r = pearson_corr_coeff(pcs, genes, groups, names)["correlations"]["A"]

    assert not np.isnan(r).any()
    row = dict(zip(names, r, strict=True))
    assert np.all(row["constant"] == 0)  # no spread, no correlation
    assert np.all(row["rare"] == 0)      # 3 cells is below min_nonzero_obs


def test_small_group_gets_zeros_and_a_warning(toy: Toy) -> None:
    """A group too small to correlate gets zeros and a warning naming its size."""
    pcs, genes, names, groups = toy
    groups = groups.copy()
    groups[:5] = "B"  # 5 cells: too few to correlate

    with pytest.warns(UserWarning, match="5 observation"):
        r = pearson_corr_coeff(pcs, genes, groups, names)["correlations"]

    assert r["B"].shape == (5, 2)
    assert np.all(r["B"] == 0)


def test_mask_var_keeps_rows_and_names_in_step(toy: Toy) -> None:
    """mask_var drops the same genes from the correlations and from their names."""
    pcs, genes, names, groups = toy
    mask = np.isin(names, ["copy", "noise"])

    full = pearson_corr_coeff(pcs, genes, groups, names)
    masked = pearson_corr_coeff(pcs, genes, groups, names, mask_var=mask)

    assert list(masked["feature_names"]) == ["copy", "noise"]
    assert np.all(masked["correlations"]["A"] == full["correlations"]["A"][mask])


def test_bad_input_raises_value_error(toy: Toy) -> None:
    """Mismatched names, a non-boolean mask or a count given as a fraction raise a ValueError."""
    pcs, genes, names, groups = toy

    with pytest.raises(ValueError):  # one name per gene
        pearson_corr_coeff(pcs, genes, groups, names[:-1])
    with pytest.raises(ValueError):  # the mask has to be boolean
        pearson_corr_coeff(pcs, genes, groups, names, mask_var=np.array([1, 0, 1, 0, 1]))
    with pytest.raises(ValueError):  # a fraction, not a count
        pearson_corr_coeff(pcs, genes, groups, names, min_nonzero_frac=5)


@pytest.fixture
def hand_made() -> dict[str, Any]:
    """5 genes x 2 dimensions, written by hand so the right answer is known."""
    corr = np.array([[0.9, 0.1],
                     [-0.5, 0.8],
                     [0.2, 0.1],
                     [0.4, 0.0],
                     [0.0, 0.35]])
    names = np.array(["a", "b", "c", "d", "e"])
    return {"correlations": {"A": corr}, "feature_names": names}


def test_top_corr_pools_the_rejected_dimensions(hand_made: dict[str, Any]) -> None:
    """top_corr pools the strong genes of every anisotropic dimension, each gene listed once."""
    both = top_corr(hand_made, {"A": np.array([True, True])})
    first = top_corr(hand_made, {"A": np.array([True, False])})
    none = top_corr(hand_made, {"A": np.array([False, False])})

    assert both["A"] == ["a", "b", "d", "e"]  # |r| >= 0.3 in either dimension, b listed once
    assert first["A"] == ["a", "b", "d"]
    assert none["A"] == []


def test_top_corr_keeps_n_per_dimension(hand_made: dict[str, Any]) -> None:
    """top_corr keeps at most n genes from each dimension."""
    out = top_corr(hand_made, {"A": np.array([True, False])}, n=2)

    assert out["A"] == ["a", "b"]  # the 2 strongest of dimension 0


def test_top_corr_by_dim_orders_by_absolute_correlation(hand_made: dict[str, Any]) -> None:
    """top_corr_by_dim lists each dimension's genes from the strongest correlation to the weakest, sign aside."""
    out = top_corr_by_dim(hand_made, {"A": np.array([True, True])}, n=3)

    assert list(out["A"]) == [0, 1]  # one entry per rejected dimension
    assert [name for name, r in out["A"][0]] == ["a", "b", "d"]
    assert [r for name, r in out["A"][0]] == [0.9, -0.5, 0.4]
