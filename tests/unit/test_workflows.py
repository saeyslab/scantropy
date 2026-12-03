"""Tests for scantropy.workflows.

The maths is tested in the other files. Here we test the plumbing: that the steps chain,
store what the next step reads, refuse to run out of order, and score cells as documented.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scanpy as sc

from scantropy.workflows import (compute_anisotropy, compute_metamodules, compute_modules,
                                 score_metamodules, score_modules)

UP = [f"up{i}" for i in range(1, 7)]        # 6 genes rising over time
DOWN = [f"down{i}" for i in range(1, 6)]    # 5 genes falling over time
FLAT = [f"flat{i}" for i in range(1, 51)]   # 50 genes the same in every cell, each at its own level


@pytest.fixture
def cells() -> ad.AnnData:
    """300 cells: groups 1 and 2 differentiate the same way, group 3 rests.

    The flat genes never enter a module; scanpy needs them to score one, as it compares
    each module with other genes of similar expression.
    """
    rng = np.random.default_rng(0)
    time = np.linspace(0, 1, 100)
    rest = np.full(100, 0.5)

    def noisy(x: np.ndarray) -> np.ndarray:
        return 1 + x + 0.1 * rng.normal(size=100)  # 1 + keeps it positive, like log expression

    def group(trend: np.ndarray) -> np.ndarray:
        return np.column_stack([noisy(trend) for _ in UP]
                               + [noisy(1 - trend) for _ in DOWN]
                               + [np.full(100, level) for level in np.linspace(0, 3, len(FLAT))])

    X = np.vstack([group(time), group(time), group(rest)])
    adata = ad.AnnData(X)
    adata.var_names = UP + DOWN + FLAT
    adata.obs["group"] = np.repeat(["group 1", "group 2", "group 3"], 100)
    adata.obs["time"] = np.tile(time, 3)
    adata.layers["log"] = X.copy()  # where users keep log-normalised data
    sc.pp.pca(adata, n_comps=10)
    return adata


@pytest.fixture
def adata_processed(cells: ad.AnnData) -> ad.AnnData:
    """The cells after the whole chain, plots off."""
    compute_anisotropy(cells, "group", plot=False)
    compute_modules(cells, layer="log")
    compute_metamodules(cells)
    return cells


# the whole chain


def test_chain_finds_the_up_and_down_programs(adata_processed: ad.AnnData) -> None:
    """The whole chain finds UP and DOWN as modules in groups 1 and 2, and as metamodules shared by both."""
    modules = adata_processed.uns["scantropy"]["modules"]
    meta = adata_processed.uns["scantropy"]["metamodules"]

    for group in ["group 1", "group 2"]:
        assert set(modules[group]["module_1"]) == set(UP)
        assert set(modules[group]["module_2"]) == set(DOWN)
    assert modules["group 3"] == {}  # resting cells have no program

    assert set(meta["meta_1"]["genes"]) == set(UP)
    assert set(meta["meta_2"]["genes"]) == set(DOWN)
    assert meta["meta_1"]["groups"] == ["group 1", "group 2"]


def test_save_and_reload_then_score(adata_processed: ad.AnnData, tmp_path: Path) -> None:
    """Results survive a round trip through .h5ad, and the reloaded cells can still be scored."""
    path = tmp_path / "cells.h5ad"

    adata_processed.write_h5ad(path)  # fails if .uns holds something .h5ad cannot store
    reloaded = ad.read_h5ad(path)
    score_modules(reloaded, plot=False, keep=True)
    score_metamodules(reloaded, plot=False, keep=True)

    assert "group 1 module_1" in reloaded.obs
    assert "meta_1" in reloaded.obs


def test_steps_out_of_order_raise_value_error(cells: ad.AnnData) -> None:
    """Each step refuses to run before the step it depends on."""
    with pytest.raises(ValueError):  # needs compute_anisotropy
        compute_modules(cells, layer="log")
    with pytest.raises(ValueError):  # needs compute_modules
        compute_metamodules(cells)
    with pytest.raises(ValueError):  # needs compute_modules
        score_modules(cells, plot=False)
    with pytest.raises(ValueError):  # needs compute_metamodules
        score_metamodules(cells, plot=False)


# compute_modules options


def test_compute_modules_warns_without_layer(cells: ad.AnnData) -> None:
    """Without a layer, compute_modules warns that it falls back on .X."""
    compute_anisotropy(cells, "group", plot=False)

    with pytest.warns(UserWarning, match="adata.X"):
        compute_modules(cells)


def test_mask_var_by_column_name(cells: ad.AnnData) -> None:
    """mask_var names a boolean .var column whose genes are the only ones correlated."""
    compute_anisotropy(cells, "group", plot=False)
    cells.var["highly_variable"] = cells.var_names.isin(UP + DOWN)

    compute_modules(cells, layer="log", mask_var="highly_variable")

    assert list(cells.uns["scantropy"]["raw_correlations"]["feature_names"]) == UP + DOWN
    with pytest.raises(ValueError):  # not a column of .var
        compute_modules(cells, layer="log", mask_var="not_a_column")


# scoring


def test_score_modules_rises_with_time_in_its_group_only(adata_processed: ad.AnnData) -> None:
    """The UP module score follows time in its own group and is NaN everywhere else."""
    score_modules(adata_processed, plot=False, keep=True)

    score = adata_processed.obs["group 1 module_1"]  # the UP genes of group 1
    in_group = adata_processed.obs["group"] == "group 1"
    assert score[~in_group].isna().all()  # mask_others hides the other groups
    assert np.corrcoef(score[in_group], adata_processed.obs["time"][in_group])[0, 1] > 0.9


def test_score_without_keep_leaves_obs_unchanged(adata_processed: ad.AnnData) -> None:
    """Without keep, scoring leaves no columns behind in .obs."""
    before = list(adata_processed.obs.columns)

    score_modules(adata_processed, plot=False)
    score_metamodules(adata_processed, plot=False)

    assert list(adata_processed.obs.columns) == before


def test_score_metamodules_masks_the_resting_group(adata_processed: ad.AnnData) -> None:
    """A metamodule is scored in the groups that built it and is NaN in the resting group."""
    score_metamodules(adata_processed, plot=False, keep=True)

    score = adata_processed.obs["meta_1"]
    resting = adata_processed.obs["group"] == "group 3"
    assert score[resting].isna().all()
    assert score[~resting].notna().all()


def test_plot_without_a_valid_basis_raises_before_touching_obs(adata_processed: ad.AnnData) -> None:
    """Plotting scores without a valid basis raises before any column is added to .obs."""
    before = list(adata_processed.obs.columns)

    for score in [score_modules, score_metamodules]:
        with pytest.raises(ValueError):  # plot needs a basis
            score(adata_processed, plot=True)
        with pytest.raises(ValueError):  # there is no UMAP in these cells
            score(adata_processed, plot=True, basis="umap")

    assert list(adata_processed.obs.columns) == before
