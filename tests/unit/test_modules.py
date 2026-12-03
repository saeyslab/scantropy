"""Tests for scantropy.modules."""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from scantropy.modules import get_metamodules, get_modules, spearman

UP = [f"up{i}" for i in range(1, 7)]        # 6 genes rising over time
DOWN = [f"down{i}" for i in range(1, 6)]    # 5 genes falling over time
FLAT = [f"flat{i}" for i in range(1, 5)]    # 4 genes the same in every cell


@pytest.fixture
def cells() -> ad.AnnData:
    """100 cells of one group, ordered along a differentiation time from 0 to 1."""
    rng = np.random.default_rng(0)
    time = np.linspace(0, 1, 100)

    def noisy(x: np.ndarray) -> np.ndarray:
        return x + 0.1 * rng.normal(size=100)

    X = np.column_stack([noisy(time) for _ in UP]
                        + [noisy(1 - time) for _ in DOWN]
                        + [np.full(100, 3.0) for _ in FLAT])
    adata = ad.AnnData(X)
    adata.var_names = UP + DOWN + FLAT
    adata.obs["group"] = "group 1"
    return adata


def select(adata: ad.AnnData, genes: list[str]) -> ad.AnnData:
    """Hand get_modules the genes, as compute_modules would after picking the correlated ones."""
    adata.uns["scantropy"] = {"raw_correlations": {"groupby": "group", "layer": None},
                              "correlations": {"group 1": genes}}
    return adata


# spearman


def test_spearman_matches_scipy() -> None:
    """spearman gives the same matrix as scipy's spearmanr."""
    x = np.random.default_rng(0).normal(size=(50, 4))

    assert spearman(x) == pytest.approx(spearmanr(x).statistic)


def test_spearman_is_1_for_any_rising_pair() -> None:
    """Two genes that always rise together correlate 1, even when not along a line."""
    x = np.linspace(0, 5, 50)

    rho = spearman(np.column_stack([x, np.exp(x)]))  # not a line, but always rising

    assert rho[0, 1] == pytest.approx(1)


def test_spearman_flat_gene_gets_0_not_nan() -> None:
    """A gene with no variation correlates 0 with others instead of NaN, and 1 with itself."""
    x = np.column_stack([np.linspace(0, 1, 50), np.ones(50)])

    rho = spearman(x)

    assert rho[0, 1] == 0
    assert rho[1, 1] == 1  # still matches itself


def test_spearman_sparse_input_gives_the_same_result() -> None:
    """A sparse matrix gives the same correlations as a dense one."""
    x = np.random.default_rng(0).poisson(1, size=(50, 4)).astype(float)

    assert spearman(sp.csr_matrix(x)) == pytest.approx(spearman(x))


# get_modules


def test_rising_and_falling_genes_form_two_modules(cells: ad.AnnData) -> None:
    """Rising genes form one module, falling genes another, and flat genes none."""
    modules = get_modules(select(cells, UP + DOWN + FLAT))["group 1"]

    assert set(modules["module_1"]) == set(UP)    # the larger module comes first
    assert set(modules["module_2"]) == set(DOWN)
    assert len(modules) == 2                      # flat genes are in no module


def test_too_few_genes_give_no_module(cells: ad.AnnData) -> None:
    """A cluster smaller than min_size is not kept as a module."""
    modules = get_modules(select(cells, UP[:3]), min_size=5)

    assert modules == {"group 1": {}}


def test_custom_dist_overrides_max_dist(cells: ad.AnnData) -> None:
    """A group's custom_dist replaces max_dist, and cutting at the top puts every gene in one module."""
    modules = get_modules(select(cells, UP + DOWN + FLAT), custom_dist={"group 1": 2.0})

    assert set(modules["group 1"]["module_1"]) == set(UP + DOWN + FLAT)  # cut at the top: one module


def test_unknown_group_to_plot_raises_value_error(cells: ad.AnnData) -> None:
    """Asking to plot a group that does not exist raises a ValueError."""
    with pytest.raises(ValueError):
        get_modules(select(cells, UP + DOWN), plot=["group 2"])


# get_metamodules


@pytest.fixture
def modules() -> dict[str, dict[str, list[str]]]:
    """Two groups whose second modules share genes E, F and G."""
    return {"group 1": {"module_1": ["A", "B", "C", "D"],
                        "module_2": ["E", "F", "G", "H"]},
            "group 2": {"module_1": ["I", "J", "K", "L"],
                        "module_2": ["E", "F", "G", "M"]}}


def test_shared_genes_form_a_metamodule(modules: dict[str, dict[str, list[str]]]) -> None:
    """Modules of different groups that share genes form a metamodule of the shared genes."""
    meta, table = get_metamodules(modules)

    assert meta == {"meta_1": {"genes": ["E", "F", "G"],  # H and M are in one group only
                               "groups": ["group 1", "group 2"]}}


def test_modules_sharing_nothing_give_no_metamodule() -> None:
    """Modules with no genes in common give no metamodule and an empty table."""
    meta, table = get_metamodules({"group 1": {"module_1": ["A", "B", "C"]},
                                   "group 2": {"module_1": ["D", "E", "F"]}})

    assert meta == {}
    assert table.empty


def test_a_single_module_gives_no_metamodule() -> None:
    """A single module has nothing to merge with, so it gives no metamodule."""
    meta, table = get_metamodules({"group 1": {"module_1": ["A", "B", "C"]}})

    assert meta == {}
    assert table.empty


def test_table_columns_short_and_verbose(modules: dict[str, dict[str, list[str]]]) -> None:
    """The table has 3 columns by default and 6 with verbose."""
    short = get_metamodules(modules)[1]
    full = get_metamodules(modules, verbose=True)[1]

    assert list(short.columns) == ["name", "genes", "group"]
    assert list(full.columns) == ["name", "n_genes", "n_groups", "genes", "group", "group_info"]
