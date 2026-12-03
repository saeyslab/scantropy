"""Tests for scantropy.plotting.

Smoke tests only: each plot draws without error and returns what it promises.
Colours, sizes and layout are left untested, as they are the parts most likely to change.
"""

from collections.abc import Iterator
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from seaborn.matrix import ClusterGrid

from scantropy.modules import get_metamodules
from scantropy.plotting import anisotropy_heatmap, plot_gene_by_dim, plot_modules

# plt.show() has no window to open in tests; that is expected, not worth a warning.
pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")

@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    """Close every figure after each test, so they do not pile up in memory."""
    yield
    plt.close("all")


@pytest.fixture
def anisotropy() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Group 1 is anisotropic in dimensions 1 and 3, group 2 in none."""
    Es = {"group 1": np.array([0.5, 1.0, 0.7]), "group 2": np.array([1.0, 1.0, 1.0])}
    rejected = {"group 1": np.array([True, False, True]), "group 2": np.array([False, False, False])}
    return Es, rejected


@pytest.fixture
def correlations() -> dict[str, Any]:
    """4 genes x 3 dimensions, the same for both groups."""
    corr = np.array([[0.9, 0.1, -0.2],
                     [-0.5, 0.0, 0.8],
                     [0.2, 0.3, 0.1],
                     [0.4, 0.0, -0.6]])
    return {"correlations": {"group 1": corr, "group 2": corr},
            "feature_names": np.array(["A", "B", "C", "D"])}


def test_anisotropy_heatmap_draws(anisotropy: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]) -> None:
    """The group by dimension heatmap draws without error."""
    Es, rejected = anisotropy

    anisotropy_heatmap(Es, rejected)


def test_gene_plot_gives_one_panel_per_anisotropic_dimension(correlations: dict[str, Any], anisotropy: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]) -> None:
    """Each group with an anisotropic dimension gets a figure, with one panel per such dimension."""
    Es, rejected = anisotropy

    figures = plot_gene_by_dim(correlations, rejected, n=3, show=False)

    assert list(figures) == ["group 1"]  # group 2 has nothing to plot
    panels = [ax for ax in figures["group 1"].axes if ax.get_visible()]
    assert len(panels) == 2


def test_gene_plot_unknown_group_raises_value_error(correlations: dict[str, Any], anisotropy: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]) -> None:
    """Asking for a group that does not exist raises a ValueError."""
    Es, rejected = anisotropy

    with pytest.raises(ValueError):
        plot_gene_by_dim(correlations, rejected, group="group 3", show=False)


def test_module_heatmap_draws() -> None:
    """The clustered heatmap of a group's genes draws and returns seaborn's ClusterGrid."""
    genes = ["A", "B", "C", "D"]
    sim = pd.DataFrame([[1.0, 0.8, -0.5, -0.6],
                        [0.8, 1.0, -0.4, -0.5],
                        [-0.5, -0.4, 1.0, 0.7],
                        [-0.6, -0.5, 0.7, 1.0]], index=genes, columns=genes)
    Z = linkage(pdist(sim, metric="correlation"), method="average")

    grid = plot_modules(sim, Z, {"module_1": ["A", "B"], "module_2": ["C", "D"]}, max_dist=0.5)

    assert isinstance(grid, ClusterGrid)


def test_metamodule_heatmap_draws() -> None:
    """The clustered heatmap of the modules draws when get_metamodules is asked to plot."""
    modules = {"group 1": {"module_1": ["A", "B", "C", "D"], "module_2": ["E", "F", "G", "H"]},
               "group 2": {"module_1": ["I", "J", "K", "L"], "module_2": ["E", "F", "G", "M"]}}

    get_metamodules(modules, plot=True)  # draws through plot_metamodules
