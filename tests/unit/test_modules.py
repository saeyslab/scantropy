"""
Tests for the metamodules of the modules module.
"""

import matplotlib

matplotlib.use('Agg')  # no window when plot=True

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage

from scantropy.modules import get_metamodules
from scantropy.plotting import plot_modules

CYCLE = ['TOP2A', 'MKI67', 'BIRC5', 'CCNB1', 'CDK1']
MHC = ['HLA-DRA', 'CD74', 'HLA-DPA1', 'HLA-DPB1', 'HLA-DMA']

# Two programs shared by two groups each, MALAT1 in all four of their modules, and a module of A
# that shares nothing. Cycle and MHC modules share only MALAT1: Jaccard 1/13, above the default cut.
MODULES = {
    'A': {'module_1': CYCLE + ['MALAT1', 'A1'], 'module_2': ['A2', 'A3', 'A4']},
    'B': {'module_1': CYCLE + ['MALAT1', 'B1']},
    'C': {'module_1': MHC + ['MALAT1', 'C1']},
    'D': {'module_1': MHC + ['MALAT1', 'D1']},
}


def test_metamodules_keep_shared_genes():
    """Each program is a metamodule of the genes its modules share, most shared first."""
    meta, table = get_metamodules(MODULES, verbose=True)
    by_group = {tuple(row.group): row for row in table.itertuples()}

    assert set(by_group) == {('A', 'B'), ('C', 'D')}
    cycle = by_group[('A', 'B')]
    assert meta[cycle.name] == {'genes': CYCLE + ['MALAT1'], 'groups': ['A', 'B']}
    assert cycle.group_info == ['A (module_1)', 'B (module_1)']
    assert cycle.n_genes == 6 and cycle.n_groups == 2


def test_module_sharing_nothing_is_left_out():
    """A module that shares no gene is in no metamodule."""
    _, table = get_metamodules(MODULES, verbose=True)
    assert not any('A (module_2)' in modules for modules in table['group_info'])


def test_gene_in_several_metamodules():
    """A gene shared within two programs is listed in both metamodules."""
    meta, _ = get_metamodules(MODULES)
    assert sorted(meta) == ['meta_1', 'meta_2']
    assert all('MALAT1' in m['genes'] for m in meta.values())


def test_min_frac():
    """A gene in 2 of 4 modules is kept at min_frac=0.5 and dropped at 0.75."""
    modules = {group: {'module_1': CYCLE + [extra]}
               for group, extra in zip('ABCD', ['X', 'X', 'Y', 'Z'])}
    assert get_metamodules(modules, min_frac=0.5)[0]['meta_1']['genes'] == CYCLE + ['X']
    assert get_metamodules(modules, min_frac=0.75)[0]['meta_1']['genes'] == CYCLE


def test_verbose_columns():
    """verbose=False keeps only name, genes and group."""
    assert list(get_metamodules(MODULES)[1].columns) == ['name', 'genes', 'group']
    assert list(get_metamodules(MODULES, verbose=True)[1].columns) == [
        'name', 'n_genes', 'n_groups', 'genes', 'group', 'group_info']


def test_single_module():
    """With a single module there is nothing to compare."""
    meta, table = get_metamodules({'A': {'module_1': CYCLE}})
    assert meta == {} and table.empty


def test_plot():
    """plot=True draws without error."""
    get_metamodules(MODULES, plot=True)


def test_plot_metamodules_outlines():
    """Every metamodule is outlined and named on the heatmap."""
    get_metamodules(MODULES, plot=True)
    ax = plt.gcf().axes[4]  # row and col dendrograms, row and col colours, then the heatmap
    assert len(ax.patches) == 2
    assert sorted(text.get_text() for text in ax.texts) == ['meta_1', 'meta_2']


def test_plot_modules_outlines():
    """Every module is outlined and named on the heatmap."""
    genes = ['a1', 'a2', 'a3', 'b1', 'b2', 'b3']
    in_a = np.array([1, 1, 1, 0, 0, 0])
    sim = np.where(in_a[:, None] == in_a[None, :], 0.8, -0.5)
    np.fill_diagonal(sim, 1)
    Z = linkage(sim, method='average', metric='correlation')
    modules = {'module_1': genes[:3], 'module_2': genes[3:]}

    grid = plot_modules(pd.DataFrame(sim, index=genes, columns=genes), Z, modules)
    assert len(grid.ax_heatmap.patches) == 2
    assert sorted(text.get_text() for text in grid.ax_heatmap.texts) == ['module_1', 'module_2']


@pytest.mark.parametrize('n, side', [(6, 4.0), (150, 15.0), (400, 25.0)])
def test_plot_modules_size(n, side):
    """The heatmap gets 0.1 in per gene, between 4 and 25 in a side, with labels that fill most of
    a row, at most 8 pt, and a colorbar of a fixed size."""
    genes = [f'gene{i}' for i in range(n)]
    sim = np.corrcoef(np.random.default_rng(0).normal(size=(n, 20)))
    Z = linkage(sim, method='average', metric='correlation')

    grid = plot_modules(pd.DataFrame(sim, index=genes, columns=genes), Z, {'module_1': genes[:5]})
    fig = grid.figure
    fig.canvas.draw()  # out of the rc context, where the labels have to keep their size
    heatmap = grid.ax_heatmap.get_position()
    assert heatmap.width * fig.get_figwidth() == pytest.approx(side, rel=0.1)
    assert heatmap.height * fig.get_figheight() == pytest.approx(side, rel=0.1)
    assert grid.ax_cbar.get_position().height * fig.get_figheight() == pytest.approx(1.2)
    for label in grid.ax_heatmap.get_xticklabels() + grid.ax_heatmap.get_yticklabels():
        assert label.get_fontsize() == pytest.approx(min(8, 0.8 * 72 * side / n))
    plt.close(fig)
