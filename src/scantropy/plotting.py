"""Functions that help with plotting the anisotropy index and related visualizations."""

from typing import Any, Literal, overload

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import seaborn as sns
from seaborn.matrix import ClusterGrid
import pandas as pd
import numpy as np
import scanpy as sc
import anndata as ad

# Eight categorical hues in fixed order for the modules, gray for the genes left out of any
# module, a blue <-> red diverging map around a gray midpoint for the correlations, and its
# gray -> blue half for the similarities that cannot be negative.
MODULE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
UNASSIGNED_COLOR = '#e1e0d9'
DIVERGING = LinearSegmentedColormap.from_list(
    'scantropy_diverging', ['#104281', '#2a78d6', '#f0efec', '#e34948', '#8f1d1d'])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    'scantropy_sequential', ['#f0efec', '#2a78d6', '#104281'])

# Sizes in inches of a clustered heatmap: each gene gets a CELL wide row and column, the heatmap
# side is kept between MIN_SIDE and MAX_SIDE, and the frame around it, the dendrogram (or the
# legend in its place) and the colour strip, stays the same however large the heatmap gets.
CELL, MIN_SIDE, MAX_SIDE = 0.1, 4.0, 25.0
BAND, STRIP = 1.5, 0.2

def anisotropy_heatmap(Es_dict: dict[str, np.ndarray],
                       rejected_dict: dict[str, np.ndarray],
                       prefix: str = 'dim',
                       figsize: tuple[int, int] = (10, 6),
                       ) -> None:
    
    """Plot a heatmap of the anisotropy test results for each group."""

    ndim = Es_dict[next(iter(Es_dict))].shape[0]  # Get the number of dimensions from the first entry
    idx = [f"{prefix}{i+1}" for i in range(ndim)]
    labelsize = min(8, 500 / ndim)  # shrink labels so every dimension still gets a tick

    # Plot the heatmap with 1 - Es, the excess variance share: 0 when the dimension carries its
    # isotropic share of the variance, higher the more it exceeds it. Negative values (below
    # the isotropic share) are not tested, so they are clipped as in the index.
    heatmap_df = 1 - pd.DataFrame(Es_dict, index=idx)
    plt.figure(figsize=figsize)
    sns.heatmap(heatmap_df.T, cmap="Reds", vmin=0, cbar=True, linewidths=.5, xticklabels=1)
    plt.title("Excess variance share per PC")
    plt.xticks(rotation=90, fontsize=labelsize)
    plt.tight_layout()
    plt.show()

    # Plot the heatmap with rejected dimensions (cbar kept as a legend, so both plots match in size)
    rejected_df = pd.DataFrame(rejected_dict, index=idx)
    plt.figure(figsize=figsize)
    ax = sns.heatmap(rejected_df.T, cmap=sns.color_palette(["tab:blue", "tab:red"], as_cmap=True), vmin=0, vmax=1,cbar=True, linewidths=.5, xticklabels=1)
    ax.collections[0].colorbar.set_ticks([0.25, 0.75], labels=["kept", "rejected"])
    plt.title("H0 (isotropy) across groups")
    plt.xticks(rotation=90, fontsize=labelsize)
    plt.tight_layout()
    plt.show()

    return None

@overload
def plot_gene_by_dim(corr_result: dict,
                     rejected_dict: dict[str, np.ndarray],
                     n: int = 20,
                     group: str = 'all',
                     prefix: str = 'dim',
                     ncols: int = 3,
                     figsize: tuple[float, float] | None = None,
                     show: Literal[True] = True) -> None: ...


@overload
def plot_gene_by_dim(corr_result: dict,
                     rejected_dict: dict[str, np.ndarray],
                     n: int = 20,
                     group: str = 'all',
                     prefix: str = 'dim',
                     ncols: int = 3,
                     figsize: tuple[float, float] | None = None,
                     *,
                     show: Literal[False]) -> dict[str, Figure]: ...


@overload
def plot_gene_by_dim(corr_result: dict,
                     rejected_dict: dict[str, np.ndarray],
                     n: int = 20,
                     group: str = 'all',
                     prefix: str = 'dim',
                     ncols: int = 3,
                     figsize: tuple[float, float] | None = None,
                     show: bool = True) -> dict[str, Figure] | None: ...


def plot_gene_by_dim(corr_result: dict,
                     rejected_dict: dict[str, np.ndarray],
                     n: int = 20,
                     group: str = 'all',
                     prefix: str = 'dim',
                     ncols: int = 3,
                     figsize: tuple[float, float] | None = None,
                     show: bool = True) -> dict[str, Figure] | None:
    """Plot the most strongly correlated features of each anisotropic dimension.

    One figure per group, titled with the group name, with that group's anisotropic dimensions
    laid out on a grid of `ncols` columns as separate subplots. Each subplot is a lollipop
    chart: the top n features on the y axis, their Pearson correlation with the dimension on
    the x axis (-1 to 1).

    Every figure uses the same grid cell, so a subplot comes out the same size in every group,
    however many dimensions the group has and however long its feature names are. A group with
    fewer dimensions than `ncols` leaves the last cells of its grid empty instead of getting a
    narrower figure, because a notebook scales a figure to the width of the output area and a
    narrower one would be displayed larger.

    Parameters
    ----------
    corr_result : dict
        Output of `pearson_corr_coeff`, as stored in `.uns['scantropy']['raw_correlations']`:
        'correlations' maps group -> (n_full_features, n_reduced_features) array and
        'feature_names' holds the names of the full features.
    rejected_dict : dict[str, np.ndarray]
        Output of `group_anisotropy`: group -> boolean array of shape (n_reduced_features,)
        flagging anisotropic dimensions.
    n : int, default 20
        Number of most strongly correlated features to plot per dimension.
    group : str, default 'all'
        Group to plot. 'all' plots one figure per group.
    prefix : str, default 'dim'
        Name used for the reduced dimensions in the subplot titles, numbered from 1 as in
        `anisotropy_heatmap`.
    ncols : int, default 3
        Number of subplot columns; dimensions fill the grid row by row.
    figsize : tuple[float, float], optional
        Size in inches of a single subplot, its title and labels excluded, not of the whole
        figure: the figure is this scaled by the grid shape, plus the margins. Sizing the
        figure itself would divide the space by the grid and so shrink the subplots of a group
        with many dimensions. Defaults to 3.0 x max(2.0, 0.15 * n).
    show : bool, default True
        Whether to draw the figures. Set to False to get them back instead of drawing them.

    Returns
    -------
    dict[str, Figure] | None
        None when `show` is True, otherwise the figure of each plotted group.
    """
    from .correlations import top_corr_by_dim

    if n < 1 or ncols < 1:
        raise ValueError(f"n and ncols must be at least 1, got n={n!r} and ncols={ncols!r}.")

    top_corr = top_corr_by_dim(corr_result, rejected_dict, n=n)
    if group != 'all' and group not in top_corr:
        raise ValueError(f"Unknown group {group!r}. Available groups: {sorted(top_corr)}")

    # Inches kept free around a subplot for the feature names, the labels and the title, plus a
    # header band for the group name. A 5pt character is about 0.045 in wide, and the longest
    # feature name is taken over every group, so a subplot is the same size in each figure.
    features = [feat for dims in top_corr.values()
                for pairs in dims.values() for feat, _ in pairs]
    left = 0.045 * max(map(len, features), default=0) + 0.1
    right, top, bottom, header = 0.15, 0.25, 0.45, 0.35
    sub_w, sub_h = figsize or (3.0, max(2.0, 0.15 * n))
    cell_w, cell_h = left + sub_w + right, top + sub_h + bottom

    figures = {}
    for name, dims in top_corr.items():
        if group not in ('all', name):
            continue
        if not dims:
            print(f"{name}: no anisotropic dimensions, nothing to plot")
            continue

        nrows = -(-len(dims) // ncols)
        fig_w, fig_h = ncols * cell_w, nrows * cell_h + header
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, dpi=200, layout='none',
                                 figsize=(fig_w, fig_h))
        fig.suptitle(name, y=1 - header / 2 / fig_h, va='center')

        # Place the subplots by hand: a layout engine gives each one whatever its own labels
        # leave over, so the same dimension would come out a different size between groups.
        for i, ax in enumerate(axes.ravel()):
            row, col = divmod(i, ncols)
            ax.set_position([(col * cell_w + left) / fig_w,
                             ((nrows - 1 - row) * cell_h + bottom) / fig_h,
                             sub_w / fig_w, sub_h / fig_h])
            ax.set_visible(i < len(dims))
        # Every figure keeps all ncols columns, because a notebook scales a figure to the
        # width of the output area; this invisible artist stops bbox_inches='tight' from
        # cropping the empty ones away again.
        fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                                 fill=False, ec='none'))

        for ax, dim in zip(axes.ravel(), sorted(dims), strict=False):  # the grid can have more axes than dims (NOTE: Luca, you should check this)
            # Sort ascending so the most negatively correlated feature sits at the bottom.
            genes, vals = zip(*sorted(dims[dim], key=lambda item: item[1]), strict=True)
            y = np.arange(len(genes))
            colors = np.where(np.asarray(vals) >= 0, "tab:blue", "tab:red")

            ax.axvline(0, color="0.5", lw=0.8)
            ax.hlines(y, 0, vals, colors=colors, lw=1)
            ax.scatter(vals, y, c=colors, s=6, zorder=3)

            ax.set(yticks=y, yticklabels=genes, ylim=(-1, len(genes)), xlim=(-1, 1),
                   title=f"{prefix}{dim + 1}")
            ax.tick_params(axis='y', length=0, pad=1, labelsize=5)
            ax.tick_params(axis='x', labelsize=6)
            ax.title.set_size(8)
            ax.spines[['top', 'right']].set_visible(False)

        for ax in axes.ravel()[:len(dims)][-ncols:]:  # bottom-most subplot of each column
            ax.set_xlabel("Pearson r", fontsize=7)
        figures[name] = fig

    if show:
        plt.show()
        return None
    for fig in figures.values():  # closed, so a notebook shows them once and not twice
        plt.close(fig)
    return figures

def _outline_blocks(grid: ClusterGrid, blocks: dict[str, list[str]]) -> None:
    """Outline each block of a clustered heatmap on the diagonal and write its name next to it.

    A block is a cluster cut from the dendrogram, so its members are adjacent in the heatmap. The
    name sits right of the block's top edge, or left of its bottom edge when the block ends too
    close to the right side of the heatmap for the name to fit.
    """
    order = grid.data2d.index  # rows in the order of the heatmap
    for name, members in blocks.items():
        pos = np.flatnonzero(order.isin(members))
        start, size = pos[0], len(pos)
        grid.ax_heatmap.add_patch(Rectangle((start, start), size, size, fill=False,
                                            ec='#0b0b0b', lw=0.8))
        right = (start + size) / len(order) < 0.9
        grid.ax_heatmap.text(start + size + 0.5 if right else start - 0.5,
                             start + 0.5 if right else start + size - 0.5,
                             name, fontsize=7, va='center', ha='left' if right else 'right',
                             bbox={'fc': 'white', 'ec': 'none', 'pad': 0.6, 'alpha': 0.85})

def _draw_cut(ax: plt.Axes, max_dist: float) -> None:
    """Draw the height at which the tree was cut on a row dendrogram, whose x axis holds the merge
    heights. seaborn ends that axis just past the highest merge, so it is widened to show a cut above it."""
    ax.axvline(max_dist, color='#0b0b0b', ls='--', lw=0.8)
    left, right = ax.get_xlim()  # inverted: the highest merge is on the left
    ax.set_xlim(max(left, 1.05 * max_dist), right)

def _clustermap_layout(labels: pd.Index,
                       figsize: tuple[float, float] | None = None) -> tuple[dict, dict]:
    """Keyword arguments of `sns.clustermap` and rc parameters that size a clustered heatmap by its
    number of rows, so that each gets CELL inches and a label that fills most of it.

    The heatmap grows with the rows, instead of their labels shrinking into a blur in a figure of
    fixed size. seaborn takes the dendrogram, the colour strip and the colorbar as fractions of the
    figure, so they are converted here from fixed sizes in inches, or they would grow along with
    the heatmap. seaborn makes room for the labels within `clustermap` itself, so the rc parameters,
    which set their size, have to be in place by then: use them as `with plt.rc_context(rc):`
    around the call. `figsize`, if given, is the (width, height) of the heatmap in inches, in place
    of CELL per row, and the labels shrink to fit it.
    """
    n = len(labels)
    side = float(np.clip(CELL * n, MIN_SIDE, MAX_SIDE))
    width, height = figsize or (side, side)
    labelsize = min(8, 0.8 * 72 * min(width, height) / n)  # a label fills 80% of its row
    grid_w, grid_h = BAND + STRIP + width, BAND + STRIP + height
    # Room for the labels right of and below the heatmap: a character is about 0.009 in wide per
    # point of font size, as in plot_gene_by_dim.
    room = 0.009 * labelsize * max(len(str(label)) for label in labels)
    fig_w, fig_h = grid_w + room, grid_h + room
    # The ratios are of the grid of axes, which leaves out the room for the labels, as (row, col):
    # the row dendrogram takes width, the col one height. cbar_pos is of the figure, and puts the
    # colorbar in the empty corner left of the legend.
    size = {'figsize': (fig_w, fig_h),
            'dendrogram_ratio': (BAND / grid_w, BAND / grid_h),
            'colors_ratio': (STRIP / grid_w, STRIP / grid_h),
            'cbar_pos': (0.2 / fig_w, 1 - 1.4 / fig_h, 0.15 / fig_w, 1.2 / fig_h)}
    rc = {'figure.dpi': 200, 'xtick.labelsize': labelsize, 'ytick.labelsize': labelsize}
    return size, rc

def plot_modules(sim: pd.DataFrame,
                 Z: np.ndarray,
                 modules: dict[str, list[str]],
                 max_dist: float | None = None,
                 title: str | None = None,
                 figsize: tuple[float, float] | None = None) -> ClusterGrid:
    """Clustered heatmap of a group's gene x gene similarity, genes coloured by module and each
    module outlined and named on the diagonal.

    Parameters
    ----------
    sim : pd.DataFrame
        Gene x gene similarity matrix, indexed by gene names on both axes.
    Z : np.ndarray
        Linkage of the genes, as returned by `scipy.cluster.hierarchy.linkage`.
    modules : dict[str, list[str]]
        One group's entry of `get_modules`: 'module_k' -> genes, hub genes first.
    max_dist : float, optional
        Height at which the tree was cut, drawn as a dashed line on the dendrogram.
    title : str, optional
        Title of the figure, typically the group name.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap itself, not of the whole figure: the dendrogram, the legend
        and the gene names are added around it, and the names shrink to fit. Defaults to 0.1 in
        per gene, between 4 and 25 in a side.

    Returns
    -------
    ClusterGrid
        The seaborn grid, which holds the figure.

    Notes
    -----
    Modules past the eighth are drawn in gray, like the genes in no module, but are still
    outlined and named. The colour scale is set by the 99th percentile of the absolute
    off-diagonal similarities rather than by +-1, because the correlations between genes of
    single cells are mostly small.

    The figure grows with the genes, 0.1 in per row and column with the heatmap between 4 and
    25 in a side, so that their names stay legible, unless `figsize` is given.
    """
    # strict=False: the modules past the eighth get no colour (NOTE: Luca, you should check this)
    color_of = {gene: color for color, genes in zip(MODULE_COLORS, modules.values(), strict=False) for gene in genes}
    colors = pd.Series([color_of.get(gene, UNASSIGNED_COLOR) for gene in sim.index],
                       index=sim.index, name='module')
    off_diag = np.abs(sim.to_numpy()[~np.eye(len(sim), dtype=bool)])
    vmax = max(np.quantile(off_diag, 0.99), 0.1)

    size, rc = _clustermap_layout(sim.index, figsize)
    with plt.rc_context(rc):
        grid = sns.clustermap(sim, row_linkage=Z, col_linkage=Z, row_colors=colors, col_colors=colors,
                              cmap=DIVERGING, center=0, vmin=-vmax, vmax=vmax,
                              xticklabels=1, yticklabels=1, cbar_kws={'label': 'Spearman ρ'}, **size)
    grid.ax_heatmap.tick_params(length=0)
    grid.ax_cbar.tick_params(labelsize=7)  # the rc parameters sized its ticks like the genes
    grid.ax_heatmap.set(xlabel='', ylabel='')
    _outline_blocks(grid, modules)

    # The row dendrogram has the merge heights on its x axis, so the cut is a vertical line there.
    if max_dist is not None:
        _draw_cut(grid.ax_row_dendrogram, max_dist)

    # The matrix is symmetric, so the column dendrogram repeats the row one: its space holds
    # the legend instead.
    legend_ax = grid.ax_col_dendrogram
    legend_ax.clear()
    legend_ax.axis('off')
    handles = [Patch(color=color, label=f"{key} ({len(genes)}): {', '.join(genes[:3])}")
               for color, (key, genes) in zip(MODULE_COLORS, modules.items(), strict=False)] # NOTE: Luca, you should check this
    legend_ax.legend(handles=handles, loc='center left', ncol=2, frameon=False, fontsize=7)
    # A fixed distance from the top, so the title stays clear of the legend in a large figure.
    grid.figure.suptitle(title, y=1 - 0.15 / grid.figure.get_figheight(), va='top')
    return grid

def plot_metamodules(sim: pd.DataFrame,
                     Z: np.ndarray,
                     metamodules: pd.DataFrame,
                     max_dist: float | None = None,
                     title: str | None = None,
                     figsize: tuple[float, float] | None = None) -> ClusterGrid:
    """Clustered heatmap of the module x module Jaccard index, modules coloured by metamodule and
    each metamodule outlined and named on the diagonal.

    Parameters
    ----------
    sim : pd.DataFrame
        Module x module Jaccard index, indexed by 'group (module_k)' on both axes.
    Z : np.ndarray
        Linkage of the modules, as returned by `scipy.cluster.hierarchy.linkage`.
    metamodules : pd.DataFrame
        Table of `get_metamodules` with all its columns: one row per metamodule, with its 'name',
        its 'genes' and, in 'group_info', the modules it was built from.
    max_dist : float, optional
        Height at which the tree was cut, drawn as a dashed line on the dendrogram.
    title : str, optional
        Title of the figure.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap itself, not of the whole figure: the dendrogram, the legend
        and the module names are added around it, and the names shrink to fit. Defaults to 0.1 in
        per module, between 4 and 25 in a side.

    Returns
    -------
    ClusterGrid
        The seaborn grid, which holds the figure.

    Notes
    -----
    Metamodules past the eighth are drawn in gray, like the modules in no metamodule, but are
    still outlined and named. The colour scale is set by the 99th percentile of the off-diagonal Jaccard
    indices rather than by 1, because most modules share few genes.

    The figure grows with the modules, 0.1 in per row and column with the heatmap between 4 and
    25 in a side, so that their names stay legible, unless `figsize` is given.
    """
    # strict=False: the metamodules past the eighth get no colour
    color_of = {module: color for color, modules in zip(MODULE_COLORS, metamodules['group_info'], strict=False) # NOTE: Luca, you should check this
                for module in modules}
    colors = pd.Series([color_of.get(module, UNASSIGNED_COLOR) for module in sim.index],
                       index=sim.index, name='metamodule')
    off_diag = sim.to_numpy()[~np.eye(len(sim), dtype=bool)]
    vmax = max(np.quantile(off_diag, 0.99), 0.1)

    size, rc = _clustermap_layout(sim.index, figsize)
    with plt.rc_context(rc):
        grid = sns.clustermap(sim, row_linkage=Z, col_linkage=Z, row_colors=colors, col_colors=colors,
                              cmap=SEQUENTIAL, vmin=0, vmax=vmax,
                              xticklabels=1, yticklabels=1, cbar_kws={'label': 'Jaccard index'}, **size)
    grid.ax_heatmap.tick_params(length=0)
    grid.ax_cbar.tick_params(labelsize=7)  # the rc parameters sized its ticks like the modules
    grid.ax_heatmap.set(xlabel='', ylabel='')
    _outline_blocks(grid, dict(zip(metamodules['name'], metamodules['group_info'], strict=True)))

    # The row dendrogram has the merge heights on its x axis, so the cut is a vertical line there.
    if max_dist is not None:
        _draw_cut(grid.ax_row_dendrogram, max_dist)

    # The matrix is symmetric, so the column dendrogram repeats the row one: its space holds
    # the legend instead.
    legend_ax = grid.ax_col_dendrogram
    legend_ax.clear()
    legend_ax.axis('off')
    handles = [Patch(color=color, label=f"{name} ({len(genes)}): {', '.join(genes[:3])}")
               for color, name, genes in zip(MODULE_COLORS, metamodules['name'], metamodules['genes'], strict=False)] # NOTE: Luca, you should check this
    legend_ax.legend(handles=handles, loc='center left', ncol=2, frameon=False, fontsize=7)
    # A fixed distance from the top, so the title stays clear of the legend in a large figure.
    grid.figure.suptitle(title, y=1 - 0.15 / grid.figure.get_figheight(), va='top')
    return grid

def plot_scored_modules(adata: ad.AnnData,
                        keys: list[str],
                        basis: str,
                        ncols: int = 3,
                        **kwargs: Any) -> None:
    """Plot module scores from ``.obs`` on an embedding, one panel per score, `ncols` per row.

    Each panel is titled with its ``.obs`` key, 'group module_k'. Cells with a NaN score (the
    other groups, when `score_modules` masks them) are drawn in grey. `kwargs` go to
    `sc.pl.embedding`.
    """
    sc.pl.embedding(adata, basis=basis, color=keys, title=keys, ncols=ncols, **kwargs)