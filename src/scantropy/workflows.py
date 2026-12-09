"""
User facing module for the workflow of the scantropy package.

Throughout, *cells* are the observations of the AnnData object (rows, ``.obs``) and *genes*
its features (columns, ``.var``). Other modalities work the same way, e.g. spots or beads as
cells and peaks or proteins as genes.
"""

import warnings

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

from .anisotropy import group_anisotropy
from .correlations import pearson_corr_coeff, top_corr
from .modules import get_modules, get_metamodules
from .plotting import plot_gene_by_dim, plot_scored_modules


def compute_anisotropy(adata: anndata.AnnData,
                       groupby: str,
                       alpha: float = 0.01,
                       pca_key: str = "X_pca",
                       plot: bool = True,
                       figsize: tuple[int, int] = (10, 6),
                       prefix: str = 'dim',
                       ) -> None:
    """Test the anisotropy of the groups of an AnnData object and score each cell (observation) with the anisotropy index of its group.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing a PCA representation in ``.obsm[pca_key]``.
    groupby : str
        Key of the column in ``.obs`` holding categorical group labels, e.g. cell types or clusters.
        To score cells without labels, cluster them first (e.g. with ``sc.tl.leiden``) and pass the clusters.
    alpha : float, default 0.01
        Significance level for the anisotropy test.
    pca_key : str, default 'X_pca'
        Key in ``.obsm`` where the PCA representation is stored.
    plot : bool, default True
        If True, plot the group x dimension heatmap of the anisotropy test results.
    figsize : tuple[int, int], default (10, 6)
        Size of the heatmap figure. Only used when ``plot`` is True.
    prefix : str, default 'dim'
        Prefix for the dimension labels in the heatmap.

    Returns
    -------
    None
        Results are stored in ``adata``: per-cell indices (the index of each cell's group) in
        ``.obs['anisotropy_index']`` and group results in
        ``.uns['scantropy']['group_anisotropy']``, together with the ``groupby`` and ``pca_key``
        they were computed with.
    """

    group_anisotropy(adata,
                     groupby=groupby,
                     alpha=alpha,
                     pca_key=pca_key,
                     plot=plot,
                     figsize=figsize,
                     prefix=prefix)
    adata.uns['scantropy']['group_anisotropy'].update(groupby=groupby, pca_key=pca_key)  # so `compute_modules` reads the same cells and PCA

    return None


def plot_genes(adata: anndata.AnnData,
               n: int = 20,
               group: str = 'all',
               prefix: str = 'dim',
               ncols: int = 3,
               figsize: tuple[float, float] | None = None,
               show: bool = True) -> dict | None:
    """Plot the most strongly correlated genes for each anisotropic dimension of each group.
    
    Requires that ``compute_modules`` has been run, which stores gene correlations in ``adata.uns['scantropy']['raw_correlations']``

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object having a valid ``.uns['scantropy']['raw_correlations']`` entry, which is created by ``compute_modules``.
    n : int, default 20
        Number of most strongly correlated genes to plot per dimension.
    group : str, default 'all'
        Group to plot. 'all' plots one figure per group.
    prefix : str, default 'dim'
        Name used for the reduced dimensions in the subplot titles, numbered from 1 as in
        ``anisotropy_heatmap``.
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
        None when ``show`` is True, otherwise the figure of each plotted group.
    """


    if 'scantropy' not in adata.uns or 'raw_correlations' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['raw_correlations'] not found. Run `compute_modules` first.")

    res = plot_gene_by_dim(corr_result=adata.uns['scantropy']['raw_correlations'],
                     rejected_dict=adata.uns['scantropy']['group_anisotropy']['rejected_results'],
                     n=n,
                     group=group,
                     prefix=prefix,
                     ncols=ncols,
                     figsize=figsize,
                     show=show)
    return res


def compute_modules(adata: anndata.AnnData,
               n: int = 30,
               threshold: float = 0.3,
               max_dist: float = 0.5,
               custom_dist: dict[str, float] | None = None,
               min_size: int = 5,
               plot: bool | str | list[str] = False,
               figsize: tuple[float, float] | None = None,
               layer: str | None = None,
               mask_var: str | np.ndarray | None = None,
               min_nonzero_obs: int = 10,
               min_nonzero_frac: float = 0.05,
               min_std: float = 0.01) -> None:
    """Compute scantropy modules: correlate the anisotropic dimensions with the genes of each group, keep the most correlated ones and cluster them. Requires that ``compute_anisotropy`` has been run with ``groupby``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object processed by scantropy via ``compute_anisotropy`` with ``groupby``. See ``compute_anisotropy`` for details.
    n : int, default 30
        Number of most strongly correlated genes (by absolute correlation) to keep
        per anisotropic dimension, before the threshold is applied.
    threshold : float, default 0.3
        Minimum absolute correlation a gene has to reach in a dimension to be kept for
        that anisotropic dimension. Fewer than ``n`` genes are kept from a dimension when not that many
        clear the threshold, and a group whose dimensions hold nothing above it maps to an
        empty list. Set to 0 to keep the top ``n`` genes of every dimension.
    max_dist : float, default 0.5
        When creating modules, the height at which the dendrogram is cut, in units of 1 - the
        correlation between profiles, a gene's profile being its row of the group's gene x gene
        correlation matrix: the profiles of a module's genes correlate above 1 - max_dist on
        average. Lower it for more, tighter modules. Ranges from 0, where only genes with
        identical profiles merge, to 2, from which all of a group's genes fall in a single cluster.
    custom_dist : dict[str, float], optional
        {'group': height} at which that group's dendrogram is cut, in place of ``max_dist``. Sometimes
        different groups have different expected structures, so this allows for more fine-grained
        control. Groups not listed are cut at ``max_dist``.
    min_size : int, default 5
        When creating modules, the minimum number of genes for a cluster to be kept as a module.
    plot : bool, str or list[str], default False
        Groups whose clustered heatmap to draw, see ``plot_modules``: 'all' for every group, a list
        of group names for those only, False for none. True is the same as 'all'.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap of each group, not of the whole figure: the dendrogram, the
        legend and the gene names are added around it, see ``plot_modules``. Defaults to 0.1 in per
        gene, between 4 and 25 in a side. Only used when ``plot`` is set.
    layer : str, optional
        Key in ``.layers`` where the expression matrix is stored. If not specified, ``adata.X`` is used.
        Expected to hold library size and log-normalised values, matching the expression matrix the PCA was computed
        from before any per-gene scaling. Scaled data leaves the correlations unchanged but
        makes ``min_nonzero_obs``, ``min_nonzero_frac`` and ``min_std`` inert.
    mask_var : str or np.ndarray, optional
        Subset of the genes to correlate, as in scanpy: the name of a boolean column of
        ``.var`` (``'highly_variable'``, say) or a boolean array of length ``adata.n_vars``,
        where True keeps a gene. ``.uns['scantropy']['raw_correlations']`` then holds only the
        kept genes, their names included. If not specified, every gene in ``layer`` is used.
    min_nonzero_obs : int, default 10
        Minimum number of cells of a group in which a gene has to be non-zero for its
        correlations to be kept.
    min_nonzero_frac : float, default 0.05
        Minimum fraction of the cells of a group in which a gene has to be non-zero for
        its correlations to be kept. Combined with ``min_nonzero_obs`` so that a gene has to
        clear both floors.
    min_std : float, default 0.01
        Minimum within-group standard deviation, in the units of the expression matrix, that a gene has
        to reach for its correlations to be kept.

    Returns
    -------
    None
        Modules are stored in ``adata.uns['scantropy']['modules']`` and the correlations they
        come from in ``.uns['scantropy']['raw_correlations']``, together with the ``groupby``
        and ``layer`` they were computed with."""

    if 'scantropy' not in adata.uns or 'group_anisotropy' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['group_anisotropy'] not found. Run `compute_anisotropy` with `groupby` first.")

    if layer is None:
        warnings.warn("Using adata.X to compute correlations. A log-normalised & unscaled matrix is expected, matching the representation the PCA was computed from: scaled data leaves the correlations unchanged but makes the sparsity and variance QC inert." \
        " Set the `layer` parameter to a `.layers` key to pick a different representation or ensure that `adata.X` is a log-normalised & unscaled matrix.")
    if isinstance(mask_var, str):
        if mask_var not in adata.var.columns:
            raise ValueError(f"mask_var {mask_var!r} is not a column of adata.var. "
                             "Pass the name of a boolean `.var` column or a boolean array.")
        mask_var = adata.var[mask_var].to_numpy()

    groupby, pca_key = (adata.uns['scantropy']['group_anisotropy'][key] for key in ('groupby', 'pca_key'))
    raw = pearson_corr_coeff(
        data_reduced=adata.obsm[pca_key],
        data_full=adata.layers[layer] if layer is not None else adata.X,
        groupby=adata.obs[groupby].to_numpy(),
        feature_names=adata.var_names.to_numpy(),
        mask_var=mask_var,
        min_nonzero_obs=min_nonzero_obs,
        min_nonzero_frac=min_nonzero_frac,
        min_std=min_std,
    )
    raw.update(groupby=groupby, layer=layer)  # so `get_modules` reads the same cells and matrix
    adata.uns['scantropy']['raw_correlations'] = raw

    adata.uns['scantropy']['correlations'] = top_corr(adata.uns['scantropy']['raw_correlations'],
                                                      rejected_dict=adata.uns['scantropy']['group_anisotropy']['rejected_results'],
                                                      n=n,
                                                      threshold=threshold)

    adata.uns['scantropy']['modules'] = get_modules(adata,
                                                    max_dist=max_dist,
                                                    custom_dist=custom_dist,
                                                    min_size=min_size,
                                                    plot=plot,
                                                    figsize=figsize)
    
    return None

def compute_metamodules(adata: anndata.AnnData,
                        max_dist: float = 0.9,
                        min_frac: float = 0.5,
                        min_size: int = 5,
                        plot: bool = False,
                        figsize: tuple[float, float] | None = None,
                        verbose: bool = False,
                        ) -> None:
    """Compute metamodules from the modules stored in ``adata.uns['scantropy']['modules']``. Requires that ``compute_modules`` has been run.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object containing the modules.
    max_dist : float, default 0.9
        Height at which the dendrogram of modules is cut, in units of 1 - Jaccard: the modules of a
        metamodule have a Jaccard index above 1 - max_dist on average. Ranges from 0, where only
        modules with identical genes merge, to 1, from which all modules fall in a single cluster.
        Raise it to merge more modules, lower it to split them.
        As the default parameter might not
        always be optimal, we recommend to check and eventually fine-tune it by setting ``plot=True``.
    min_frac : float, default 0.5
        Minimum fraction of a metamodule's modules a gene has to be in to be kept, and at least two
        of them.
    min_size : int, default 5
        Minimum number of genes for a metamodule to be kept.
    plot : bool, default False
        Whether to draw the clustered heatmap of the modules, see ``plot_metamodules``.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap, not of the whole figure: the dendrogram, the legend and the
        module names are added around it, see ``plot_metamodules``. Defaults to 0.1 in per module,
        between 4 and 25 in a side. Only used when ``plot`` is True.
    verbose : bool, default False
        Whether ``metamodules_info`` holds all its columns, or only 'name', 'genes' and 'group'.

    Returns
    -------
    None
        Metamodules are stored in ``adata.uns['scantropy']['metamodules']`` and a pandas DataFrame
        describing them, one row per metamodule, in ``adata.uns['scantropy']['metamodules_info']``.
    """

    if 'scantropy' not in adata.uns or 'modules' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['modules'] not found. Run `compute_modules` first.")

    metamodules, table = get_metamodules(adata.uns['scantropy']['modules'],
                                            max_dist=max_dist,
                                             min_frac=min_frac,
                                             min_size=min_size,
                                             plot=plot,
                                             figsize=figsize,
                                             verbose=verbose)

    adata.uns['scantropy']['metamodules'] = metamodules
    # anndata cannot write list cells, so the stored table joins them; the lists are in 'metamodules'.
    lists = [col for col in ('genes', 'group', 'group_info') if col in table]
    adata.uns['scantropy']['metamodules_info'] = table.assign(**{col: table[col].map(', '.join) for col in lists})

    return None

def score_modules(adata: anndata.AnnData,
                  groups: str | list[str] = 'all',
                  basis: str | None = None,
                  mask_others: bool = True,
                  plot: bool = True,
                  ncols: int = 3,
                  cmap: str = 'Blues',
                  vmax: str = 'p99',
                  keep: bool = False,
                  **kwargs) -> None:
    """Score every cell on the modules of the given groups with ``sc.tl.score_genes``.

    Requires ``compute_modules``. Scores are computed on the expression matrix the modules were built from,
    the ``layer`` passed to ``compute_modules`` (``.X`` if none), and stored in ``.obs``
    as 'group module_k', e.g. 'Monocytes module_2'.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with modules in ``.uns['scantropy']['modules']``.
    groups : str or list[str], default 'all'
        Groups whose modules to score: 'all' for every group, a group name, or a list of them.
        A list also sets the order of the plots, e.g. following biological knowledge or
        trajectory inference results. With 'all', groups are plotted in alphabetical order.
    basis : str, optional
        Name of the ``.obsm`` basis to plot the scores on, e.g. 'umap', 'tsne' or 'pca'; the
        ``'X_'`` prefix is optional, as in ``sc.pl.embedding``. Required when ``plot`` is True, ignored
        otherwise.
    mask_others : bool, default True
        Whether to set the score of cells outside the module's group to NaN, or keep the score
        ``sc.tl.score_genes`` gave them.
    plot : bool, default True
        Whether to draw the scores on the embedding, see ``plot_scored_modules``.
    ncols : int, default 3
        Number of panels per row. Only used when ``plot`` is True.
    cmap : str, default 'Blues'
        Colormap to use for the plots. Only used when ``plot`` is True.
    vmax : str, default 'p99'
        Maximum value for the color scale. Only used when ``plot`` is True.
    keep : bool, default False
        Whether to leave the scores in ``.obs``. If False they are dropped once plotted.
    **kwargs
        Passed to ``sc.pl.embedding``, e.g. ``cmap``, ``vmin``, ``size``. Only used when ``plot`` is True.

    Returns
    -------
    None
        Scores are stored in ``.obs['group module_k']`` when ``keep`` is True.
    """
    if 'scantropy' not in adata.uns or 'modules' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['modules'] not found. Run `compute_modules` first.")
    if plot and basis is None:
        raise ValueError(f"`basis` is required when `plot` is True. Available bases: {list(adata.obsm)}")
    if plot and basis not in adata.obsm and f'X_{basis}' not in adata.obsm:  # fail before .obs is touched
        raise ValueError(f"Basis {basis!r} not found in adata.obsm. Available bases: {list(adata.obsm)}")

    raw = adata.uns['scantropy']['raw_correlations']  # the groupby and layer the modules were built from
    labels = adata.obs[raw['groupby']].astype(str).to_numpy()
    modules = {str(group): mods for group, mods in adata.uns['scantropy']['modules'].items()}

    if isinstance(groups, str):
        groups = list(modules) if groups == 'all' else [groups]  # a single group, not its characters
    groups = [str(group) for group in groups]
    unknown = set(groups).difference(modules)
    if unknown:
        raise ValueError(f"Unknown group(s) {sorted(unknown)} in `groups`. Available groups: {sorted(modules)}")

    keys = []
    for group in groups:
        if not modules[group]:
            print(f"{group}: no modules, nothing to score")
            continue
        for name, genes in modules[group].items():
            key = f'{group} {name}'
            sc.tl.score_genes(adata, [str(gene) for gene in genes],  # read back from .h5ad as np.str_
                              score_name=key, layer=raw.get('layer'), use_raw=False)
            if mask_others:
                adata.obs.loc[labels != group, key] = np.nan
            keys.append(key)

    if plot and keys:
        plot_scored_modules(adata, keys, basis=basis, ncols=ncols, cmap=cmap, vmax=vmax, **kwargs)

    if not keep:
        adata.obs.drop(columns=keys, inplace=True)

    return None

def score_metamodules(adata: anndata.AnnData,
                      metamodules: str | list[str] = 'all',
                      basis: str | None = None,
                      mask_others: bool = True,
                      plot: bool = True,
                      ncols: int = 3,
                      cmap: str = 'Reds',
                      vmax: str = 'p99',
                      keep: bool = False,
                      **kwargs) -> None:
    """Score every cell on the given metamodules with ``sc.tl.score_genes``.

    Requires ``compute_metamodules``. As in ``score_modules``, scores are computed on the expression
    matrix the modules were built from, the ``layer`` passed to ``compute_modules`` (``.X`` if
    none), and stored in ``.obs`` under the metamodule's name, e.g. 'meta_1'.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with metamodules in ``.uns['scantropy']['metamodules']``.
    metamodules : str or list[str], default 'all'
        Metamodules to score: 'all' for every metamodule, a name such as 'meta_1', or a list of them.
    basis : str, optional
        Name of the ``.obsm`` basis to plot the scores on, e.g. 'umap', 'tsne' or 'pca'; the
        ``'X_'`` prefix is optional, as in ``sc.pl.embedding``. Required when ``plot`` is True, ignored
        otherwise.
    mask_others : bool, default True
        Whether to set the score of cells outside the groups whose modules built the metamodule to
        NaN, or keep the score ``sc.tl.score_genes`` gave them.
    plot : bool, default True
        Whether to draw the scores on the embedding, see ``plot_scored_modules``.
    ncols : int, default 3
        Number of panels per row. Only used when ``plot`` is True.
    cmap : str, default 'Reds'
        Colormap to use for the plots. Only used when ``plot`` is True.
    vmax : str, default 'p99'
        Maximum value for the color scale. Only used when ``plot`` is True.
    keep : bool, default False
        Whether to leave the scores in ``.obs``. If False they are dropped once plotted.
    **kwargs
        Passed to ``sc.pl.embedding``, e.g. ``vmin``, ``size``. Only used when ``plot`` is True.

    Returns
    -------
    None
        Scores are stored in ``.obs['meta_k']`` when ``keep`` is True.
    """
    if 'scantropy' not in adata.uns or 'metamodules' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['metamodules'] not found. Run `compute_metamodules` first.")
    if plot and basis is None:
        raise ValueError(f"`basis` is required when `plot` is True. Available bases: {list(adata.obsm)}")
    if plot and basis not in adata.obsm and f'X_{basis}' not in adata.obsm:  # fail before .obs is touched
        raise ValueError(f"Basis {basis!r} not found in adata.obsm. Available bases: {list(adata.obsm)}")

    raw = adata.uns['scantropy']['raw_correlations']  # the groupby and layer the modules were built from
    labels = adata.obs[raw['groupby']].astype(str).to_numpy()
    stored = adata.uns['scantropy']['metamodules']
    if not stored:
        print("No metamodules, nothing to score")
        return None

    if isinstance(metamodules, str):
        metamodules = list(stored) if metamodules == 'all' else [metamodules]  # a single name, not its characters
    unknown = set(metamodules).difference(stored)
    if unknown:
        raise ValueError(f"Unknown metamodule(s) {sorted(unknown)} in `metamodules`. Available metamodules: {list(stored)}")

    for name in metamodules:
        sc.tl.score_genes(adata, [str(gene) for gene in stored[name]['genes']],  # read back from .h5ad as np.str_
                          score_name=name, layer=raw.get('layer'), use_raw=False)
        if mask_others:
            groups = [str(group) for group in stored[name]['groups']]
            adata.obs.loc[~np.isin(labels, groups), name] = np.nan

    if plot:
        plot_scored_modules(adata, metamodules, basis=basis, ncols=ncols, cmap=cmap, vmax=vmax, **kwargs)

    if not keep:
        adata.obs.drop(columns=metamodules, inplace=True)

    return None
