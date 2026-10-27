"""
User facing module for the workflow of the scantropy package.
"""

import warnings

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

from .anisotropy import group_anisotropy, multiscale_anisotropy
from .correlations import pearson_corr_coeff, top_corr
from .modules import get_modules, get_metamodules
from .plotting import plot_gene_by_dim, plot_scored_modules


def run_scantropy(adata: anndata.AnnData,
                  groupby: str | None = None,
                  feat_associations: bool = True,
                  alpha: float = 0.01,
                  pca_key: str = "X_pca",
                  quantify_anisotropy: bool = False,
                  resolution_min: float = 1,
                  resolution_max: float = 3,
                  resolution_levels: int = 5,
                  neighbors_key: str | None = None,
                  key_added: str = "scantropy_leiden_res",
                  return_details: bool = False,
                  plot: bool = True,
                  figsize: tuple[int, int] = (10, 6),
                  prefix: str = 'dim',
                  data_full: None | str = None,
                  mask_var: str | np.ndarray | None = None,
                  min_nonzero_obs: int = 10,
                  min_nonzero_frac: float = 0.05,
                  min_std: float = 0.01,
                  ) -> None:
    """Run the full scantropy workflow on an AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing a PCA representation in ``.obsm[pca_key]`` and a
        precomputed neighbors graph in ``.obsp['connectivities']``.
    groupby : str, optional
        Key of the column in ``.obs`` holding categorical group labels. If not given,
        only the multi-resolution analysis is run.
    feat_associations : bool, optional
        If True, compute Pearson correlations between the reduced dimensions and the
        original features within each group. Default is True.
    alpha : float, optional
        Significance level for the anisotropy test (default is 0.01).
    pca_key : str, optional
        Key in ``.obsm`` where the PCA representation is stored. Default is 'X_pca'.
        Must match the representation the neighbors graph was built on.
    quantify_anisotropy : bool, optional
        Whether to perform the multi-resolution anisotropy analysis. If False, ``groupby`` must be specified; the ``resolution_min``, ``resolution_max`` and ``resolution_levels``
        parameters are ignored, ``return_details`` has no effect, and ``adata.obs['anisotropy_score']`` is not written.    
    resolution_min : float, optional
        Minimum resolution parameter for leiden clustering. Default is 1. 
    resolution_max : float, optional
        Maximum resolution parameter for leiden clustering. Default is 3. 
    resolution_levels : int, optional
        Number of resolution levels between ``resolution_min`` and ``resolution_max``.
        Default is 5.
    neighbors_key : str, optional
        Use neighbors connectivities as adjacency. If not specified, leiden looks at .obsp['connectivities'] for connectivities (default storage place for pp.neighbors). 
        If specified, leiden looks at .obsp[.uns[neighbors_key]['connectivities_key']] for connectivities.
    key_added : str, optional
        Key in ``.obs`` where the leiden cluster labels are stored. Default is
        'scantropy_leiden_res{res}', where {res} is the resolution parameter.
    return_details : bool, optional
        If True, store the per-resolution scores in
        ``.uns['scantropy']['test_result_by_group']``. Default is False.
    plot : bool, optional
        If True, plot the group x dimension heatmap of the anisotropy test results.
        Default is True. Only used when ``groupby`` is given.
    figsize : tuple[int, int], optional
        Size of the heatmap figure. Default is (10, 6). Only used when ``plot`` is True.
    data_full : str, optional
        Key in ``.layers`` where the full data is stored. If not specified, ``adata.X`` is used. Only used when ``feat_associations`` is True.
        Expected to hold log-normalised values, matching the representation the PCA was computed
        from before any per-feature scaling. Scaled data leaves the correlations unchanged but
        makes ``min_nonzero_obs``, ``min_nonzero_frac`` and ``min_std`` inert.
    mask_var : str or np.ndarray, optional
        Subset of the features to correlate, as in scanpy: the name of a boolean column of
        ``.var`` (``'highly_variable'``, say) or a boolean array of length ``adata.n_vars``,
        where True keeps a feature. ``.uns['scantropy']['raw_correlations']`` then holds only the
        kept features, their names included. If not specified, every feature in ``data_full`` is used.
        Only used when ``feat_associations`` is True.
    min_nonzero_obs : int, optional
        Minimum number of observations of a group in which a feature has to be non-zero for its
        correlations to be kept. Default is 10. Only used when ``feat_associations`` is True.
    min_nonzero_frac : float, optional
        Minimum fraction of the observations of a group in which a feature has to be non-zero for
        its correlations to be kept. Default is 0.05. Combined with ``min_nonzero_obs`` so that a
        feature has to clear both floors. Only used when ``feat_associations`` is True.
    min_std : float, optional
        Minimum within-group standard deviation, in the units of the full data, that a feature has
        to reach for its correlations to be kept. Default is 0.01. Only used when
        ``feat_associations`` is True.

    Returns
    -------
    None
        Results are stored in ``adata``: per-observation scores in
        ``.obs['anisotropy_score']``, group results in
        ``.uns['scantropy']['group_anisotropy']`` and, when ``feat_associations`` is
        True, the correlations in ``.uns['scantropy']['raw_correlations']``, together with
        the ``groupby`` and ``data_full`` they were computed with.
    """

    if quantify_anisotropy == False and groupby is None:
        raise ValueError("Either `quantify_anisotropy` must be True, or `groupby` must be specified.")

    if quantify_anisotropy == True:
        multiscale_anisotropy(adata,
                            alpha=alpha,
                            resolution_min=resolution_min,
                            resolution_max=resolution_max,
                            resolution_levels=resolution_levels,
                            pca_key=pca_key,
                            neighbors_key=neighbors_key,
                            key_added=key_added,
                            return_details=return_details)
    else:
        print("Skipping multi-resolution analysis, running only group-level analysis.")

    if groupby is None:
        warnings.warn("groups not specified, running only multi resolution analysis")
        return None

    group_anisotropy(adata,
                     groupby=groupby,
                     alpha=alpha,
                     pca_key=pca_key,
                     plot=plot,
                     figsize=figsize,
                     prefix=prefix)

    if feat_associations:
        if data_full is None:
            warnings.warn("Using adata.X to compute correlations. A log-normalised & unscaled matrix is expected, matching the representation the PCA was computed from: scaled data leaves the correlations unchanged but makes the sparsity and variance QC inert." \
            " Set the `data_full` parameter to a `.layers` key to pick a different representation or ensure that `adata.X` is a log-normalised & unscaled matrix.")
        if isinstance(mask_var, str):
            if mask_var not in adata.var.columns:
                raise ValueError(f"mask_var {mask_var!r} is not a column of adata.var. "
                                 "Pass the name of a boolean `.var` column or a boolean array.")
            mask = adata.var[mask_var].to_numpy()
        else:
            mask = mask_var

        raw = pearson_corr_coeff(
            data_reduced=adata.obsm[pca_key],
            data_full=adata.layers[data_full] if data_full is not None else adata.X,
            groupby=adata.obs[groupby].to_numpy(),
            feature_names=adata.var_names.to_numpy(),
            mask_var=mask,
            min_nonzero_obs=min_nonzero_obs,
            min_nonzero_frac=min_nonzero_frac,
            min_std=min_std,
        )
        raw.update(groupby=groupby, data_full=data_full)  # so `get_modules` reads the same cells and matrix
        adata.uns['scantropy']['raw_correlations'] = raw

    return None

############### POSSIBLY DEPRECATE BELOW ###############
def plot_genes(adata: anndata.AnnData,
               n: int = 20,
               group: str = 'all',
               prefix: str = 'dim',
               ncols: int = 3,
               figsize: tuple[float, float] | None = None,
               show: bool = True) -> dict | None:
    """Plot the most strongly correlated features for each anisotropic dimension of each group.
    
    Requires that ``run_scantropy`` has been run with ``feat_associations=True``, which stores feature correlations in ``adata.uns['scantropy']['raw_correlations']``

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object having a valid ``.uns['scantropy']['raw_correlations']`` entry, which is created by ``run_scantropy`` with ``feat_associations=True``.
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


    if 'scantropy' not in adata.uns or 'raw_correlations' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['raw_correlations'] not found. Run `run_scantropy` with `feat_associations=True` first.")

    res = plot_gene_by_dim(corr_result=adata.uns['scantropy']['raw_correlations'],
                     rejected_dict=adata.uns['scantropy']['group_anisotropy']['rejected_results'],
                     n=n,
                     group=group,
                     prefix=prefix,
                     ncols=ncols,
                     figsize=figsize,
                     show=show)
    return res
####################################################################

def compute_modules(adata: anndata.AnnData,
               n: int = 30,
               threshold: float = 0.3,
               max_dist: float = 0.5,
               custom_dist: dict[str, float] | None = None,
               min_size: int = 5,
               plot: bool | str | list[str] = False,
               figsize: tuple[float, float] | None = None) -> None:
    """Compute scantropy modules from the correlations stored in ``adata.uns['scantropy']['raw_correlations']``. Requires that ``run_scantropy`` has been run with ``feat_associations=True``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object processed by scantropy via `run_scantropy` with `feat_associations=True`. See `run_scantropy` for details.
    n : int, default 30
        Number of most strongly correlated features (by absolute correlation) to keep
        per anisotropic dimension, before the threshold is applied.
    threshold : float, default 0.3
        Minimum absolute correlation a feature has to reach in a dimension to be kept for
        that anisotropic dimension. Fewer than `n` features are kept from a dimension when not that many
        clear the threshold, and a group whose dimensions hold nothing above it maps to an
        empty list. Set to 0 to keep the top `n` features of every dimension.
    max_dist : float, default 0.5
            When creating modules, the height at which the tree is cut, in units of 1 - the correlation between profiles: the
            profiles of a module's features correlate above 1 - max_dist on average. Lower it for
            more, tighter modules. Ranges from 0, where only features with identical profiles
            merge, to 2, from which all of a group's features fall in a single cluster.
    custom_dist : dict[str, float], optional
        {'group': height} at which that group's tree is cut, in place of `max_dist`. Sometimes
        different groups have different expected structures, so this allows for more fine-grained
        control. Groups not listed are cut at `max_dist`.
    min_size : int, default 5
        When creating modules, the minimum number of features for a cluster to be kept as a module.
    plot : bool, str or list[str], default False
        Groups whose clustered heatmap to draw, see `plot_modules`: 'all' for every group, a list
        of group names for those only, False for none. True is the same as 'all'.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap of each group, not of the whole figure: the dendrogram, the
        legend and the gene names are added around it, see `plot_modules`. Defaults to 0.1 in per
        gene, between 4 and 25 in a side. Only used when `plot` is set.

    Returns
    -------
    None
        Modules are stored in ``adata.uns['scantropy']['modules']``"""

    if 'scantropy' not in adata.uns or 'raw_correlations' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['raw_correlations'] not found. Run `run_scantropy` with `feat_associations=True` first.")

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
                        min_size: int = 3,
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
        Height at which the tree of modules is cut, in units of 1 - Jaccard: the modules of a
        metamodule have a Jaccard index above 1 - max_dist on average. Ranges from 0, where only
        modules with identical genes merge, to 1, from which all modules fall in a single cluster.
        Raise it to merge more modules, lower it to split them.
        As the default parameter might not
        always be optimal, we recommend to check and eventually fine-tune it by setting ``plot=True``.
    min_frac : float, default 0.5
        Minimum fraction of a metamodule's modules a gene has to be in to be kept, and at least two
        of them.
    min_size : int, default 3
        Minimum number of genes for a metamodule to be kept.
    plot : bool, default False
        Whether to draw the clustered heatmap of the modules, see `plot_metamodules`.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap, not of the whole figure: the dendrogram, the legend and the
        module names are added around it, see `plot_metamodules`. Defaults to 0.1 in per module,
        between 4 and 25 in a side. Only used when `plot` is True.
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
    """Score every cell on the modules of the given groups with `sc.tl.score_genes`.

    Requires `compute_modules`. Scores are computed on the matrix the modules were built from,
    the ``data_full`` layer passed to `run_scantropy` (``.X`` if none), and stored in ``.obs``
    as 'group module_k', e.g. 'Monocytes module_2'.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with modules in ``.uns['scantropy']['modules']``.
    groups : str or list[str], default 'all'
        Groups whose modules to score: 'all' for every group, a group name, or a list of them.
    basis : str, optional
        Name of the ``.obsm`` basis to plot the scores on, e.g. 'umap', 'tsne' or 'pca'; the
        'X_' prefix is optional, as in `sc.pl.embedding`. Required when `plot` is True, ignored
        otherwise.
    mask_others : bool, default True
        Whether to set the score of cells outside the module's group to NaN, or keep the score
        `sc.tl.score_genes` gave them.
    plot : bool, default True
        Whether to draw the scores on the embedding, see `plot_scored_modules`.
    ncols : int, default 3
        Number of panels per row. Only used when `plot` is True.
    cmap : str, default 'Blues'
        Colormap to use for the plots. Only used when `plot` is True.
    vmax : str, default 'p99'
        Maximum value for the color scale. Only used when `plot` is True.
    keep : bool, default False
        Whether to leave the scores in ``.obs``. If False they are dropped once plotted. Default False.
    **kwargs
        Passed to `sc.pl.embedding`, e.g. `cmap`, `vmin`, `size`. Only used when `plot` is True.

    Returns
    -------
    None
        Scores are stored in ``.obs['group module_k']`` when `keep` is True.
    """
    if 'scantropy' not in adata.uns or 'modules' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['modules'] not found. Run `compute_modules` first.")
    if plot and basis is None:
        raise ValueError(f"`basis` is required when `plot` is True. Available bases: {list(adata.obsm)}")
    if plot and basis not in adata.obsm and f'X_{basis}' not in adata.obsm:  # fail before .obs is touched
        raise ValueError(f"Basis {basis!r} not found in adata.obsm. Available bases: {list(adata.obsm)}")

    raw = adata.uns['scantropy']['raw_correlations']  # the groupby and data_full the modules were built from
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
                              score_name=key, layer=raw.get('data_full'), use_raw=False)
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
    """Score every cell on the given metamodules with `sc.tl.score_genes`.

    Requires `compute_metamodules`. As in `score_modules`, scores are computed on the ``data_full``
    layer passed to `run_scantropy` (``.X`` if none), and stored in ``.obs`` under the metamodule's
    name, e.g. 'meta_1'.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with metamodules in ``.uns['scantropy']['metamodules']``.
    metamodules : str or list[str], default 'all'
        Metamodules to score: 'all' for every metamodule, a name such as 'meta_1', or a list of them.
    basis : str, optional
        Name of the ``.obsm`` basis to plot the scores on, e.g. 'umap', 'tsne' or 'pca'; the
        'X_' prefix is optional, as in `sc.pl.embedding`. Required when `plot` is True, ignored
        otherwise.
    mask_others : bool, default True
        Whether to set the score of cells outside the groups whose modules built the metamodule to
        NaN, or keep the score `sc.tl.score_genes` gave them.
    plot : bool, default True
        Whether to draw the scores on the embedding, see `plot_scored_modules`.
    ncols : int, default 3
        Number of panels per row. Only used when `plot` is True.
    cmap : str, default 'Reds'
        Colormap to use for the plots. Only used when `plot` is True.
    vmax : str, default 'p99'
        Maximum value for the color scale. Only used when `plot` is True.
    keep : bool, default False
        Whether to leave the scores in ``.obs``. If False they are dropped once plotted.
    **kwargs
        Passed to `sc.pl.embedding`, e.g. `vmin`, `size`. Only used when `plot` is True.

    Returns
    -------
    None
        Scores are stored in ``.obs['meta_k']`` when `keep` is True.
    """
    if 'scantropy' not in adata.uns or 'metamodules' not in adata.uns['scantropy']:
        raise ValueError("adata.uns['scantropy']['metamodules'] not found. Run `compute_metamodules` first.")
    if plot and basis is None:
        raise ValueError(f"`basis` is required when `plot` is True. Available bases: {list(adata.obsm)}")
    if plot and basis not in adata.obsm and f'X_{basis}' not in adata.obsm:  # fail before .obs is touched
        raise ValueError(f"Basis {basis!r} not found in adata.obsm. Available bases: {list(adata.obsm)}")

    raw = adata.uns['scantropy']['raw_correlations']  # the groupby and data_full the modules were built from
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
                          score_name=name, layer=raw.get('data_full'), use_raw=False)
        if mask_others:
            groups = [str(group) for group in stored[name]['groups']]
            adata.obs.loc[~np.isin(labels, groups), name] = np.nan

    if plot:
        plot_scored_modules(adata, metamodules, basis=basis, ncols=ncols, cmap=cmap, vmax=vmax, **kwargs)

    if not keep:
        adata.obs.drop(columns=metamodules, inplace=True)

    return None
