"""Co-expression gene modules among the features `top_corr` selects for each group."""

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import rankdata

from .plotting import plot_modules


def spearman(X: np.ndarray | sp.sparse.spmatrix) -> np.ndarray:
    """Spearman correlation between the columns (genes) of X, an (n_obs, n_genes) matrix.

    Returns the same (n_genes, n_genes) matrix as `np.corrcoef(X, rowvar=False)`, but computed
    on each gene's ranks across the cells, so it measures monotonic rather than linear
    association. Genes constant across the cells get 0 instead of NaN, and 1 on the diagonal.
    """
    X = X.toarray() if sp.sparse.issparse(X) else np.asarray(X)
    with np.errstate(invalid='ignore', divide='ignore'):
        rho = np.corrcoef(rankdata(X, axis=0), rowvar=False)
    rho = np.nan_to_num(rho)  # a gene constant in the group has no correlation
    np.fill_diagonal(rho, 1)  # ...but still matches itself, so its profile is not all-zero
    return rho


def get_modules(adata: anndata.AnnData,
                max_dist: float = 0.5,
                custom_dist: dict[str, float] | None = None,
                min_size: int = 5,
                plot: bool = False,
                ) -> dict[str, dict[str, list[str]]]:
    """Cluster the features `top_corr` selects for each group into co-expression modules.

    Within each group, the selected features are correlated with each other (`spearman`) and
    clustered hierarchically, average linkage, on the distance between their correlation
    profiles: the rows of the feature x feature matrix. Cutting the tree at `max_dist` splits
    the features into modules that go up and down together within the group.

    Requires `run_scantropy` with `feat_associations=True` and the features selected by
    `top_corr` in ``.uns['scantropy']['correlations']``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object processed by `run_scantropy`.
    max_dist : float, default 0.5
        Height at which the tree is cut, in units of 1 - the correlation between profiles: the
        profiles of a module's features correlate above 1 - max_dist on average. Lower it for
        more, tighter modules. Ranges from 0, where only features with identical profiles
        merge, to 2, from which all of a group's features fall in a single cluster.
    custom_dist : dict[str, float], optional
        {'group': height} at which that group's tree is cut, in place of `max_dist`. Sometimes
        different groups have different expected structures, so this allows for more fine-grained
        control. Groups not listed are cut at `max_dist`.
    min_size : int, default 5
        Minimum number of features for a cluster to be kept as a module.
    plot : bool, default False
        Whether to draw the clustered heatmap of each group, see `plot_modules`.

    Returns
    -------
    dict[str, dict[str, list[str]]]
        group -> {'module_1': [features], 'module_2': [features], ...}. Modules are numbered by
        size, 'module_1' the largest. Each list starts with the module's hub features, the
        ones most correlated with the rest of the module. Features in no module are not
        listed; a group without any module maps to an empty dict.

    Notes
    -----
    Profiles rather than the correlations themselves are clustered because the correlations
    between features of single cells are mostly small and noisy: two features that correlate
    only weakly with each other, but alike with every other feature, still end up in the same
    module. Anticorrelated features have opposite profiles, so the two poles of an
    anisotropic dimension end up in separate modules.
    """
    info = adata.uns['scantropy']['info']
    labels = adata.obs[info['groupby']].astype(str).to_numpy()

    modules = {}
    for group, genes in adata.uns['scantropy']['correlations'].items():
        genes = np.asarray(genes)
        modules[group] = {}
        if len(genes) < max(min_size, 2):  # too few genes for a single module
            continue

        sub = adata[labels == str(group), genes]
        sim = spearman(sub.X if info['data_full'] is None else sub.layers[info['data_full']])

        # sim holds the raw correlations: the feature × feature Spearman ρ matrix. The profiles are its rows.
        # When linkage gets a 2-D array, it reads each row as one observation and runs pdist(sim, 'correlation') itself.
        # That gives the distance between two features as 1 − Pearson(row i, row j), which is the profile distance.
        Z = linkage(sim, method='average', metric='correlation')  # profile distance
        clusters = fcluster(Z, (custom_dist or {}).get(str(group), max_dist), criterion='distance')
        ids, sizes = np.unique(clusters, return_counts=True)
        keep = sizes >= min_size
        for k, cid in enumerate(ids[keep][np.argsort(-sizes[keep], kind='stable')], start=1):
            idx = np.flatnonzero(clusters == cid)
            hub = sim[np.ix_(idx, idx)].mean(axis=1)  # hub genes first
            modules[group][f'module_{k}'] = genes[idx[np.argsort(-hub, kind='stable')]].tolist()

        if plot:
            plot_modules(pd.DataFrame(sim, index=genes, columns=genes), Z, modules[group],
                         title=str(group))
            plt.show()

    return modules
