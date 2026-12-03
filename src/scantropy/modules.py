"""Co-expression gene modules among the features `top_corr` selects for each group, and the
metamodules they form across groups."""

from collections import Counter

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from .plotting import plot_metamodules, plot_modules
from .typing import Matrix, _as_matrix


def spearman(X: Matrix) -> np.ndarray:
    """Spearman correlation between the columns (genes) of X, an (n_obs, n_genes) matrix.

    Returns the same (n_genes, n_genes) matrix as `np.corrcoef(X, rowvar=False)`, but computed
    on each gene's ranks across the cells, so it measures monotonic rather than linear
    association. Genes constant across the cells get 0 instead of NaN, and 1 on the diagonal.
    """
    X = np.asarray(X) if isinstance(X, np.ndarray) else X.toarray()
    with np.errstate(invalid='ignore', divide='ignore'):
        rho = np.corrcoef(rankdata(X, axis=0), rowvar=False)
    rho = np.nan_to_num(rho)  # a gene constant in the group has no correlation
    np.fill_diagonal(rho, 1)  # ...but still matches itself, so its profile is not all-zero
    return rho


def get_modules(adata: anndata.AnnData,
                max_dist: float = 0.5,
                custom_dist: dict[str, float] | None = None,
                min_size: int = 5,
                plot: bool | str | list[str] = False,
                figsize: tuple[float, float] | None = None,
                ) -> dict[str, dict[str, list[str]]]:
    """Cluster the features `top_corr` selects for each group into co-expression modules.

    Within each group, the selected features are correlated with each other (`spearman`) and
    clustered hierarchically, average linkage, on the distance between their correlation
    profiles: the rows of the feature x feature matrix. Cutting the tree at `max_dist` splits
    the features into modules that go up and down together within the group.

    Called by `compute_modules`, which stores the correlations and the features selected by
    `top_corr` in ``.uns['scantropy']['correlations']``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object processed by `compute_anisotropy`.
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
    plot : bool, str or list[str], default False
        Groups whose clustered heatmap to draw, see `plot_modules`: 'all' (or True) for every
        group, a list of group names for those only, False for none.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap of each group, not of the whole figure, see `plot_modules`.
        Only used when `plot` is set.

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
    raw = adata.uns['scantropy']['raw_correlations']  # the groupby and layer the correlations used
    labels = adata.obs[raw['groupby']].astype(str).to_numpy()
    layer = raw.get('layer')  # None means adata.X

    # The groups to plot, matched by name as in custom_dist.
    groups = [str(group) for group in adata.uns['scantropy']['correlations']]
    if isinstance(plot, str):
        plot = groups if plot == 'all' else [plot]  # a single group, not its characters
    elif isinstance(plot, bool):
        plot = groups if plot else []
    to_plot = {str(group) for group in plot}
    unknown = to_plot.difference(groups)
    if unknown:
        raise ValueError(f"Unknown group(s) {sorted(unknown)} in `plot`. Available groups: {sorted(groups)}")

    modules: dict[str, dict[str, list[str]]] = {}
    for group, genes in adata.uns['scantropy']['correlations'].items():
        genes = np.asarray(genes)
        modules[group] = {}
        if len(genes) < max(min_size, 2):  # too few genes for a single module
            if str(group) in to_plot:
                print(f"{group}: fewer than {max(min_size, 2)} features, nothing to plot")
            continue

        sub = adata[labels == str(group), genes]
        sim = spearman(_as_matrix(sub.X if layer is None else sub.layers[layer],
                                  "adata.X" if layer is None else f"adata.layers[{layer!r}]"))  # similarity matrix

        # sim holds the raw correlations: the feature × feature Spearman ρ matrix. The profiles are its rows.
        # sim[i, j] = Spearman ρ of features i, j; sim[i, :] = i's profile.
        # Profile distance d(i, j) = 1 - Pearson(sim[i], sim[j]): 0 alike, 2 opposite.
        profile_dist = pdist(sim, metric='correlation')
        profile_dist = np.nan_to_num(profile_dist, nan=0.0) # edge case: NaN only for an all-1s profile (correlates perfectly with all): set d = 0.
        Z = linkage(profile_dist, method='average')
        cut = (custom_dist or {}).get(str(group), max_dist)
        clusters = fcluster(Z, cut, criterion='distance')
        ids, sizes = np.unique(clusters, return_counts=True)
        keep = sizes >= min_size
        for k, cid in enumerate(ids[keep][np.argsort(-sizes[keep], kind='stable')], start=1):
            idx = np.flatnonzero(clusters == cid)
            hub = sim[np.ix_(idx, idx)].mean(axis=1)  # hub genes first
            modules[group][f'module_{k}'] = genes[idx[np.argsort(-hub, kind='stable')]].tolist()

        if str(group) in to_plot:
            plot_modules(pd.DataFrame(sim, index=genes, columns=genes), Z, modules[group],
                         max_dist=cut, title=str(group), figsize=figsize)
            plt.show()

    return modules


def get_metamodules(modules: dict[str, dict[str, list[str]]],
                    max_dist: float = 0.9,
                    min_frac: float = 0.5,
                    min_size: int = 3,
                    plot: bool = False,
                    figsize: tuple[float, float] | None = None,
                    verbose: bool = False,
                    ) -> tuple[dict[str, dict[str, list[str]]], pd.DataFrame]:
    """Cluster the modules of all groups into metamodules: gene programs that recur across groups.

    Two modules are similar when they share genes: their Jaccard index, the number of genes they
    share over the number of genes in either, gives a module x module similarity. The modules are
    clustered hierarchically, average linkage, on 1 - Jaccard, and the tree is cut at `max_dist`.
    Each cluster of at least two modules is a metamodule, made of the genes its modules share. A
    gene can belong to several metamodules.

    Parameters
    ----------
    modules : dict[str, dict[str, list[str]]]
        Output of `get_modules`, as stored in ``.uns['scantropy']['modules']``:
        group -> {'module_1': [genes], 'module_2': [genes], ...}.
    max_dist : float, default 0.9
        Height at which the tree is cut, in units of 1 - Jaccard: the modules of a metamodule have
        a Jaccard index above 1 - max_dist on average. The default is loose because modules differ
        a lot in size, and a small module nested in a large one has a small Jaccard index. Raise it
        to merge more modules, lower it to split them; `plot` draws the cut on the tree.
    min_frac : float, default 0.5
        Minimum fraction of a metamodule's modules a gene has to be in to be kept, and at least two
        of them. Without it, a metamodule of many modules would keep genes that only two of them
        share.
    min_size : int, default 3
        Minimum number of genes for a metamodule to be kept.
    plot : bool, default False
        Whether to draw the clustered heatmap of the modules, see `plot_metamodules`.
    figsize : tuple[float, float], optional
        Size in inches of the heatmap, not of the whole figure, see `plot_metamodules`. Only used
        when `plot` is True.
    verbose : bool, default False
        Whether the table holds all its columns, or only 'name', 'genes' and 'group'.

    Returns
    -------
    dict[str, dict[str, list[str]]]
        'meta_1', 'meta_2', ... -> {'genes': genes, 'groups': groups}. Metamodules are numbered by
        the number of groups they span, then by their number of genes, so the programs shared by
        most groups come first. Genes are ordered by the number of modules they are in, most shared
        first.
    pd.DataFrame
        One row per metamodule: 'name', its key in the dict; 'n_genes'; 'n_groups'; 'genes';
        'group', the groups whose modules built it; and 'group_info', those modules as
        'group (module_k)'. Only 'name', 'genes' and 'group' unless `verbose`.

    Notes
    -----
    Unlike the genes in `get_modules`, the modules are clustered on their similarity itself, not
    on their profiles.

    Examples
    --------
    Three modules A, B and C, with Jaccard(A, B) = 0.6, Jaccard(A, C) = 0.4 and
    Jaccard(B, C) = 0, are at distances 0.4, 0.6 and 1.0. A and B are closest, so they merge
    first, at 0.4. The distance from {A, B} to C is then the mean of 0.6 and 1.0, so C joins at
    0.8. With max_dist=0.7 the tree is cut between the two merges: {A, B} is a metamodule and C,
    alone, is dropped. With max_dist=0.9 all three form one. Set plot=True to check the tree and the cut
    to fine-tune max_dist. 

    >>> meta, table = get_metamodules(adata.uns['scantropy']['modules'], plot=True)
    """
    labels, groups, gene_lists = [], [], []
    for group, group_modules in modules.items():
        for name, genes in group_modules.items():
            labels.append(f'{group} ({name})')
            groups.append(str(group))
            gene_lists.append([str(gene) for gene in genes])  # read back from .h5ad as np.str_

    columns = ['name', 'n_genes', 'n_groups', 'genes', 'group', 'group_info']
    if len(gene_lists) < 2:  # nothing to compare
        return {}, pd.DataFrame(columns=columns if verbose else ['name', 'genes', 'group'])

    # Jaccard index of every pair of modules: genes in both over genes in either.
    sets = [set(genes) for genes in gene_lists]
    sizes = np.array([len(genes) for genes in sets])
    shared = np.array([[len(a & b) for b in sets] for a in sets])
    sim = shared / (sizes[:, None] + sizes[None, :] - shared)

    # squareform hands linkage the distances as a flat list of pairs, which it uses as they are.
    # Given the square matrix instead, linkage would read each row as a profile, as in get_modules.
    dist = squareform(1 - sim, checks=False)                # module distances, each pair listed once
    Z = linkage(dist, method='average')                     # tree: closest modules merged first
    clusters = fcluster(Z, max_dist, criterion='distance')  # cut the tree at max_dist, one label per module

    found = []
    for cid in np.unique(clusters):
        idx = np.flatnonzero(clusters == cid)
        if len(idx) < 2:  # a lone module shares no gene
            continue
        # Most shared genes first; ties keep the hub order of the first module they are in.
        counts = Counter(gene for i in idx for gene in gene_lists[i])
        genes = [gene for gene, n in counts.most_common() if n >= 2 and n / len(idx) >= min_frac]
        if len(genes) >= min_size:
            found.append((genes, sorted({groups[i] for i in idx}), [labels[i] for i in idx]))

    found.sort(key=lambda meta: (-len(meta[1]), -len(meta[0])))  # shared by most groups first
    table = pd.DataFrame([{'name': f'meta_{k}', 'n_genes': len(genes), 'n_groups': len(group),
                           'genes': genes, 'group': group, 'group_info': group_info}
                          for k, (genes, group, group_info) in enumerate(found, start=1)],
                         columns=columns)

    if plot:
        plot_metamodules(pd.DataFrame(sim, index=labels, columns=labels), Z, table, max_dist=max_dist,
                         figsize=figsize)
        plt.show()

    metamodules = {name: {'genes': genes, 'groups': group}
                   for name, genes, group in zip(table['name'], table['genes'], table['group'], strict=True)}
    return metamodules, table if verbose else table[['name', 'genes', 'group']]
