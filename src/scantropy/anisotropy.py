"""
Functions for computing anisotropy scores for each observation in a dataset,
either across multiple cluster resolution levels or for pre-defined groups of
observations based on a categorical variable.
"""

from .core import test_anisotropy
from .clustering import build_leiden_cluster_labels, build_leiden_cluster_labels_ad
import numpy as np
import pandas as pd
import anndata as ad

def compute_anisotropy_score(var_weight: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    
    return float(np.sum(var_weight[rejected] * np.maximum(1 - Es[rejected], 0)))


def multiscale_anisotropy(data: np.ndarray| ad.AnnData,
                          alpha: float = 0.5,
                          resolution_min: int = 1,
                          resolution_max: int = 5,
                          resolution_levels: int = 5,
                          pca_key: str = "X_pca",
                          neighbors_key: str | None = None,
                          key_added: str = "scantropy_leiden_res",
                          return_clustering_results: bool = False
                          ) -> np.ndarray | tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    
    """Compute anisotropy scores for each observation across multiple cluster resolution levels using Leiden community detection.

    Parameters
    ----------
    data : np.ndarray or ad.AnnData
        Array of shape (n_obs, n_features) representing a PCA or an AnnData object. The AnnData object should contain a PCA representation of the data in .obsm[pca_key]
        and a precomputed neighbors graph in .obsp['connectivities'] or .obsp[.uns[neighbors_key]['connectivities_key']] if ``neighbors_key`` is specified.
    alpha : float, optional
        Significance level for the anisotropy test (default is 0.5).
    resolution_min : float, optional
        Minimum resolution parameter to consider for leiden clustering. Default is 1.
    resolution_max : float, optional
        Maximum resolution parameter to consider for leiden clustering. Default is 5.
    resolution_levels : int, optional
        Number of resolution levels to generate between ``resolution_min`` and ``resolution_max`` using a geometric progression. Default is 5.
    pca_key : str, optional
        Key in .obsm where the PCA representation of the data is stored. Default is 'X_pca'.  Used only when ``data`` is an AnnData object.
    neighbors_key : str, optional
        Use neighbors connectivities as adjacency. If not specified, leiden looks at .obsp['connectivities'] for connectivities (default storage place for pp.neighbors). 
        If specified, leiden looks at .obsp[.uns[neighbors_key]['connectivities_key']] for connectivities.
    key_added : str, optional
        Key in .obs where the leiden cluster labels will be stored. Default is 'scantropy_leiden_res'.
    return_clustering_results : bool, optional
        If True, return the detailed DataFrames with anistropy scores for each resolution level and cluster labels, respectively. Default is False.
        Only applicable when ``data`` is a numpy array. When ``data`` is an AnnData object, the cluster labels are stored in .obs[key_added].
    
    Returns
    -------
    numpy.ndarray or (pandas.DataFrame, pandas.DataFrame)
        Aggregated per-observation anisotropy scores or, ,when ``return_results`` is True, the detailed DataFrames 
        with anistropy scores for resolution level and cluster labels, respectively.

    Notes
    -----
    Per-hierarchy scores are min-max scaled independently before averaging.
    """

    if isinstance(data, ad.AnnData):
        cluster_labels = build_leiden_cluster_labels_ad(data,
                                                        resolution_min=resolution_min,
                                                        resolution_max=resolution_max,
                                                        resolution_levels=resolution_levels,
                                                        neighbors_key=neighbors_key,
                                                        key_added=key_added)
        data = data.obsm[pca_key]

    elif isinstance(data, np.ndarray):
        cluster_labels = build_leiden_cluster_labels(data,
                                                     resolution_min=resolution_min,
                                                     resolution_max=resolution_max,
                                                     resolution_levels=resolution_levels,
                                                     n_neighbors=15,
                                                     random_state=0)       
        
    else:
        raise ValueError("Input data must be either a numpy array or an AnnData object.")

    var_weight = np.var(data, axis=0)

    df_res_scores = pd.DataFrame() #store the anisotropy scores for each resolution level

    for resolution,labels in cluster_labels.items():

        cell_scores = np.zeros(data.shape[0])

        for group in np.unique(labels):
            mask = labels == group
            x = data[mask]
            Es, rejected, _ = test_anisotropy(x, alpha=alpha)
            cell_scores[mask] = compute_anisotropy_score(var_weight, Es, rejected)

        #MinMax scale for cell scores for each resolution
        span = cell_scores.max() - cell_scores.min() #avoids division by zero in case all the scores are the same
        cell_scores = np.zeros_like(cell_scores) if span == 0 else (cell_scores - cell_scores.min()) / span
        df_res_scores[resolution] = cell_scores
    
    df_res_scores['anisotropy_score_tot'] = df_res_scores.mean(axis=1)
    scores = df_res_scores['anisotropy_score_tot'].to_numpy()

    if return_clustering_results and isinstance(data, np.ndarray):
        df_clusters = pd.DataFrame(cluster_labels)
        return scores, df_res_scores, df_clusters
    else:
        return scores


def group_anisotropy(data: np.ndarray | ad.AnnData,
                     groupby: np.ndarray | str,
                     alpha: float = 0.5,
                     pca_key: str = "X_pca",
                     plot: bool = True,
                     return_results: bool = False,
                     figsize: tuple[int, int] = (10, 6),
                     ) -> np.ndarray | tuple[np.ndarray, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute anisotropy scores for pre-defined groups of observations based on a categorical variable.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_obs, n_features).
    groupby : np.ndarray or str
        1-D array of categorical group labels (length n_obs) if ``data`` is a numpy array. 
        If ``data`` is an AnnData object, this should be the key to the column in ``.obs`` containing the group labels.
    alpha : float, optional
        Significance level for the anisotropy test (default is 0.5).
    pca_key : str, optional
        Key in .obsm where the PCA representation of the data is stored. Default is 'X_pca'.  Used only when ``data`` is an AnnData object.
    plot : bool, optional
        If True, plot a group x dimension heatmap of the anisotropy test results. Default is True.
    return_results : bool, optional
        If True, return the detailed results for each group. Default is False.
    figsize : tuple[int, int], optional
        Size of the heatmap figure. Default is (10, 6). Only useful when ``plot`` is True.
    Returns
    -------
      np.ndarray or tuple[np.ndarray, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]
        Array of anisotropy scores for each observation or a tuple containing the scores and detailed results for each group.
    """

    if isinstance(data, np.ndarray):
        if not isinstance(groupby, np.ndarray):
            raise ValueError("If data is a numpy array, groupby must be a 1-D array of categorical group labels (length n_obs).")
        if data.shape[0] != groupby.shape[0]:
            raise ValueError("Length of groupby array must match the number of observations in data.")
        
    if isinstance(data, ad.AnnData):
        if not isinstance(groupby, str):
            raise ValueError("If data is an AnnData object, groupby must be a string representing the key to the column in .obs containing the group labels.")

        groupby = data.obs[groupby]
        data = data.obsm[pca_key]


    var_weight = np.var(data, axis=0)
    
    Es_results = {}
    rejected_results = {}
    pvals_corrected_results = {}

    group_scores = {}

    for group in np.unique(groupby):
        mask = groupby == group
        x = data[mask]
        Es, rejected, pvals_corrected = test_anisotropy(x, alpha=alpha)
        Es_results[group] = Es
        rejected_results[group] = rejected
        pvals_corrected_results[group] = pvals_corrected

        group_scores[group] = compute_anisotropy_score(var_weight, Es, rejected)

    # minmax group score
    group_scores_array = np.array(list(group_scores.values()))
    span = group_scores_array.max() - group_scores_array.min()
    group_scores_array = np.zeros_like(group_scores_array) if span == 0 else (group_scores_array - group_scores_array.min()) / span
    group_scores = dict(zip(group_scores.keys(), group_scores_array))
    if plot:
        from .plotting import anisotropy_heatmap
        anisotropy_heatmap(Es_results, rejected_results, prefix='dim', figsize=figsize)

# define a variable scores that hold the score for each observation by mapping group scores to the original group labels
    scores = np.array([group_scores[group] for group in groupby])

    if return_results:
        return scores, group_scores, Es_results, rejected_results, pvals_corrected_results
    else:
        return scores
    
