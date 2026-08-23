"""
"""

from .core import test_anisotropy
from .clustering import build_birch_cluster_labels, build_metis_cluster_labels, build_bkm_cluster_labels, build_leiden_cluster_labels
import numpy as np
import pandas as pd

def compute_anisotropy_score(variance_exp: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    
    return float(np.sum(variance_exp[rejected] * np.maximum(1 - Es[rejected], 0)))


def multiscale_anisotropy(data: np.ndarray,
                          variance_exp: np.ndarray,
                          dims: int | None = None,
                          granularity_min: int = 5,
                          granularity_max: int = 20,
                          granularity_levels: int = 5,
                          threshold: float = 0.5,
                          branching_factor: int = 50,
                          return_clustering_results: bool = False) -> np.ndarray | tuple[pd.DataFrame, pd.DataFrame]:
    """Compute anisotropy scores for each observation across multiple cluster granularities.
    Uses birch clustering for small datasets (less than 20,000 observations) and metis clustering for larger datasets.
    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_obs, n_features).
    variance_exp : np.ndarray
        1-D array of per-feature variance explained (length n_features).
    dims : int or None, optional
        Use first ``dims`` features for clustering. Default is ``None``. When ``None``, all features are used.
    granularity_min : int, optional
        Minimum number of clusters to consider for the multiscale clustering (inclusive). Default is 6.
    granularity_max : int, optional
        Maximum number of clusters to consider for the multiscale clustering (inclusive). Default is 30.
    granularity_levels : int, optional
        Number of granularity levels to generate between ``granularity_min``
        and ``granularity_max`` using a geometric progression. Default is 5.
    threshold : float, optional
        Birch threshold used for clustering. Default is 0.5.
    branching_factor : int, optional
        Birch branching factor used for clustering. Default is 50.
    return_clustering_results : bool, optional
        If True, return ``(df_hier_scores, df_clusters)``. Otherwise return a
        1-D NumPy array of aggregated per-observation scores.

    Returns
    -------
    numpy.ndarray or (pandas.DataFrame, pandas.DataFrame)
        Aggregated per-observation anisotropy scores or, ,when ``return_results`` is True, the detailed DataFrames 
        with anistropy scores for each granularity level and cluster labels, respectively.

    Notes
    -----
    Per-hierarchy scores are min-max scaled independently before averaging.
    """

    if data.shape[0] < 0:
        cluster_labels = build_birch_cluster_labels(
            data,
            dims=dims,
            granularity_min=granularity_min,
            granularity_max=granularity_max,
            granularity_levels=granularity_levels,
            threshold=threshold,
            branching_factor=branching_factor
        )
    else:
        # cluster_labels = build_metis_cluster_labels(
        #     data,
        #     dims=dims,
        #     granularity_min=granularity_min,
        #     granularity_max=granularity_max,
        #     granularity_levels=granularity_levels,
        # )
        cluster_labels = build_leiden_cluster_labels(data)

    df_hier_scores = pd.DataFrame() #store the anisotropy scores for each granularity level

    for hier,labels in cluster_labels.items():

        cell_scores = np.zeros(data.shape[0])

        for group in np.unique(labels):
            mask = labels == group
            x = data[mask]
            Es, rejected, _ = test_anisotropy(x)
            cell_scores[mask] = compute_anisotropy_score(variance_exp, Es, rejected)

        #MinMax scale for cell scores for each hierarchy
        span = cell_scores.max() - cell_scores.min() #avoids division by zero in case all the scores are the same
        cell_scores = np.zeros_like(cell_scores) if span == 0 else (cell_scores - cell_scores.min()) / span
        df_hier_scores[hier] = cell_scores
    
    #add a columns to df which stores the average over alla the hierarchies
    df_hier_scores['anisotropy_score_tot'] = df_hier_scores.mean(axis=1)

    if return_clustering_results:
        df_clusters = pd.DataFrame(cluster_labels)
        return df_hier_scores, df_clusters
    else:
        return df_hier_scores['anisotropy_score_tot'].to_numpy()


def group_anisotropy(data: np.ndarray,
                     variance_exp: np.ndarray,
                     groupby: np.ndarray,
                     dims: int | None = None,
                     verbose: bool = False,
                     ) -> dict[str, float] | tuple[dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute anisotropy scores for groups of observations based on a categorical variable.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_obs, n_features).
    variance_exp : np.ndarray
        1-D array of per-feature variance explained (length n_features).
    groupby : np.ndarray
        1-D array of categorical group labels (length n_obs).
    dims : int or None, optional
        Use first ``dims`` features for clustering. Default is ``None``.
    verbose : bool, optional
        If True, return detailed results for each group. Default is False.
    Returns
    -------
    dict[str, float] or (dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray])
        Dictionary mapping group labels to anisotropy scores or, when ``verbose`` is True,
        a tuple containing dictionaries for anisotropy scores, rejected hypotheses, and corrected p-values for each group.
    """
    Es_results = {}
    rejected_results = {}
    pvals_corrected_results = {}

    group_scores = {}

    for group in np.unique(groupby):
        mask = groupby == group
        x = data[mask]
        Es, rejected, pvals_corrected = test_anisotropy(x, alpha=0.5)
        Es_results[group] = Es
        rejected_results[group] = rejected
        pvals_corrected_results[group] = pvals_corrected

        group_scores[group] = compute_anisotropy_score(variance_exp, Es, rejected)

    #minmax group score
    group_scores_array = np.array(list(group_scores.values()))
    group_scores_array = (group_scores_array - group_scores_array.min()) / (group_scores_array.max() - group_scores_array.min())
    group_scores = dict(zip(group_scores.keys(), group_scores_array))

    if verbose:
        return group_scores, Es_results, rejected_results, pvals_corrected_results
    else:
        return group_scores
    