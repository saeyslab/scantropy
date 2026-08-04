"""
"""

from .core import test_anisotropy
from .clustering import build_birch_cluster_labels#, build_bkm_cluster_labels, build_hierarchical_cluster_labels
import numpy as np
import pandas as pd

def compute_anisotropy_score(variance_exp: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    
    return float(np.sum(variance_exp[rejected] * np.maximum(1 - Es[rejected], 0)))


def multiscale_anisotropy(data: np.ndarray,
                          variance_exp: np.ndarray,
                          dims: int | None = None,
                          granularity_min: int = 4,
                          granularity_max: int = 30,
                          granularity_levels: int = 5,
                          threshold: float = 0.5,
                          branching_factor: int = 50,
                          return_results: bool = False) -> np.ndarray | tuple[pd.DataFrame, pd.DataFrame]:
    """Compute anisotropy scores for each observation across multiple cluster granularities.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_obs, n_features).
    variance_exp : np.ndarray
        1-D array of per-feature variance explained (length n_features).
    dims : int or None, optional
        Use first ``dims`` features for clustering. Default is ``None``.
    granularity_min : int, optional
        Minimum number of clusters to consider (inclusive). Default is 4.
    granularity_max : int, optional
        Maximum number of clusters to consider (inclusive). Default is 30.
    granularity_levels : int, optional
        Number of granularity levels to generate between ``granularity_min``
        and ``granularity_max`` using a geometric progression. Default is 5.
    threshold : float, optional
        Birch threshold used for clustering. Default is 0.5.
    branching_factor : int, optional
        Birch branching factor used for clustering. Default is 50.
    return_results : bool, optional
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

    cluster_labels = build_birch_cluster_labels(
        data,
        dims=dims,
        granularity_min=granularity_min,
        granularity_max=granularity_max,
        granularity_levels=granularity_levels,
        threshold=threshold,
        branching_factor=branching_factor,
    )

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

    if return_results:
        df_clusters = pd.DataFrame(cluster_labels)
        return df_hier_scores, df_clusters
    else:
        return df_hier_scores['anisotropy_score_tot'].to_numpy()
