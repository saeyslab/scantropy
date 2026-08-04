"""
Perform clustering on the data and return cluster labels for different granularities.

Used for multi-scale analysis of anisotropy in the data.
"""

import numpy as np

def build_birch_cluster_labels(data: np.ndarray,
                                      dims: int | None = None,
                                      granularity_min: int = 4,
                                      granularity_max: int = 30,
                                      granularity_levels: int = 5,
                                      threshold: float = 0.5,
                                      branching_factor: int = 50
                                      ) -> dict[str, np.ndarray]:
    """Build multi-scale cluster labels using sklearn.cluster.Birch.

    Parameters
    ----------
    data : np.ndarray
        Input array of shape ``(n_obs, n_features)``.
    dims : int or None, optional
        If provided, only the first ``dims`` columns of ``data`` are used.
    granularity_min : int, optional
        Minimum number of clusters to consider (inclusive). Default is 4.
    granularity_max : int, optional
        Maximum number of clusters to consider (inclusive). Default is 30.
    granularity_levels : int, optional
        Number of granularity levels to generate between ``granularity_min``
        and ``granularity_max`` using a geometric progression. Default is 5.
    threshold : float, optional
        Birch threshold used when fitting each hierarchy. Default is 0.5.
    branching_factor : int, optional
        Birch branching factor used when fitting each hierarchy. Default is 50.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary mapping keys of the form ``'hier_{n_clusters}'`` to 1-D
        integer label arrays of length ``n_obs``, containing hard cluster
        assignments produced by :class:`sklearn.cluster.Birch` for each
        requested number of clusters.

    Notes
    -----
    Duplicate cluster sizes produced by the geometric spacing are removed
    before fitting. The Birch estimator is instantiated with
    ``threshold=0.5`` and ``branching_factor=50``.
    """

    from sklearn.cluster import Birch

    if dims is not None:
        data = data[:, :dims]

    cluster_levels = np.geomspace(granularity_min, granularity_max, num=granularity_levels).astype(int)
    cluster_levels = np.array(sorted(set(cluster_levels.tolist()))) #Avoid duplicates (deletes them)

    cluster_labels = {}
    for n_clusters in cluster_levels:
        model = Birch(
            threshold=threshold,
            branching_factor=branching_factor,
            n_clusters=int(n_clusters)
        )
        labels = model.fit_predict(data)
        cluster_labels[f"hier_{n_clusters}"] = labels

    return cluster_labels

# def build_bkm_cluster_labels(data: np.ndarray,
#                                       dims: int | None = None,
#                                       granularity_min: int = 4,
#                                       granularity_max: int = 30,
#                                       granularity_levels: int = 5
#                                       ) -> dict[str, np.ndarray]:
#     """
#     Perform multi-scale clustering on the data and return cluster labels for different granularities.
#     Uses Bisecting K-Means for high computational efficiency while keeping hard labels for every point.
#     """

#     from sklearn.cluster import BisectingKMeans

#     if dims is not None:
#         data = data[:, :dims]

#     cluster_levels = np.geomspace(
#         granularity_min,
#         granularity_max,
#         num=granularity_levels
#     ).astype(int)

#     cluster_levels = np.unique(cluster_levels)

#     cluster_labels = {}
#     for n_clusters in cluster_levels:
#         model = BisectingKMeans(
#             n_clusters=int(n_clusters),
#             random_state=0
#         )
#         labels = model.fit_predict(data)
#         cluster_labels[f"hier_{n_clusters}"] = labels

#     return cluster_labels

# def build_hierarchical_cluster_labels(data: np.ndarray,
#                                       method: str ='ward',
#                                       metric: str ='euclidean',
#                                       dims: int | None = None,
#                                       granularity_min : int = 4,
#                                       granularity_max : int = 30,
#                                       granularity_levels : int = 5
#                                       ) -> dict[str, np.ndarray]:
#     """
#     Perform hierarchical clustering on the data and return cluster labels for different granularities.

#     Parameters
#     ----------
#     data : numpy.ndarray
#         The input data to cluster.
#     method : str, optional
#         The linkage method to use for hierarchical clustering (default is 'ward').
#     metric : str, optional
#         The distance metric to use for clustering (default is 'euclidean').
#     dims : int or None, optional
#         The number of dimensions to consider for clustering (default is None, which uses all dimensions).
#     granularity_min : int, optional
#         The minimum number of clusters to consider (default is 4).
#     granularity_max : int, optional
#         The maximum number of clusters to consider (default is 30).
#     granularity_levels : list of int, optional
#         Number of granularity levels to consider (default is 5). The multi-scale clustering will be performed using a geometric progression between granularity_min and granularity_max with granularity_levels steps.

#     Returns
#     -------
#     dict
#         A dictionary where keys are cluster granularity levels and values are the corresponding cluster labels.
#     """

#     if dims is not None:
#         data = data[:, :dims]

#     #Define different cluster granularities based on the n. of cells in each cluster
#     cluster_levels = np.geomspace(granularity_min, granularity_max, num=granularity_levels).astype(int)

#     Z = linkage(data, method=method, metric=metric)

#     # Cut the dendrogram at each requested number of clusters
#     cuts = cut_tree(Z, n_clusters=cluster_levels)
#     #print(f"cluster_levels: {cluster_levels}")
#     cluster_labels = {}
#     for i, n_clusters in enumerate(cluster_levels):
#         cluster_labels[f"hier_{n_clusters}"] = cuts[:, i]

#     return cluster_labels