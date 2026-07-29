"""
Perform hierarchical clustering on the data and return cluster labels for different granularities.

Used for multi-scale analysis of anisotropy in the data.
"""

from scipy.cluster.hierarchy import linkage, cut_tree
import numpy as np

DEFAULT_TARGET_CLUSTER_SIZES = [500, 450, 400, 350, 300, 250, 200, 150, 100, 50]


def build_hierarchical_cluster_labels(data: np.ndarray,
                                      method: str ='ward',
                                      metric: str ='euclidean',
                                      dims: int | None = None,
                                      target_cluster_sizes: list[int] | None = None,
                                      min_cluster_size: int = 50,
                                      ) -> dict[str, np.ndarray]:
    """
    Perform hierarchical clustering on the data and return cluster labels for different granularities.

    Parameters
    ----------
    data : numpy.ndarray
        The input data to cluster.
    method : str, optional
        The linkage method to use for hierarchical clustering (default is 'ward').
    metric : str, optional
        The distance metric to use for clustering (default is 'euclidean').
    dims : int or None, optional
        The number of dimensions to consider for clustering (default is None, which uses all dimensions).
    target_cluster_sizes : list of int or None, optional
        A list of target cluster sizes for multi-scale analysis (default is None, which uses predefined sizes).
    
    Returns
    -------
    dict
        A dictionary where keys are cluster granularity levels and values are the corresponding cluster labels.
    """

    if dims is not None:
        data = data[:, :dims]

    if target_cluster_sizes is None:
        target_cluster_sizes = DEFAULT_TARGET_CLUSTER_SIZES

    n_obs = data.shape[0]

    Z = linkage(data, method=method, metric=metric)

    #Define different cluster granularities based on the n. of cells in each cluster
    cluster_levels = sorted({max(2,round(n_obs/size)) for size in target_cluster_sizes})

    # Cut the dendrogram at each requested number of clusters
    cuts = cut_tree(Z, n_clusters=cluster_levels)
    #print(f"cluster_levels: {cluster_levels}")
    cluster_labels = {}
    for i, n_clusters in enumerate(cluster_levels):
        cluster_labels[f"hier_{n_clusters}"] = enforce_min_cluster_size(data, cuts[:, i], min_cluster_size)

    return cluster_labels


def enforce_min_cluster_size(data: np.ndarray,
                             labels: np.ndarray,
                             min_cluster_size: int) -> np.ndarray:
    """"
    Enforce a minimum cluster size by merging smaller clusters into the nearest larger cluster.
    
    Parameters
    ----------
    data : numpy.ndarray
        The input data corresponding to the cluster labels.
    labels : numpy.ndarray
        The initial cluster labels. In `scantropy.build_hierarchical_cluster_labels` this is the output of `scipy.cluster.hierarchy.cut_tree`.
    min_cluster_size : int
        The minimum size of each cluster.
    Returns
    -------
    numpy.ndarray
        The updated cluster labels with minimum cluster size enforced.
    """
    labels = labels.copy()  # don't mutate caller's array

    while True:
        unique_labels, counts = np.unique(labels, return_counts=True)
        small_labels = unique_labels[counts < min_cluster_size]  # clusters below threshold

        if len(small_labels) == 0 or len(unique_labels) == 1:
            return labels  # done: nothing small left, or only one cluster remains

        centroids = {label: data[labels == label].mean(axis=0) for label in unique_labels}
        large_labels = unique_labels[counts >= min_cluster_size]  # valid merge targets
        if len(large_labels) == 0:
            large_labels = unique_labels  # fallback: no cluster is big enough yet, allow any

        for label in small_labels:
            centroid = centroids[label]
            target_label = min(
                (candidate for candidate in large_labels if candidate != label),
                key=lambda candidate: np.linalg.norm(centroid - centroids[candidate]),  # nearest centroid
                default=None,
            )

            if target_label is None:
                continue  # no valid target found, skip this cluster for now

            labels[labels == label] = target_label  # merge small cluster into nearest large one
        # loop again: sizes/centroids may have changed, re-evaluate from scratch