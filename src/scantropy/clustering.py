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
    print(f"cluster_levels: {cluster_levels}")
    cluster_labels = {}
    for i, n_clusters in enumerate(cluster_levels):
        cluster_labels[f"hier_{n_clusters}"] = cuts[:, i]

    return cluster_labels