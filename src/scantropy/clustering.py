"""
Perform clustering on the data and return cluster labels for different resolutions.

Used for multi-resolution analysis of anisotropy in the data.
"""

import numpy as np
import anndata as ad

def build_leiden_cluster_labels(data: np.ndarray,
                                 resolution_min: float = 1,
                                 resolution_max: float = 3,
                                 resolution_levels: int = 5,
                                 n_neighbors: int = 15,
                                 random_state: int = 0
                                 ) -> dict[str, np.ndarray]:
    """Build multi-resolution cluster labels using Leiden community detection.

    Parameters
    ----------
    data : np.ndarray
        Input array of shape ``(n_obs, n_features)``.
    resolution_min : float, optional
        Minimum resolution parameter to consider (inclusive). Default is 1.0.
    resolution_max : float, optional
        Maximum resolution parameter to consider (inclusive). Default is 3.0.
    resolution_levels : int, optional
        Number of resolution levels to generate between ``resolution_min``
        and ``resolution_max`` using a geometric progression. Default is 5.
    n_neighbors : int, optional
        Number of neighbors used to build the KNN similarity graph that
        Leiden partitions. Default is 15.
    random_state : int, optional
        Seed passed to Leiden for reproducible partitions. Default is 0.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary mapping keys of the form ``'res{resolution}'`` to
        1-D integer label arrays of length ``n_obs``, containing hard
        community assignments produced by Leiden for each requested
        resolution.

    Notes
    -----
    Duplicate resolution values produced by the geometric spacing (after
    rounding) are removed before fitting. A single KNN graph is built from
    ``data`` and reused across all resolution levels; only the Leiden
    partitioning is repeated. The graph is unweighted-neighbor-derived but
    edge weights are set via an inverse-distance transform.
    """

    import igraph as ig
    import leidenalg
    from sklearn.neighbors import kneighbors_graph

    resolution_grid = np.geomspace(resolution_min, resolution_max, num=resolution_levels).astype(float).round(2)
    resolution_grid = np.unique(resolution_grid)

    # Build a symmetric KNN similarity graph once, reused across all resolutions
    knn = kneighbors_graph(data, n_neighbors=n_neighbors, mode="distance", include_self=False)
    knn = knn.maximum(knn.T).tocoo()  # symmetrize
    weights = 1.0 / (1.0 + knn.data)  # convert distance -> similarity weight

    edges = list(zip(knn.row.tolist(), knn.col.tolist()))
    graph = ig.Graph(n=data.shape[0], edges=edges, edge_attrs={"weight": weights.tolist()}, directed=False)
    graph.simplify(combine_edges="mean")

    cluster_labels = {}
    for resolution in resolution_grid:
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=graph.es["weight"],
            resolution_parameter=float(resolution),
            n_iterations=-1,
            seed=random_state,
        )
        labels = np.array(partition.membership)
        key = f"res{resolution:.4g}".replace(".", "p")
        cluster_labels[key] = labels

    return cluster_labels

def build_leiden_cluster_labels_ad(adata: ad.AnnData,
                                   resolution_min: float = 1,
                                   resolution_max: float = 3,
                                   resolution_levels: int = 5,
                                   neighbors_key: str | None = None,
                                   key_added: str = "scantropy_leiden_res",
                                   ) -> dict[str, np.ndarray]:
    """Build multi-resolution cluster labels using Leiden community detection on an AnnData object.
    Uses precomputed neighbors graph from an AnnData object and runs Leiden clustering for multiple resolutions using
    scanpy via `sc.tl.leiden`.

    Parameters
    ----------
    adata : ad.AnnData
        Input AnnData object.
    resolution_min : float, optional
        Minimum resolution parameter to consider for leiden clustering. Default is 1.
    resolution_max : float, optional
        Maximum resolution parameter to consider for leiden clustering. Default is 3.
    resolution_levels : int, optional
        Number of resolution levels to generate between ``resolution_min`` and ``resolution_max`` using a geometric progression. Default is 5.
    neighbors_key : str, optional
        Use neighbors connectivities as adjacency. If not specified, leiden looks at .obsp['connectivities'] for connectivities (default storage place for pp.neighbors). 
        If specified, leiden looks at .obsp[.uns[neighbors_key]['connectivities_key']] for connectivities.
    key_added : str, optional
        Key in .obs where the leiden cluster labels will be stored. Default is 'scantropy_leiden_res'.
    """

    import scanpy as sc

    resolution_grid = np.geomspace(resolution_min, resolution_max, num=resolution_levels).astype(float).round(2)
    resolution_grid = np.unique(resolution_grid)  # remove duplicates, if any, after rounding

    cluster_labels = {}
    for resolution in resolution_grid:

        sc.tl.leiden(adata,
                     resolution=resolution,
                     key_added=f"{key_added}_{resolution}".replace(".", "p"),
                     neighbors_key=neighbors_key,
                     flavor = 'igraph',
                     directed = False,
                     n_iterations = -1,
                     random_state=0
                     )
        
        cluster_labels[f"res{resolution}".replace(".", "p")] = adata.obs[f"{key_added}_{resolution}".replace(".", "p")].values.astype(int)

    return cluster_labels
