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

def build_bkm_cluster_labels(data: np.ndarray,
                                    dims: int | None = None,
                                    granularity_min: int = 4,
                                    granularity_max: int = 30,
                                    granularity_levels: int = 5
                                    ) -> dict[str, np.ndarray]:
    """
    Perform multi-scale clustering on the data and return cluster labels for different granularities.
    Uses Bisecting K-Means for high computational efficiency while keeping hard labels for every point.
    """
    from sklearn.cluster import BisectingKMeans

    if dims is not None:
        data = data[:, :dims]

    cluster_levels = np.geomspace(
        granularity_min,
        granularity_max,
        num=granularity_levels
    ).astype(int)

    cluster_levels = np.unique(cluster_levels)

    cluster_labels = {}
    for n_clusters in cluster_levels:
        model = BisectingKMeans(
            n_clusters=int(n_clusters),
            random_state=0
        )
        labels = model.fit_predict(data)
        cluster_labels[f"hier_{n_clusters}"] = labels

    return cluster_labels

def make_knn_adjacency(X_pca, n_neighbors=30):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        metric="euclidean",

    )
    nn.fit(X_pca)

    distances, indices = nn.kneighbors(X_pca)
    indices = indices[:, 1:]
    distances = distances[:, 1:]

    dist_threshold = np.percentile(distances, 95)  

    n = X_pca.shape[0]

    adjacency_sets = [set() for _ in range(n)]
    edge_weights = {}

    for i in range(n):
        for distance, j in zip(distances[i], indices[i]):
            if distance > dist_threshold:
                continue
            weight = max(1, int(np.rint(1 / max(distance, np.finfo(float).eps))))
            j = int(j)
            adjacency_sets[i].add(j)
            adjacency_sets[j].add(i)
            edge_weights[(min(i, j), max(i, j))] = weight

    adjacency = [list(neighbors) for neighbors in adjacency_sets]
    eweights = [
        [edge_weights[(min(i, j), max(i, j))] for j in neighbors]
        for i, neighbors in enumerate(adjacency)
    ]

    return adjacency, eweights


def metis_cluster(adj_matrix, n_clusters, eweights=None):
    import pymetis

    if eweights is None:
        _, membership = pymetis.part_graph(
            n_clusters,
            adjacency=adj_matrix,
        )
    else:
        xadj = [0]
        adjncy = []
        eweights_flat = []
        for neighbors, weights in zip(adj_matrix, eweights):
            adjncy.extend(neighbors)
            eweights_flat.extend(weights)
            xadj.append(len(adjncy))

        csr_adjacency = pymetis.CSRAdjacency(xadj, adjncy)

        _, membership = pymetis.part_graph(
            n_clusters,
            adjacency=csr_adjacency,
            eweights=eweights_flat,
        )

    return np.asarray(membership, dtype=np.int32)

def build_metis_cluster_labels(data: np.ndarray,
                              dims: int | None = None,
                              granularity_min: int = 4,
                              granularity_max: int = 30,
                              granularity_levels: int = 5,
                              n_neighbors: int = 30) -> dict[str, np.ndarray]:
    """Build multi-scale cluster labels using PyMetis.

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
    n_neighbors : int, optional
        Number of neighbors to use for constructing the k-nearest neighbor graph. Default is 30.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary mapping keys of the form ``'metis_{n_clusters}'`` to 1-D
        integer label arrays of length ``n_obs``, containing hard cluster
        assignments produced by PyMetis for each requested number of clusters.
    """

    if dims is not None:
        data = data[:, :dims]

    cluster_levels = np.geomspace(granularity_min, granularity_max, num=granularity_levels).astype(int)
    cluster_levels = np.array(sorted(set(cluster_levels.tolist()))) #Avoid duplicates (deletes them)

    adjacency_matrix, eweights = make_knn_adjacency(data, n_neighbors=n_neighbors)

    cluster_labels = {}
    for n_clusters in cluster_levels:
        labels = metis_cluster(adjacency_matrix, n_clusters, eweights=eweights)
        cluster_labels[f"metis_{n_clusters}"] = labels

    return cluster_labels

def build_leiden_cluster_labels(data: np.ndarray,
                                 dims: int | None = None,
                                 resolution_min: float = 1,
                                 resolution_max: float = 5,
                                 resolution_levels: int = 5,
                                 n_neighbors: int = 15,
                                 random_state: int = 0
                                 ) -> dict[str, np.ndarray]:
    """Build multi-scale cluster labels using Leiden community detection.

    Parameters
    ----------
    data : np.ndarray
        Input array of shape ``(n_obs, n_features)``.
    dims : int or None, optional
        If provided, only the first ``dims`` columns of ``data`` are used.
    resolution_min : float, optional
        Minimum resolution parameter to consider (inclusive). Default is 1.0.
    resolution_max : float, optional
        Maximum resolution parameter to consider (inclusive). Default is 20.0.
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
        Dictionary mapping keys of the form ``'hier_res{resolution}'`` to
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

    if dims is not None:
        data = data[:, :dims]

    resolution_grid = np.geomspace(resolution_min, resolution_max, num=resolution_levels).astype(int)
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
        key = f"hier_res{resolution:.4g}".replace(".", "p")
        cluster_labels[key] = labels

    return cluster_labels