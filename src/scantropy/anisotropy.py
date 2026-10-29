"""
Functions for computing anisotropy indices for each observation in a dataset,
either across multiple cluster resolution levels or for pre-defined groups of
observations based on a categorical variable.
"""

from .core import test_anisotropy
from .clustering import build_leiden_cluster_labels, build_leiden_cluster_labels_ad
import numpy as np
import pandas as pd
import anndata as ad

def compute_anisotropy_index(var_weight: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    var_weight = var_weight / var_weight.max()  # Normalize variance weights to [0, 1]
    return float(np.sum(var_weight[rejected] * np.maximum(1 - Es[rejected], 0)))


def multiscale_anisotropy(data: np.ndarray| ad.AnnData,
                          alpha: float = 0.01,
                          resolution_min: float = 1,
                          resolution_max: float = 3,
                          resolution_levels: int = 5,
                          pca_key: str = "X_pca",
                          neighbors_key: str | None = None,
                          key_added: str = "scantropy_leiden_res",
                          return_details: bool = False
                          ) -> None | np.ndarray | tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    
    """Compute anisotropy indices for each observation across multiple cluster resolution levels using Leiden community detection.

    Parameters
    ----------
    data : np.ndarray or ad.AnnData
        Array of shape (n_obs, n_features) representing a PCA or an AnnData object. The AnnData object should contain a PCA representation of the data in .obsm[pca_key]
        and a precomputed neighbors graph in .obsp['connectivities'] or .obsp[.uns[neighbors_key]['connectivities_key']] if ``neighbors_key`` is specified.
    alpha : float, optional
        Significance level for the anisotropy test (default is 0.01).
    resolution_min : float, optional
        Minimum resolution parameter to consider for leiden clustering. Default is 1.
    resolution_max : float, optional
        Maximum resolution parameter to consider for leiden clustering. Default is 3.
    resolution_levels : int, optional
        Number of resolution levels to generate between ``resolution_min`` and ``resolution_max`` using a geometric progression. Default is 5.
    pca_key : str, optional
        Key in .obsm where the PCA representation of the data is stored. Default is 'X_pca'.  Used only when ``data`` is an AnnData object.
    neighbors_key : str, optional
        Use neighbors connectivities as adjacency. If not specified, leiden looks at .obsp['connectivities'] for connectivities (default storage place for pp.neighbors). 
        If specified, leiden looks at .obsp[.uns[neighbors_key]['connectivities_key']] for connectivities.
    key_added : str, optional
        Key in .obs where the leiden cluster labels will be stored. Default is 'scantropy_leiden_res{res}', where {res} is the resolution parameter. Only applicable when ``data`` is an AnnData object.
    return_details : bool, optional
        If True and ``data`` is a numpy array, return the scores together with
        the per-resolution scores and cluster labels. If True and ``data`` is
        an AnnData object, store the per-resolution scores in
        ``.uns['scantropy']['test_result_by_group']``. Default is False.

    Returns
    -------
    None, numpy.ndarray, or tuple
        If ``data`` is an AnnData object, results are stored in
        ``.uns['scantropy']`` and the function returns None. Otherwise, return
        the aggregated per-observation scores. When ``return_details`` is True
        for numpy-array input, return a tuple containing the scores, a DataFrame
        of per-resolution scores, and a DataFrame of cluster labels.

    Notes
    -----
    A cluster is a cloud of points in PCA space. A round cloud means
    its cells vary in no particular direction. A stretched, cigar-shaped cloud
    means one axis of variation dominates, which is what a continuum or a
    differentiation trajectory looks like. ``anisotropy_index`` is a 
    per-cell measure of how stretched its cluster is, averaged over several 
    clustering resolutions so the answer does not hinge on one choice of granularity.

    As an example: In a round cloud each of the ``m`` dimensions of ``pca_key``
    carries an equal share ``1/m`` of the variance. ``test_anisotropy`` returns
    ``Es[k]``, equal to 1 when dimension ``k`` carries exactly that share and
    dropping below 1 as it exceeds it. The ``rejected`` vector flags the dimensions that
    exceed it beyond chance (FDR at ``alpha``). The cluster index sums
    ``1 - Es[k]`` over the flagged dimensions (rejected == True), each weighted by that dimension's
    variance across the whole dataset, divided by the largest such variance to
    bound it in [0, 1]. Every cell takes its cluster's index at each resolution;
    their mean is ``anisotropy_index_tot``.

    Important to note that scaling and using a different number of HVGs will change the PCA representation
    and therefore the anisotropy indices. 
    """

    adata: ad.AnnData | None = None

    if isinstance(data, ad.AnnData):
        cluster_labels = build_leiden_cluster_labels_ad(data,
                                                        resolution_min=resolution_min,
                                                        resolution_max=resolution_max,
                                                        resolution_levels=resolution_levels,
                                                        neighbors_key=neighbors_key,
                                                        key_added=key_added)
        adata = data
        data_matrix = np.asarray(data.obsm[pca_key])

    elif isinstance(data, np.ndarray):
        cluster_labels = build_leiden_cluster_labels(data,
                                                     resolution_min=resolution_min,
                                                     resolution_max=resolution_max,
                                                     resolution_levels=resolution_levels,
                                                     n_neighbors=15,
                                                     random_state=0)
        data_matrix = data
        
    else:
        raise ValueError("Input data must be either a numpy array or an AnnData object.")

    var_weight = np.var(data_matrix, axis=0)

    df_res_scores = pd.DataFrame() #store the anisotropy indices for each resolution level

    for resolution,labels in cluster_labels.items():

        cell_scores = np.zeros(data_matrix.shape[0])

        for group in np.unique(labels):
            mask = labels == group
            x = data_matrix[mask]
            Es, rejected, _ = test_anisotropy(x, alpha=alpha)
            cell_scores[mask] = compute_anisotropy_index(var_weight, Es, rejected)

        df_res_scores[resolution] = cell_scores
    
    df_res_scores['anisotropy_index_tot'] = df_res_scores.mean(axis=1)
    scores = df_res_scores['anisotropy_index_tot'].to_numpy()

    if adata is not None:
        adata.obs['anisotropy_index'] = scores

        if 'scantropy' not in adata.uns:
            adata.uns['scantropy'] = {}

        if return_details:
            adata.uns['scantropy']['test_result_by_group'] = df_res_scores

        return None
    else:
        if return_details:
            df_clusters = pd.DataFrame(cluster_labels)
            return scores, df_res_scores, df_clusters
        else:
            return scores


def group_anisotropy(data: np.ndarray | ad.AnnData,
                     groupby: np.ndarray | str,
                     alpha: float = 0.01,
                     pca_key: str = "X_pca",
                     plot: bool = True,
                     figsize: tuple[int, int] = (10, 6),
                     prefix: str = 'dim'
                     ) -> None | dict:
    """Compute anisotropy indices for pre-defined groups of observations based on a categorical variable.

    Parameters
    ----------
    data : np.ndarray or ad.AnnData
        Array of shape (n_obs, n_features) or an AnnData object. The AnnData object should contain a PCA representation of the data in .obsm[pca_key].
    groupby : np.ndarray or str
        1-D array of categorical group labels (length n_obs) if ``data`` is a numpy array. 
        If ``data`` is an AnnData object, this should be the key to the column in ``.obs`` containing the group labels.
    alpha : float, optional
        Significance level for the anisotropy test (default is 0.01).
    pca_key : str, optional
        Key in .obsm where the PCA representation of the data is stored. Default is 'X_pca'.  Used only when ``data`` is an AnnData object.
    plot : bool, optional
        If True, plot a group x dimension heatmap of the anisotropy test results. Default is True.
    figsize : tuple[int, int], optional
        Size of the heatmap figure. Default is (10, 6). Only useful when ``plot`` is True.
    prefix : str, optional
        Prefix for the dimension labels in the heatmap. Default is 'dim'.
    Returns
    -------
    None or dict
        Creates a dictionary containing the following keys:
        - 'Es_results': dictionary mapping each group to its E-statistics.
        - 'rejected_results': dictionary mapping each group to its boolean array of rejected dimensions.
        - 'pvals_corrected_results': dictionary mapping each group to its corrected p-values.
        - 'group_scores': dictionary mapping each group to its anisotropy index.
        - 'scores': numpy array of anisotropy indices for each observation, in the same order as the input data.

        If ``data`` is an AnnData object, the results are stored in ``.uns['scantropy']['group_anisotropy']`` and the function returns None.
        If ``data`` is a numpy array, the function returns the dictionary of results.
        """

    if isinstance(data, np.ndarray):
        if not isinstance(groupby, np.ndarray):
            raise ValueError("If data is a numpy array, groupby must be a 1-D array of categorical group labels (length n_obs).")
        if data.shape[0] != groupby.shape[0]:
            raise ValueError("Length of groupby array must match the number of observations in data.")

    adata: ad.AnnData | None = None

    if isinstance(data, ad.AnnData):
        if not isinstance(groupby, str):
            raise ValueError("If data is an AnnData object, groupby must be a string representing the key to the column in .obs containing the group labels.")

        adata = data
        groupby = data.obs[groupby].to_numpy()
        data_matrix = np.asarray(data.obsm[pca_key])
    elif isinstance(data, np.ndarray):
        data_matrix = data
    else:
        raise ValueError("Input data must be either a numpy array or an AnnData object.")


    var_weight = np.var(data_matrix, axis=0)
    
    Es_results = {}
    rejected_results = {}
    pvals_corrected_results = {}

    group_scores = {}

    for group in np.unique(groupby):
        mask = groupby == group
        x = data_matrix[mask]
        Es, rejected, pvals_corrected = test_anisotropy(x, alpha=alpha)
        Es_results[group] = Es
        rejected_results[group] = rejected
        pvals_corrected_results[group] = pvals_corrected

        group_scores[group] = compute_anisotropy_index(var_weight, Es, rejected)

    if plot:
        from .plotting import anisotropy_heatmap
        anisotropy_heatmap(Es_results, rejected_results, prefix=prefix, figsize=figsize)

    # define a variable scores that hold the score for each observation by mapping group scores to the original group labels
    scores = np.array([group_scores[group] for group in groupby])

    dict_results = {
                    'scores' : scores,
                    'group_scores' : group_scores,
                    'Es_results' : Es_results,
                    'rejected_results' : rejected_results,
                    'pvals_corrected_results' : pvals_corrected_results
                }
    if adata is not None:
        if 'scantropy' not in adata.uns:
            adata.uns['scantropy'] = {}
        adata.uns['scantropy']['group_anisotropy'] = dict_results
        return None
    else:
        return dict_results
    
