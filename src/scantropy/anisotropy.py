"""
Functions for computing anisotropy indices for each observation in a dataset,
from pre-defined groups of observations based on a categorical variable.
"""

from typing import Any, overload

from .core import test_anisotropy
import numpy as np
import anndata as ad

def compute_anisotropy_index(var_weight: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    """Anisotropy index of a group: the excess variance share of its anisotropic dimensions.

    Parameters
    ----------
    var_weight : np.ndarray
        Variance of each dimension across the whole dataset, of shape (n_dims,).
    Es : np.ndarray
        E-statistic of each dimension in the group, as returned by `test_anisotropy`, of shape (n_dims,).
    rejected : np.ndarray
        Boolean array of shape (n_dims,) flagging the anisotropic dimensions of the group.

    Returns
    -------
    float
        The sum of ``1 - Es`` (clipped at 0) over the anisotropic dimensions, each weighted by its standard
        deviation across the dataset divided by the largest one. 0 when no dimension is anisotropic.
    """
    var_weight =np.sqrt(var_weight / var_weight.max())  # standard deviations, normalised to [0, 1]
    return float(np.sum(var_weight[rejected] * np.maximum(1 - Es[rejected], 0)))


@overload
def group_anisotropy(data: np.ndarray,
                     groupby: np.ndarray,
                     alpha: float = 0.01,
                     pca_key: str = "X_pca",
                     plot: bool = True,
                     figsize: tuple[int, int] = (10, 6),
                     prefix: str = 'dim'
                     ) -> dict[str, Any]: ...


@overload
def group_anisotropy(data: ad.AnnData,
                     groupby: str,
                     alpha: float = 0.01,
                     pca_key: str = "X_pca",
                     plot: bool = True,
                     figsize: tuple[int, int] = (10, 6),
                     prefix: str = 'dim'
                     ) -> None: ...


def group_anisotropy(data: np.ndarray | ad.AnnData,
                     groupby: np.ndarray | str,
                     alpha: float = 0.01,
                     pca_key: str = "X_pca",
                     plot: bool = True,
                     figsize: tuple[int, int] = (10, 6),
                     prefix: str = 'dim'
                     ) -> dict[str, Any] | None:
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

        If ``data`` is an AnnData object, the results are stored in ``.uns['scantropy']['group_anisotropy']``, the per-observation
        indices ('scores') also in ``.obs['anisotropy_index']``, and the function returns None.
        If ``data`` is a numpy array, the function returns the dictionary of results.

    Notes
    -----
    A group is a cloud of points in PCA space. A round cloud means
    its cells vary in no particular direction. A stretched, cigar-shaped cloud
    means one axis of variation dominates, which is what a continuum or a
    differentiation trajectory looks like. The anisotropy index is a
    per-group measure of how stretched its cloud is, and every cell takes the index of its group.

    As an example: In a round cloud each of the ``m`` dimensions of ``pca_key``
    carries an equal share ``1/m`` of the variance. ``test_anisotropy`` returns
    ``Es[k]``, equal to 1 when dimension ``k`` carries exactly that share and
    dropping below 1 as it exceeds it. The ``rejected`` vector flags the dimensions that
    exceed it beyond chance (FDR at ``alpha``). The anisotropy index sums
    ``1 - Es[k]`` (the excess variance) over the flagged dimensions (rejected == True), each weighted by that dimension's
    standard deviation across the whole dataset, divided by the largest such standard deviation to
    bound it in [0, 1]. Groups with fewer than 20 observations are not tested and score 0.

    Important to note that scaling and using a different number of HVGs will change the PCA representation
    and therefore the anisotropy indices.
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
        adata.obs['anisotropy_index'] = scores
        if 'scantropy' not in adata.uns:
            adata.uns['scantropy'] = {}
        adata.uns['scantropy']['group_anisotropy'] = dict_results
        return None
    else:
        return dict_results
    
