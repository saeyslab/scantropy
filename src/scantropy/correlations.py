"""Association between anisotropic dimensions and original features via Pearson correlation."""

import typing
import warnings
import numpy as np

from .typing import Matrix

def pearson_corr_coeff(data_reduced: np.ndarray,
                      data_full: Matrix,
                      groupby: np.ndarray,
                      feature_names: np.ndarray,
                      mask_var: np.ndarray | None = None,
                      min_nonzero_obs: int = 10,
                      min_nonzero_frac: float = 0.05,
                      min_std: float = 0.01,
                        ) -> dict[str, typing.Any]:
    """Compute Pearson correlation coefficients between reduced and full data.
    Supports both dense and sparse data formats. Features that are too sparse or too
    invariant within a group have their correlations set to 0 rather than dropped.

    Expects `data_full`to hold unscaled log-normalised values: the representation `data_reduced` was computed from, before any per-feature scaling.
    Passing scaled data leaves the correlations themselves unchanged but makes the QC from `min_nonzero_obs`, `min_nonzero_frac` and `min_std` inert,
    and passing raw counts makes the correlations track sequencing depth rather than the reduced dimensions.

    Parameters
    ----------
    data_reduced : np.ndarray
        Reduced data array of shape (n_obs, n_reduced_features).
    data_full : np.ndarray or scipy CSR/CSC sparse matrix or array
        Full data array of shape (n_obs, n_full_features) from which the reduced data was derived.
        Can be dense or sparse. Expected to hold log-normalised values: the representation
        `data_reduced` was computed from, before any per-feature scaling. Per-feature scaling
        leaves the correlations themselves unchanged but makes the QC below inert, and raw counts
        make the correlations track sequencing depth rather than the reduced dimensions.
    groupby : np.ndarray
        Array of shape (n_obs,) indicating the group each observation belongs to.
    feature_names : np.ndarray
        Names of the columns of `data_full`, of length n_full_features.
    mask_var : np.ndarray, optional
        Boolean array of length n_full_features selecting the features of `data_full` to
        correlate, in the same sense as scanpy's `mask_var`: True keeps a feature, False masks
        it out. Masked-out features are dropped rather than zeroed, so every group's matrix has
        one row per selected feature and the returned `feature_names` is subset alongside it,
        keeping row i pointing at feature_names[i]. Restricting the correlations to the features
        `data_reduced` was computed from, typically the highly variable ones, is both cheaper and
        easier to read. If None, every feature is used.
    min_nonzero_obs : int, default 10
        Minimum number of observations of a group in which a feature has to be non-zero for its
        correlations to be kept. Combined with `min_nonzero_frac` as
        max(min_nonzero_obs, ceil(min_nonzero_frac * n_obs_in_group)), so a feature has to clear
        both floors. Set to 0 to rely on `min_nonzero_frac` alone.
    min_nonzero_frac : float, default 0.05
        Minimum fraction of the observations of a group in which a feature has to be non-zero for
        its correlations to be kept. Set to 0 to rely on `min_nonzero_obs` alone.
    min_std : float, default 0.01
        Minimum within-group standard deviation, in the units of `data_full`, that a feature has
        to reach for its correlations to be kept. This is a floor for degenerate and near-constant
        features: on log-normalised data a feature has a small standard deviation because it is
        non-zero in few observations, so `min_nonzero_obs` and `min_nonzero_frac` already reject
        everything this rejects. Raise it above the default only for data on another scale. Set to
        0 to keep every feature whose correlation is defined; undefined correlations are still set
        to 0.

    Returns
    -------
    dict[str, typing.Any]
        'correlations': a dictionary mapping each group to its (n_full_features,
        n_reduced_features) array of correlation coefficients, and 'feature_names': the names
        of the features those rows refer to. Both hold only the features selected by `mask_var`
        when one is given. A dict rather than a tuple, so it can be written to .h5ad.

    Notes
    -----
    Features that fail QC keep their row and get a correlation of 0, they are not dropped, so row
    i of every group's matrix keeps referring to `feature_names[i]`.

    Undefined correlations are always set to 0, whatever the QC thresholds are: a feature that is
    constant within a group, or a reduced dimension that is constant within a group, has no
    correlation rather than a small one.

    The correlations of a small group stay noisy however strict the thresholds are, so read the
    most strongly correlated features of a small group with care."""

    feature_names = np.asarray(feature_names)
    groupby = np.asarray(groupby)
    if len(feature_names) != data_full.shape[1]:
        raise ValueError(f"feature_names has length {len(feature_names)}, "
                         f"but data_full has {data_full.shape[1]} features")
    if min_nonzero_obs < 0:
        raise ValueError(f"min_nonzero_obs must be non-negative, got {min_nonzero_obs}.")
    if not 0 <= min_nonzero_frac <= 1:
        raise ValueError(f"min_nonzero_frac must lie between 0 and 1, got {min_nonzero_frac}.")
    if min_std < 0:
        raise ValueError(f"min_std must be non-negative, got {min_std}.")

    # Subset before anything else, so the QC, the warnings and the returned feature names all
    # describe the features that were actually correlated.
    if mask_var is not None:
        mask_var = np.asarray(mask_var)
        if mask_var.dtype != bool:
            raise ValueError(f"mask_var must be a boolean array, got dtype {mask_var.dtype}.")
        if mask_var.shape != (data_full.shape[1],):
            raise ValueError(f"mask_var has shape {mask_var.shape}, "
                             f"but data_full has {data_full.shape[1]} features")
        if not mask_var.any():
            raise ValueError("mask_var selects no feature; at least one entry has to be True.")
        kept = np.flatnonzero(mask_var)
        data_full = data_full[:, kept]
        feature_names = feature_names[kept]

    # The sparsity thresholds count zeros and min_std is on the scale of the data, so centered or
    # scaled input silently defeats both. Negative values are the tell-tale sign.
    if isinstance(data_full, np.ndarray):
        data_min = float(np.min(data_full))
    else:
        data_min = float(np.min(data_full.data)) if data_full.data.size else 0.0
    if data_min < 0:
        warnings.warn("data_full holds negative values, so it looks centered or scaled. The correlations are unaffected, but the zeros that min_nonzero_obs and min_nonzero_frac count are gone and min_std is no longer on the scale of the data, so the QC will filter almost nothing. Pass the log-normalised, unscaled matrix to avoid this warning.", stacklevel=2)

    correlations = {}

    for group_name in np.unique(groupby):
        mask = (groupby == group_name)
        n_obs_group = int(mask.sum())

        if n_obs_group < 10:
            warnings.warn(f"Group {str(group_name)!r} has {n_obs_group} observation(s); correlations are undefined/not reliable so they are set to 0.", stacklevel=2)
            correlations[group_name] = np.zeros((data_full.shape[1], data_reduced.shape[1]), dtype=float)
            continue

        feat_by_obs = data_full.T[:, mask]           # (n_features, n_obs_in_group)
        obs_by_dim = data_reduced[mask]               # (n_obs_in_group, n_reduced_features)

        dim_centered = obs_by_dim - obs_by_dim.mean(0, keepdims=True)   # center reduced-dim (dense, small)
        dim_std = dim_centered.std(0, ddof=1)                           # per-reduced-dim std, (n_reduced_features,)

        feat_mean = np.asarray(feat_by_obs.mean(axis=1)).ravel()        # per-feature mean across obs (sparse-aware)
        if isinstance(feat_by_obs, np.ndarray):
            feat_sq_mean = np.asarray((feat_by_obs ** 2).mean(axis=1)).ravel()
        else:
            feat_sq_mean = np.asarray(feat_by_obs.multiply(feat_by_obs).mean(axis=1)).ravel()
        feat_var = feat_sq_mean - feat_mean**2                                      # per-feature variance (sparse-aware)
        feat_std = np.sqrt(np.clip(feat_var * n_obs_group/(n_obs_group-1), 0, None))  # per-feature sd, ddof=1

        feat_dim_cov = np.asarray(feat_by_obs @ dim_centered) / (n_obs_group - 1)   # covariance

        # A feature or a reduced dimension that is constant within the group has no spread and an undefined correlation. Leave those entries at 0 
        # instead of letting 0/0 produce NaN. Independent of the QC thresholds below, so it still holds when the user relaxes them.
        denominator = feat_std[:, None] * dim_std[None, :]
        feat_dim_corr = np.zeros(denominator.shape, dtype=float)
        np.divide(feat_dim_cov, denominator, out=feat_dim_corr, where=denominator > 0)
        feat_dim_corr[~np.isfinite(feat_dim_corr)] = 0.0

        # Round values in the correlation matrix to 3 decimal places
        feat_dim_corr = np.round(feat_dim_corr, 3)

        # QC: zero correlations for low-variance and overly-sparse features
        if isinstance(feat_by_obs, np.ndarray):
            n_nonzero = np.count_nonzero(feat_by_obs, axis=1)
        else:
            # astype(bool) turns explicitly stored zeros into False, so they aren't counted
            n_nonzero = np.asarray(feat_by_obs.astype(bool).sum(axis=1, dtype=np.int64)).ravel()
        min_nonzero = max(min_nonzero_obs, int(np.ceil(min_nonzero_frac * n_obs_group)))
        bad_features = (feat_std < min_std) | (n_nonzero < min_nonzero)

        # Mask to 0, do not drop the rows and do not use NaN. Dropping would give each group a different number of rows (the mask is per group) and break the row i <-> feature_names[i]
        # Also, a 0 ranks last in top_corr and top_corr_by_dim and never clears their threshold, while NaN would propagate through any later sum or max.
        feat_dim_corr[bad_features, :] = 0

        if bad_features.all():
            warnings.warn(f"QC masked all {bad_features.size} features in group "
                          f"{str(group_name)!r}: none is non-zero in at least {min_nonzero} "
                          f"of its {n_obs_group} observations with a standard deviation "
                          f"of at least {min_std}", stacklevel=2)

        correlations[group_name] = np.asarray(feat_dim_corr)



    return {'correlations': correlations, 'feature_names': feature_names}


def top_corr_by_dim(corr_result: dict[str, typing.Any],
                rejected_dict: dict[str, np.ndarray],
                n: int = 20,
                ) -> dict[str, dict[int, list[tuple[str, float]]]]:
    """For each group's anisotropic dimensions, list the most strongly correlated features.
       Used in `plot_gene_by_dim` to plot the top n features per dimension.
       
    Parameters
    ----------
    corr_result : dict[str, typing.Any]
        Output of `pearson_corr_coeff`, as stored in `.uns['scantropy']['raw_correlations']`:
        'correlations' maps group -> (n_full_features, n_reduced_features) array and
        'feature_names' holds the names of the full features.
    rejected_dict : dict[str, np.ndarray]
        Output of `group_anisotropy`: group -> boolean array of shape (n_reduced_features,)
        flagging anisotropic dimensions.
    n : int, default 20
        Number of most strongly correlated features (by absolute correlation) to keep
        per dimension.

    Returns
    -------
    dict[str, dict[int, list[tuple[str, float]]]]
        For each group, a dict mapping anisotropic dimension index to a list of n
        (feature_name, correlation) tuples, ordered by decreasing absolute correlation.
    """
    correlations, feature_names = corr_result['correlations'], corr_result['feature_names']
    top_corr: dict[str, dict[int, list[tuple[str, float]]]] = {}

    for group, corr in correlations.items():
        top_corr[group] = {}

        for dim in np.flatnonzero(rejected_dict[group]):
            dim_corr = corr[:, dim]
            top_idx = np.argsort(-np.abs(dim_corr), kind='stable')[:n]
            top_corr[group][int(dim)] = list(zip(feature_names[top_idx], dim_corr[top_idx], strict=True))

    return top_corr


def top_corr(corr_result: dict[str, typing.Any],
                rejected_dict: dict[str, np.ndarray],
                n: int = 20,
                threshold: float = 0.3,
                ) -> dict[str, list[str]]:
    """For each group, pool the features most strongly correlated with its anisotropic dimensions.
       Unlike `top_corr_by_dim`, the per-dimension lists are merged into one non-redundant list per
       group: a feature that ranks high in several dimensions is kept once.

    Parameters
    ----------
    corr_result : dict[str, typing.Any]
        Output of `pearson_corr_coeff`, as stored in `.uns['scantropy']['raw_correlations']`:
        'correlations' maps group -> (n_full_features, n_reduced_features) array and
        'feature_names' holds the names of the full features.
    rejected_dict : dict[str, np.ndarray]
        Output of `group_anisotropy`: group -> boolean array of shape (n_reduced_features,)
        flagging anisotropic dimensions.
    n : int, default 20
        Number of most strongly correlated features (by absolute correlation) to keep
        per anisotropic dimension, before the threshold is applied.
    threshold : float, default 0.3
        Minimum absolute correlation a feature has to reach in a dimension to be kept for
        that anisotropic dimension. Fewer than `n` features are kept from a dimension when not that many
        clear the threshold, and a group whose dimensions hold nothing above it maps to an
        empty list. Set to 0 to keep the top `n` features of every dimension.

    Returns
    -------
    dict[str, list[str]]
        For each group, the names of the features selected across its anisotropic dimensions,
        each listed once and sorted alphabetically.
    """
    correlations, feature_names = corr_result['correlations'], corr_result['feature_names']
    top_corr: dict[str, list[str]] = {}

    for group, corr in correlations.items():
        selected: set[str] = set()

        for dim in np.flatnonzero(rejected_dict[group]):
            abs_corr = np.abs(corr[:, dim])
            top_idx = np.argsort(-abs_corr, kind='stable')[:n]
            top_idx = top_idx[abs_corr[top_idx] >= threshold]
            selected.update(str(name) for name in feature_names[top_idx])

        top_corr[group] = sorted(selected)

    return top_corr