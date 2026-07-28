"""
"""

from .core import test_anisotropy
from .clustering import build_hierarchical_cluster_labels
import numpy as np
import pandas as pd

def compute_anisotropy_score(variance_exp: np.ndarray,
                             Es: np.ndarray,
                             rejected: np.ndarray) -> float:
    
    return float(np.sum(variance_exp[rejected] * np.maximum(1 - Es[rejected], 0)))


def multiscale_anisotropy(data: np.ndarray,
                          variance_exp: np.ndarray,
                          method: str = 'ward',
                          metric: str = 'euclidean',
                          dims: int | None = None,
                          return_results: bool = False) -> pd.DataFrame | np.ndarray:
    
    cluster_labels = build_hierarchical_cluster_labels(data, method=method, metric=metric, dims=dims)
    #continua computando il trajantula score
    
    #initilize a empty dataframe
    df_hier_scores = pd.DataFrame()

    for hier,labels in cluster_labels.items():

        cell_scores = np.zeros(data.shape[0])

        for group in np.unique(labels):
            mask = labels == group
            x = data[mask]
            Es, rejected, _ = tnt.test_anisotropy(x)
            cell_scores[mask] = compute_anisotropy_score(variance_exp, Es, rejected)

        #minmax scale for cell scores for each hierarchy
        cell_scores = (cell_scores - cell_scores.min()) / (cell_scores.max() - cell_scores.min())
        df_hier_scores[hier] = cell_scores
    
    #add a columns to df which stores the average over alla the hierarchies
    df_hier_scores['anisotropy_score_tot'] = df_hier_scores.mean(axis=1)

    if return_results:
        return df_hier_scores
    else:
        return df_hier_scores['anisotropy_score_tot'].to_numpy()

