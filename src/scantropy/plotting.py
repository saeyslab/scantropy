"""
Functions that help with plotting the anisotropy score and related visualizations.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def anisotropy_heatmap(Es_dict: dict[str, np.ndarray],
                       rejected_dict: dict[str, np.ndarray],
                       prefix: str = 'dim',
                       figsize: tuple[int, int] = (10, 6),
                       ) -> None:
    
    """Plot a heatmap of the anisotropy test results for each group."""

    ndim = Es_dict[next(iter(Es_dict))].shape[0]  # Get the number of dimensions from the first entry
    idx = [f"{prefix}{i+1}" for i in range(ndim)]

    # Plot the heatmap with Es values
    heatmap_df = pd.DataFrame(Es_dict, index=idx)
    plt.figure(figsize=figsize)
    sns.heatmap(heatmap_df.T, cmap="Reds_r", cbar=True, linewidths=.5)
    plt.title("Anisotropy scores across cell types")
    plt.tight_layout()
    plt.show()

    # Plot the heatmap with rejected dimensions
    rejected_df = pd.DataFrame(rejected_dict, index=idx)
    plt.figure(figsize=figsize)
    sns.heatmap(rejected_df.T, cmap="vlag", cbar=False, linewidths=.5)
    plt.title("Rejected dimensions across cell types")
    plt.tight_layout()
    plt.show()

    return None