# Welcome to scantropy

|        |        |
|--------|--------|
| Package | [![Latest PyPI Version](https://img.shields.io/pypi/v/scantropy.svg)](https://pypi.org/project/scantropy/) [![Supported Python Versions](https://img.shields.io/pypi/pyversions/scantropy.svg)](https://pypi.org/project/scantropy/)  |
| Meta   | [![Code of Conduct](https://img.shields.io/badge/Contributor%20Covenant-v2.0%20adopted-ff69b4.svg)](CODE_OF_CONDUCT.md) |

*TODO: the above badges that indicate python version and package version will only work if your package is on PyPI.
If you don't plan to publish to PyPI, you can remove them.*

scantropy is a lightweight toolkit for detecting anisotropy in tabular data, with a focus on high-dimensional feature structure and group-level comparisons.

It provides two core workflows:

- `multiscale_anisotropy(...)` to quantify anisotropy for each observation across multiple clustering scales.
- `group_anisotropy(...)` to summarize anisotropy across categorical groups of observations (such as cell types) and visualize anisotropy across dimensions.

## Get started

**NOT YET AVAILABLE** You can install this package into your preferred Python environment using pip:

```bash
pip install scantropy
```

Alternatively, you can install from github
```python
python -m pip install git+https://github.com/LuLeom/scantropy.git@main
```

## Example

```python
import numpy as np
import anndata as ad
from scantropy import multiscale_anisotropy, group_anisotropy

# --- numpy input --------------------------------------------------------
data = np.random.randn(100, 50)  # (n_samples, n_features)

# per-sample anisotropy scores (aggregated across resolutions)
scores = multiscale_anisotropy(data)

# get detailed clustering results (returned only for numpy input)
scores, res_scores_df, cluster_labels_df = multiscale_anisotropy(
    data,
    return_clustering_results=True,
)

# group-level anisotropy from a 1-D group label array
groupby = np.random.choice(["A", "B", "C"], size=data.shape[0])
group_scores = group_anisotropy(data, groupby)

# --- AnnData input --------------------------------
# Suppose `adata` already has PCA in `adata.obsm['X_pca']` (optionally
# batch-corrected, e.g. with Harmony) and you have run `sc.pp.neighbors`
# so a neighbors graph is available for Leiden clustering.
# multiscale_anisotropy will use `adata.obsm['X_pca']` and write Leiden
# labels into `adata.obs` (keys starting with `scantropy_leiden_res_`).

# compute sample-level anisotropy
sample_scores = multiscale_anisotropy(adata)

# compute group-level anisotropy using an `.obs` column name
group_scores = group_anisotropy(adata, 'cell_type')
```

As the documentation is still a work in progress, please refer to the `docs/` directory
and the example notebooks in `jupyter_ntbs/` for usage examples and further guidance.
````
help(multiscale_anistropy)
help(group_anistropy)
## Copyright

- Copyright © 2026 Luca Leomazzi.
- Free software distributed under the [MIT License](./LICENSE).
