# Welcome to scantropy

|        |        |
|--------|--------|
| Package | [![Latest PyPI Version](https://img.shields.io/pypi/v/scantropy.svg)](https://pypi.org/project/scantropy/) [![Supported Python Versions](https://img.shields.io/pypi/pyversions/scantropy.svg)](https://pypi.org/project/scantropy/)  |
| Meta   | [![Code of Conduct](https://img.shields.io/badge/Contributor%20Covenant-v2.0%20adopted-ff69b4.svg)](CODE_OF_CONDUCT.md) |

*TODO: the above badges that indicate python version and package version will only work if your package is on PyPI.
If you don't plan to publish to PyPI, you can remove them.*

scantropy is a lightweight toolkit for detecting anisotropy in tabular data, with a focus on high-dimensional feature structure and group-level comparisons.

It provides two core workflows:

- `multiscale_anisotropy(...)` to quantify anisotropy for each sample across multiple clustering scales.
- `group_anisotropy(...)` to summarize anisotropy across categorical groups such as cell types, batches, or conditions.

## Get started

**NOT YET AVAILABLE** You can install this package into your preferred Python environment using pip:

```bash
pip install scantropy
```

Alternatively, you can install from github
```python
python -m pip install git+https://github.com/LuLeom/scantropy.git@dev
```

## Example

Suppose you already have a numeric `data` matrix and a `var_exp` array containing the variance explained by each feature (for example from PCA):

```python
import numpy as np
from scantropy import multiscale_anisotropy, group_anisotropy

# data: shape (n_samples, n_features)
# var_exp: shape (n_features,)
# groupby: categorical labels of length n_samples

# Sample-level anisotropy using default parameters
anisotropy_score = multiscale_anisotropy(data, var_exp)

# Group-level anisotropy using default parameters
group_scores = group_anisotropy(data, var_exp, groupby)

# Optional detailed outputs
hierarchy_scores, cluster_labels = multiscale_anisotropy(
    data,
    var_exp,
    return_results=True,
)

group_scores_verbose, es_by_group, rejected_by_group, pvals_by_group = group_anisotropy(
    data,
    var_exp,
    groupby,
    verbose=True,
)
```
## Copyright

- Copyright © 2026 Luca Leomazzi.
- Free software distributed under the [MIT License](./LICENSE).
