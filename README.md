<div align="center">
  <img src="img/scantropy_logo.png" alt="scantropy logo" width="320">
  <h1>Detect anisotropy in tabular data</h1>
</div>

|        |        |
|--------|--------|
| Package | [![Latest PyPI Version](https://img.shields.io/pypi/v/scantropy.svg)](https://pypi.org/project/scantropy/) [![Supported Python Versions](https://img.shields.io/pypi/pyversions/scantropy.svg)](https://pypi.org/project/scantropy/)  |
| Meta   | [![Code of Conduct](https://img.shields.io/badge/Contributor%20Covenant-v2.0%20adopted-ff69b4.svg)](CODE_OF_CONDUCT.md) |

*TODO: the above badges that indicate python version and package version will only work when package will be on PyPI.*

**Scantropy** is a fast, lightweight tool to detect anisotropy in single-cell data: it tests cell groups for gradients and continua, and quantifies them per cell. Genes that change together along these directions are grouped into modules, uncovering coordinated programs behind processes like differentiation or the cell cycle, directly from an AnnData object.

## Get started

You can install this package into your preferred Python environment using pip (**NOT YET AVAILABLE, please install from github**)

```bash
pip install scantropy
```

Alternatively, you can install from github
```bash
python -m pip install git+https://github.com/LuLeom/scantropy.git@main
```
or
```bash
uv pip install git+https://github.com/LuLeom/scantropy.git@main
```

## Example

### With AnnData
Scantropy requires having a pca (or batch-corrected pca) in a `.obsm` slot and a column of group labels (e.g. cell types or clusters) in `.obs`. For the full analysis, we recommend keeping the lognorm matrix in `.X` or stored in a `.layers` slot (which should be specified)

```python
import scantropy as scan

# Full workflow
scan.compute_anisotropy(adata, groupby='cell_type')

scan.compute_modules(adata, layer='lognorm')
scan.score_modules(adata, plot= True, basis='umap')

scan.compute_metamodules(adata)
scan.score_metamodules(adata, plot= True, basis='umap')
```

### With numpy array
```python
from scantropy import group_anisotropy

# Suppose `pca_matrix` is a numpy.ndarray in the shape (n_observations, n_pc)
# and `group_array` is a 1-D numpy.ndarray containing labels for the
# observations in `pca_matrix`
# by default it will plot the anisotropy heatmap
results = group_anisotropy(pca_matrix, group_array)
scores = results['scores']  # per-observation anisotropy index
```

As the documentation is still a work in progress, please use ```help()``` to check function parameters.

```python
import scantropy as scan
help(scan.compute_anisotropy)
help(scan.compute_modules)
help(scan.plot_genes)
help(scan.score_modules)
help(scan.compute_metamodules)
help(scan.score_metamodules)
help(scan.group_anisotropy)
```
## Copyright

- Copyright © 2026 Luca Leomazzi.
- Free software distributed under the [MIT License](./LICENSE).

## AI Usage Disclaimer

This repository, its desing and experiments are the product of the authors' own research and development.
AI coding tools were used as a support for code review,
efficiency improvements, documentation, and plotting functions. All
AI-assisted outputs were critically reviewed, tested, and revised by the
authors.