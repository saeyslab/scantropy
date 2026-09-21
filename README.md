<div align="center">
  <img src="https://raw.githubusercontent.com/LuLeom/scantropy/main/img/scantropy_logo.png" alt="scantropy logo" width="320">
  <h1>Detect anisotropy in tabular data</h1>
</div>

|        |        |
|--------|--------|
| Package | [![Latest PyPI Version](https://img.shields.io/pypi/v/scantropy.svg)](https://pypi.org/project/scantropy/) [![Supported Python Versions](https://img.shields.io/pypi/pyversions/scantropy.svg)](https://pypi.org/project/scantropy/)  |
| Meta   | [![Code of Conduct](https://img.shields.io/badge/Contributor%20Covenant-v2.0%20adopted-ff69b4.svg)](CODE_OF_CONDUCT.md) |

*TODO: the above badges that indicate python version and package version will only work when package will be on PyPI.*

**Scantropy** is a python package that provides two core workflows:

- `multiscale_anisotropy(...)` to quantify anisotropy for each observation across multiple clustering scales.
- `group_anisotropy(...)` to summarize anisotropy across categorical groups of observations (such as cell types) and visualize anisotropy across dimensions.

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

### With numpy array
```python
from scantropy import multiscale_anisotropy, group_anisotropy

# Suppose `pca_matrix` is a numpy.ndarray in the shape (n_observations, n_pc).
scores = multiscale_anisotropy(pca_matrix)

# Suppose `group_array` is a 1-D numpy.ndarray containing labels for the
# observations in `pca_matrix`
# by default it will plot the anisotropy heatmap
group_scores = group_anisotropy(data, group_array)
```

### With AnnData
Scantropy requires having a pca (or batch-corrected pca) in a `.obsm` slot and a nearest neighbors distance matrix/graph (e.g. output of `sc.pp.neighbors`) in a `obsp` slot. For the full analysis, we recommend keeping the lognorm matrix in `.X` or stored in a `.layers` slot (which should be specified)

```python
import scantropy as scan

# Suppose `adata` is an anndata.AnnData object with valid .obsm['X_pca']
# and .obsp['distances', 'connectivities']
scan.run_scantropy(adata)  # will run only the multiscale analysis

# OR, for the full scantropy workflow. Suppose .obs['cell_type'] exists in
# the AnnData object and .layers['lognorm'] stores log-normalized &
# unscaled counts.
scan.run_scantropy(adata, groupby='cell_type', data_full='lognorm')

# Plot feature correlated with anisotropic dimensions
scan.plot_genes(adata)
```

As the documentation is still a work in progress, please use ```help()``` to check function parameters
and the example notebooks in `example_notebooks/` for usage examples and further guidance.

```python
import scantropy as scan
help(scan.run_scantropy)
help(scan.plot_genes)
help(scan.multiscale_anisotropy)
help(scan.group_anisotropy)
```
## Copyright

- Copyright © 2026 Luca Leomazzi.
- Free software distributed under the [MIT License](./LICENSE).
