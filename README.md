<div align="center">
  <img src="img/scantropy_logo.png" alt="scantropy logo" width="320">
  <h2>Detect dynamical gene modules in sc-RNAseq data via anisotropy</h2>
</div>

<!-- badges: start -->
[![pytest](https://github.com/saeyslab/scantropy/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/saeyslab/scantropy/actions/workflows/test.yaml)
[![pypi](https://github.com/saeyslab/scantropy/actions/workflows/release.yaml/badge.svg?event=release)](https://github.com/saeyslab/scantropy/actions/workflows/release.yaml)
[![codecov](https://codecov.io/github/saeyslab/scantropy/graph/badge.svg?token=6s4oOnA3zY)](https://codecov.io/github/saeyslab/scantropy)
<!-- badges: end -->

**Scantropy** is a fast, lightweight tool to detect transcriptional dynamics in single-cell data. It finds the main axes of variation in each cell group by testing anisotropy.
Genes that change together along them are grouped into **modules**, the coordinated programs _within_ a cell group.
Similar modules across groups are linked into **metamodules**, the programs shared _between_ cell groups.
All it needs is an AnnData object with a PCA and a per-cell annotation.

## Get started

You can install this package into your preferred Python environment using pip (**NOT YET AVAILABLE, please install from github**)

```bash
pip install scantropy
```

Alternatively, you can install from github
```bash
python -m pip install git+https://github.com/saeyslab/scantropy.git@main
```
or
```bash
uv pip install git+https://github.com/saeyslab/scantropy.git@main
```

## Example

### With AnnData
Scantropy requires having a PCA (or batch-corrected PCA) in a `.obsm` slot and a column of group labels (e.g. cell types or clusters) in `.obs`. For the full analysis, we recommend keeping the lognorm matrix in `.X` or stored in a `.layers` slot (which should be specified).

Module and metamodule activity can be visualized on any embedding in `.obsm` (e.g. `'umap'`) with `score_modules()` and `score_metamodules()`.

```python
import scantropy as scan

# Full workflow
scan.compute_anisotropy(adata, groupby="cell_type")

scan.compute_modules(adata, layer="lognorm")
scan.score_modules(adata, plot=True, basis="umap")

scan.compute_metamodules(adata)
scan.score_metamodules(adata, plot=True, basis="umap")
```

### With numpy array
Usage with numpy array is intended for non-single-cell data and currently provides only the anisotropy test results.

```python
from scantropy import group_anisotropy

# Suppose `pca_matrix` is a numpy.ndarray in the shape (n_observations, n_pc)
# and `group_array` is a 1-D numpy.ndarray containing labels for the
# observations in `pca_matrix`
# by default it will plot the anisotropy heatmap
results = group_anisotropy(pca_matrix, group_array)
scores = results["scores"]  # per-observation anisotropy index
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

## AI Usage Disclaimer

This repository, its desing and experiments are the product of the authors' own research and development.
AI coding tools were used as a support for code review,
efficiency improvements, documentation, and plotting functions. All
AI-assisted outputs were critically reviewed, tested, and revised by the
authors.
