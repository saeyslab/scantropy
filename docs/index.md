---
html_theme.sidebar_secondary.remove: true
---

# Scantropy

:::{toctree}
:hidden:

Scantropy <self>
Installation <installation>
Intro <tutorials/intro>
API <autoapi/index>
:::

::::{div} hero
![scantropy logo](../img/scantropy_logo.png){.hero-logo}
::::

Scantropy is a fast, lightweight tool to detect anisotropy in single-cell data: it tests cell groups for gradients and continua, and quantifies them per cell. Genes that change together along these directions are grouped into modules, uncovering coordinated programs behind processes like differentiation or the cell cycle, directly from an AnnData object.

## The pipeline

All results are stored in the same AnnData object, so each step builds on the previous ones.

::::{div} pipeline-figure
:::{image} ../img/scantropy_pipeline.png
:alt: The scantropy pipeline
:target: _images/scantropy_pipeline.png
:::
::::

## What your data needs

Scantropy works on an [AnnData](https://anndata.readthedocs.io) object preprocessed with [scanpy](https://scanpy.readthedocs.io):

- a PCA in `adata.obsm['X_pca']` (or a batch-corrected one, passed with `pca_key`)
- a neighbors graph built on that same PCA, e.g. with `scanpy.pp.neighbors(adata)`
- a column in `adata.obs` with the groups to test, e.g. cell types (only for `groupby`)
- the library-sized & log-normalised counts in `adata.X` or in a layer (for `compute_modules`)

The [Intro](tutorials/intro) shows how to prepare all of this.

## In a few lines

```python
import scantropy as scan

scan.compute_anisotropy(adata, groupby="cell_type", multi_resolution=True)
scan.compute_modules(adata, layer="lognorm")
scan.score_modules(adata, basis="umap")

scan.compute_metamodules(adata)
scan.score_metamodules(adata, basis="umap")
```

The [Intro](tutorials/intro) walks through the full workflow on a real dataset.
