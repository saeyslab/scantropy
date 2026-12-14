# Changelog

Please describe changes for every Pull Request

## Major Changes
* Scantropy implemented as a package (PR #6)
* Added AnnData support (PR #8)
* `workflows.py` module allow to run end-to-end scantropy pipeline on AnnData objects with few user-facing commands (PR #12)
* Implemented scantropy modules/metamodules in `modules.py` (PR#18)
* Remove Leiden multi-resolution analysis and module `cluster`(PR#22)

## Breaking Changes
* `run_scantropy` is replaced by `compute_anisotropy`, which only tests the anisotropy. The feature correlations (`feat_associations` is dropped, `data_full` is now `layer`; `mask_var`, `min_nonzero_obs`, `min_nonzero_frac` and `min_std` keep their names) are computed by `compute_modules` (PR #21)
* `quantify_anisotropy` is renamed `multi_resolution`, `.obs['anisotropy_score']` is renamed `.obs['anisotropy_index']`, and `compute_anisotropy_score` is renamed `compute_anisotropy_index` (PR #21)
* `.uns['scantropy']['raw_correlations']` stores the `layer` instead of `data_full`, so objects saved with an earlier version have to be recomputed (PR #21)
* The Leiden multi-resolution analysis is removed: the `clustering.py` module and all the functions and requirements related (e.g. knn in anndata) + the `leidenalg`, `igraph` and `scikit-learn` dependencies. `groupby` is now required; to score cells without labels, cluster them first and pass the clusters as `groupby` (PR #22)
* The anisotropy index weights each anisotropic dimension by its standard deviation across the dataset (normalised to the largest) instead of its variance (PR #22)

## Minor Changes
* Created .github folder and pull request template (PR #7)
* Created example notebook (PR #8)
* Improved handling of anndata objects (PR #9)
* Default leiden resolution to 3 instead of 5 (PR #12)
* Added .gittatributes file (PR #13)
* docs/ includes a tutorial notebook and image logo added (PR #14)
* Module and metamodule heatmaps grow with their number of genes (0.1 in per row, at 200 dpi), so the gene names stay legible (PR #19)
* Intro notebook rebuilt on the pancreas dataset with the current API (modules, metamodules, scoring). README and documentation updated. (PR #21)
* The anisotropy heatmap shows 1 - Es (the excess variance share per PC) instead of Es, and the multi-resolution result is called the anisotropy index instead of the anisotropy score (PR #21)
* Docs: installation page, sidebar and theme tweaks, and unit tests for `modules.py` (PR #21)
* README, docs, intro notebook and pipeline figure updated to the group-based anisotropy index (PR #22)
* Added AI disclaimer and configure Read the Docs builds (PR #27)
* Consistent docstring wording in `workflows.py` (gene, cell, expression matrix), README intro rewritten and default `min_size` for metamodules to 5 (PR #30)
* Set up the scverse cookiecutter template: `pyproject.toml` in the template layout (hatch-test matrix, ruff, mypy, prek), pre-commit hooks, GitHub workflows (tests with codecov, build check, PyPI release, autofix.ci), dependabot, issue templates, Read the Docs configuration (`hatch run docs:build`), editor settings and `.cruft.json`; the `test`/`build` hatch environments are replaced by `hatch test` and `hatch build`, the `docs` dependency group is renamed `doc`, and the version is set in `src/scantropy/__init__.py` (`scantropy.__version__`) instead of `pyproject.toml`
* Type checking with mypy passes, including the tests (every function is annotated): new `scantropy.typing` module with the `Matrix` type (a numpy array or a CSR/CSC sparse matrix or array), overloads give `group_anisotropy` and `plot_gene_by_dim` exact return types, and `compute_modules`, `score_modules` and `score_metamodules` raise a TypeError for an unsupported `.X`/layer (e.g. None, COO, dask) or a lazily loaded `.obs`; warnings point at the caller's line (`stacklevel=2`)

## New Features
* Implemented leiden clustering as default (PR #8)
* Implemented correlations + plotting of correlated features (PR#12)
* `mask_var` parameter restricts the feature correlations to a subset of `.var`, e.g. the highly variable genes (PR #16)
* New plotting functions for modules and metamodules (PR #18)
* `figsize` parameter for the module and metamodule heatmaps, and `compute_modules(plot=...)` takes 'all' or a list of groups to plot only those (PR #19)
* Implemented `score_modules` and `score_metamodules` (PR #19)
* Added unit tests and `.github/workflows` file (PR #23)
* Added python 3.14 to testing suite

## Bug fixes
* `pearson_corr_coeff` returns a dict with keys 'correlations' and 'feature_names' instead of a tuple, which anndata cannot write: `adata.write_h5ad` failed on `.uns['scantropy']['raw_correlations']` (PR #17)
