# Changelog

Please describe changes for every Pull Request 

## Major Changes
* Scantropy implemented as a package (PR #6)
* Added AnnData support (PR #8)
* `workflows.py` module allow to run end-to-end scantropy pipeline on AnnData objects with few user-facing commands (PR #12)
* Implemented scantropy modules/metamodules in `modules.py` (PR#18)

## Breaking Changes
* `run_scantropy` is replaced by `compute_anisotropy`, which only tests the anisotropy. The feature correlations (`feat_associations` is dropped, `data_full` is now `layer`; `mask_var`, `min_nonzero_obs`, `min_nonzero_frac` and `min_std` keep their names) are computed by `compute_modules` (PR #21)
* `quantify_anisotropy` is renamed `multi_resolution`, `.obs['anisotropy_score']` is renamed `.obs['anisotropy_index']`, and `compute_anisotropy_score` is renamed `compute_anisotropy_index` (PR #21)
* `.uns['scantropy']['raw_correlations']` stores the `layer` instead of `data_full`, so objects saved with an earlier version have to be recomputed (PR #21)
* The Leiden multi-resolution analysis is removed: `multiscale_anisotropy`, the `clustering` module, the `multi_resolution`, `resolution_min`, `resolution_max`, `resolution_levels`, `neighbors_key`, `key_added` and `return_details` parameters of `compute_anisotropy`, `.uns['scantropy']['test_result_by_group']`, and the `leidenalg`, `igraph` and `scikit-learn` dependencies. `groupby` is now required; to score cells without labels, cluster them first and pass the clusters as `groupby` (PR #22)
* `.obs['anisotropy_index']` is now the anisotropy index of each cell's group, written by `compute_anisotropy` (and `group_anisotropy` on an AnnData object) (PR #22)
* The anisotropy index weights each anisotropic dimension by its standard deviation across the dataset (normalised to the largest) instead of its variance, so indices computed with an earlier version are not comparable and stored `.uns['scantropy']['group_anisotropy']` scores have to be recomputed (PR #22)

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

## New Features
* Implemented leiden clustering as default (PR #8)
* Implemented correlations + plotting of correlated features (PR#12)
* `mask_var` parameter restricts the feature correlations to a subset of `.var`, e.g. the highly variable genes (PR #16)
* New plotting functions for modules and metamodules (PR #18)
* `figsize` parameter for the module and metamodule heatmaps, and `compute_modules(plot=...)` takes 'all' or a list of groups to plot only those (PR #19)
* Implemented `score_modules` and `score_metamodules` (PR #19)

## Bug fixes
* `pearson_corr_coeff` returns a dict with keys 'correlations' and 'feature_names' instead of a tuple, which anndata cannot write: `adata.write_h5ad` failed on `.uns['scantropy']['raw_correlations']` (PR #17)
