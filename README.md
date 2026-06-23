# TRAJantula

Detect directional bias (anisotropy) in single-cell gene expression trajectories across cell groups using statistical testing and False Discovery Rate (FDR) correction.

## Dependencies

- `anndata` — AnnData object format for single-cell data
- `numpy`, `pandas`, `scipy` — Numerical and statistical computing
- `matplotlib`, `seaborn` — Visualization
- `statsmodels` — Multiple testing correction (FDR)
- *Optional*: `gseapy` — Gene set enrichment analysis for annotating results

Install via:
```bash
pip install anndata numpy pandas scipy matplotlib seaborn statsmodels gseapy
```

## How to use?

*Temporary:* please be sure to have the dependencies listed above installed and to move the file `trajantula.py` in your current working folder, then import it

Input if TRAJantula is an anndata with a valid PCA (single sample) or a PCA built from a batch-corrected count matrix (e.g. from scVI, Scanorama, combat)
### Quick Start

```python
import anndata as ad
import trajantula as tnt

# Load your data (must have PCA computed or compute vias sc.pp.pca())
adata = ad.read_h5ad('your_data.h5ad')

# Run TRAJantula analysis
tnt.run_trajantula(adata, group='cell_type')  # Specify your cell group column

# Access & plot results
anisotropy_df = adata.uns['Trajantula']['anisotropy_score']  # Per-group summary
sc.pl.umap(adata) #umap should be already computed
```

### Full Workflow

```python
# 1. Run anisotropy test
tnt.run_trajantula(adata, 
                   group='cell_type',           # Column name in adata.obs
                   obsm='X_pca',               # PCA embeddings (default)
                   uns_key='Trajantula',       # Storage key in adata.uns
                   local_weights=True)         # Use local gene weights

# 2. Visualize anisotropic PCs
tnt.plot_anisotropy_heatmap(adata)  # Heatmap of anisotropy scores 
tnt.plot_anisotropy_heatmap(adata, binary = True)  # Heatmap of test results (positive vs negative)

# 3. Extract and annotate top results
top_results = tnt.top_n_results(adata, n=5, annotate=False) #annotate = True if you want gsea annotations
# Returns: top 5 anisotropic PCs with gene set enrichment
```

## Key Concepts

**Anisotropy Score**: Measures directional bias in gene expression variance for each cell group. Higher scores indicate strong directional trends in trajectory.

**Rejected PCs**: Principal components with significant anisotropy (after FDR correction at α=0.01).

**Gene Weights**: Contribution of each gene to the anisotropic dimensions—identifies which genes drive the trajectory direction.

## Parameters

`run_trajantula(adata, group, obsm='X_pca', uns_key='Trajantula', local_weights=True)`

- **group** (str): Column name in `adata.obs` defining cell groups
- **obsm** (str): Key in `adata.obsm` containing embeddings (default: PCA)
- **uns_key** (str): Where to store results in `adata.uns`
- **local_weights** (bool): If True, compute gene weights specific to each group; if False, use global PCA loadings

`top_n_results(adata, uns_key='Trajantula', n=5, dim_prefix='PC ', annotate=False)`

- **n** (int or 'full'): Number of top anisotropic dimensions to return
- **annotate** (bool): Add gene set enrichment annotations (requires gseapy)

## Output

Results stored in `adata.uns['Trajantula']`:
- **Es**: Test statistics per PC per group
- **rejected**: Boolean array of significant PCs (FDR-corrected)
- **pvals_corrected**: Adjusted p-values
- **anisotropy_score**: Variance-weighted score for each cell group
- **gene_weights**: Gene × PC weight matrices (per group or global)

Per-cell scores added to `adata.obs['anisotropy_score']`

## Interpretation

1. **High anisotropy score** → Strong directional trends in gene expression for that cell group
2. **Rejected PCs** → Dimensions where variance is over-dispersed (not isotropic)
3. **Top genes** → High gene weights in rejected PCs identify trajectory-driving genes

## Requirements

- PCA must be pre-computed in `adata.uns['pca']['variance']`
- Cell groups must exist in `adata.obs`
