import numpy as np
import pandas as pd
import scipy as sp
import matplotlib.pyplot as plt
import seaborn as sns

def test_anisotropy_fdr(data):

    N= data.shape[0]
    m = data.shape[1]
    X=data

    # center data
    mu_hat = np.mean(X, axis=0)
    Y = np.square(X - mu_hat)

    # perform test in every dimension
    Ts = []
    for k in range(m):
        Z = np.copy(Y)
        Z[:, k] = 0

        T = Z.sum() / (N * (m - 1))
        Ts.append(T)

    # normalize test statistic
    sigma_hat = np.mean(Ts)
    Es = np.array(Ts) / sigma_hat

    # one-tailed FDR correction for high-variance PCs only
    # in this setup, high variance in PC k -> smaller Es[k]
    from statsmodels.stats.multitest import multipletests
    
    alpha = .01
    shape, theta = N*(m-1)/2, 2/(N*(m-1))
    var = sp.stats.gamma(shape, scale=theta)

    # Lower-tail p-values detect high-variance (over-dispersed) PCs
    pvals = var.cdf(Es)
    pvals = np.minimum(pvals, 1.0)

    # Apply FDR correction
    rejected, pvals_corrected, _, _ = multipletests(pvals, alpha=alpha, method='fdr_bh')

    return Es, rejected, pvals_corrected

def run_trajantula(adata, group, obsm = 'X_pca', uns_key = 'Trajantula', local_weights = True):
    
    Es_results = {}
    rejected_results = {}
    pvals_corrected_results = {}
    obsm_key = obsm
    
    anisotropy_score = {}
    gene_weight_dict = {}
    for group_name in np.unique(adata.obs[group]):
        
        # subset cluster
        x = adata[adata.obs[group] == group_name].obsm[obsm]
        
        #run test
        Es, rejected, pvals_corrected = test_anisotropy_fdr(x)
        
        #store test results
        Es_results[group_name] = Es
        rejected_results[group_name] = rejected
        pvals_corrected_results[group_name] = pvals_corrected

        #store anistropy score
        anisotropy_score[group_name] = np.sum(1 - Es[rejected]) if rejected.any() else 0

        #for this cell group, find the PC coefficients that best reconstruct each gene’s expression across the cells
        if local_weights==True:
            # # gxPC_sub = gxcell_sub @ cellxPC_sub @ (cellxPC^T_sub @ cellxPC_sub)^-1
            # mask = adata.obs[group] == group_name
            # gxcell_sub = adata.X.T[:,mask]
            # cellxPC_sub = adata[mask].obsm[obsm]
            # gxPC_sub = gxcell_sub @ cellxPC_sub #@ np.linalg.pinv(cellxPC_sub.T @ cellxPC_sub)
            # gene_weight_dict[group_name] = gxPC_sub

            mask = adata.obs[group] == group_name
            cellxgene_sub = adata[mask].X
            cellxPC_sub = adata[mask].obsm[obsm]
            PCxgene_sub = np.linalg.lstsq(cellxPC_sub, cellxgene_sub, rcond=None)[0]
            genexPC_sub = PCxgene_sub.T
            gene_weight_dict[group_name] = genexPC_sub
        elif local_weights == 'association': 
            mask = adata.obs[group] == group_name
            gxcell_sub = adata.X.T[:,mask]
            cellxPC_sub = adata[mask].obsm[obsm]
            gxPC_sub = gxcell_sub @ cellxPC_sub #@ np.linalg.pinv(cellxPC_sub.T @ cellxPC_sub)
            gene_weight_dict[group_name] = gxPC_sub
        else:
            #use global PC loadings as gene weights for this group (not specific to the subset of cells in this group)
            gene_weight_dict[group_name] =adata.varm['PCs']
            
    #store results in adata.uns
    adata.uns[uns_key] = {
        'Es': Es_results,
        'rejected': rejected_results,
        'pvals_corrected': pvals_corrected_results,
        'obsm_key': obsm_key,
        'group': group,
        'gene_weights': gene_weight_dict,
    }

    #map anisotropy score back to adata.obs
    adata.obs[f'anisotropy_score'] = adata.obs[group].map(anisotropy_score)


def plot_anisotropy_heatmap(adata, uns_key = 'Trajantula', binary = False, dim_prefix = 'dim '):

    obsm_key = adata.uns[uns_key]['obsm_key']
    if binary:
        results = adata.uns[uns_key]['rejected']
        cmap = "vlag"
        cbar = False
    else:
        results = adata.uns[uns_key]['Es']
        cmap = "Reds_r"
        cbar = True
    
    idx = [f"{dim_prefix}{i+1}" for i in range(adata.obsm[obsm_key].shape[1])]
    heatmap_df = pd.DataFrame(results, index=idx)

    # Plot the heatmap
    plt.figure(figsize=(12, 4))
    sns.heatmap(heatmap_df.T, cmap=cmap, cbar=cbar, linewidths=.5)
    plt.title("Anisotropy scores across cell types")
    plt.tight_layout()
    plt.show()

def top_n_results(adata, uns_key = 'Trajantula', n=5, dim_prefix = 'dim '):
    results = adata.uns[uns_key]
    metric_keys = [k for k, v in results.items() if isinstance(v, dict)]
    
    if not metric_keys:
        return pd.DataFrame(columns=["group", "dim"] )

    groups = list(results[metric_keys[0]].keys())
    rows = []
    
    for group in groups:
        ref = results[metric_keys[0]].get(group)
        if ref is None:
            continue
            
        n_dims = len(ref)
        
        for i in range(n_dims):
            row = {"group": group, "dim": f"{dim_prefix}{i+1}"}
            
            for key in metric_keys:
                values = results[key].get(group)
                row[key] = values[i] if values is not None else np.nan
                
            rows.append(row)

    df = pd.DataFrame(rows, columns=["group", "dim"] + metric_keys)
    

    df = df.sort_values("Es", ascending=True)
    df = df[df["rejected"] == True]
        
    if n == 'full':
        return df.reset_index(drop=True)
    return df.head(n).reset_index(drop=True)

def local_projection_coefficients(adata, embedding="X_umap", top_n=5, uns_key="Trajantula"):
    """Compute local linear coefficients for the top anisotropic dimensions in embedding space.
    This version uses the `group` key stored in `adata.uns['Trajantula']` to select the obs column.
    """
    top_dims = top_n_results(adata, n=top_n, uns_key=uns_key)
    
    if top_dims.empty:
        return top_dims
    
    if embedding not in adata.obsm:
        raise ValueError(f"`{embedding}` not found in `adata.obsm`.")
    if uns_key not in adata.uns:
        raise ValueError(f"`adata.uns['{uns_key}']` not found. Run `run_trajantula()` first.")
    
    traj = adata.uns[uns_key]
    obsm_key = traj.get("obsm_key")
    if not isinstance(obsm_key, str) or obsm_key not in adata.obsm:
        raise ValueError("Invalid/missing `adata.uns['Trajantula']['obsm_key']`.")
    
    # Use explicit group key stored in `uns` instead of inferring
    group_key = traj.get("group")
    if not isinstance(group_key, str) or group_key not in adata.obs:
        raise ValueError("Invalid/missing `adata.uns['Trajantula']['group']` (must be an `adata.obs` column name).")
    
    embed_coords = np.asarray(adata.obsm[embedding], dtype=float)[:, :2]
    scores = np.asarray(adata.obsm[obsm_key], dtype=float)
    labels = adata.obs[group_key].astype(str).to_numpy()
    coefficients = []
    
    for _, row in top_dims.iterrows():
        cell_type = str(row["group"])
        dim_name = str(row["dim"])
        dim_idx = int(dim_name.replace("dim", "").strip()) - 1 #top_n_results already adds 1 to the index for human-readable format, this converts back to 0-based index
        
        if dim_idx < 0 or dim_idx >= scores.shape[1]:
            coefficients.append({"coef_1": np.nan, "coef_2": np.nan})
            continue
        
        mask = labels == cell_type
        xy = embed_coords[mask]
        dim_scores = scores[mask, dim_idx]
        
        design_matrix = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(dim_scores))])
        coeffs = np.linalg.lstsq(design_matrix, dim_scores, rcond=None)[0] #design matrix = [x, y, intercept]; where x and y are the embedding coordinates. dim_scores = scores for the anisotropic dimension
        

        coefficients.append({"coef_1": coeffs[0], "coef_2": coeffs[1]})
    
    result = top_dims.copy()
    result = pd.concat([result, pd.DataFrame(coefficients)], axis=1)
    return result


def plot_local_anisotropy(adata, uns_key="Trajantula", embedding="X_umap", top_n = 5):
    traj = adata.uns.get(uns_key, {})
    group_key = traj.get("group")
    if group_key is None:
        raise ValueError(f"`adata.uns['{uns_key}']['group']` is missing.")

    coeffs = local_projection_coefficients(adata, embedding=embedding, top_n=top_n)
    emb = np.asarray(adata.obsm[embedding])[:, :2]
    labels = adata.obs[group_key].astype(str).to_numpy()
    groups = pd.unique(coeffs["group"].astype(str))
    colors = dict(zip(groups, sns.color_palette("tab20", n_colors=len(groups))))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(emb[:, 0], emb[:, 1], s=8, c="lightgray", alpha=0.6)

    for row in coeffs.itertuples(index=False):
        mask = labels == str(row.group)
        if not mask.any():
            continue
        center = emb[mask].mean(axis=0)
        vec = np.array([row.coef_1, row.coef_2], dtype=float)
        norm = np.linalg.norm(vec)
        if norm > 0:
            radius = np.quantile(np.linalg.norm(emb[mask] - center, axis=1), 0.9)
            vec *= 0.8 * radius / norm
        color = colors.get(str(row.group), "black")
        ax.quiver(center[0], center[1], vec[0], vec[1], angles="xy", scale_units="xy", scale=1, color=color)
        ax.text(center[0] + 1.2 * vec[0], center[1] + 1.2 * vec[1], str(row.dim), color=color, fontsize=9)

    for g, c in colors.items():
        ax.plot([], [], color=c, lw=2, label=g)
    ax.legend(title=group_key, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set(xlabel=f"{embedding} 1", ylabel=f"{embedding} 2", aspect="equal")
    plt.tight_layout()
    plt.show()

def plot_anisotropic_genes(adata, uns_key="Trajantula", top_n_dims=5, top_n_genes=20):
    top_dims = top_n_results(adata, uns_key=uns_key, n=top_n_dims)
    gene_weights = adata.uns[uns_key].get("gene_weights")
    if top_dims.empty or not gene_weights:
        return top_dims

    # Keep only rows that actually have stored gene weights.
    rows = [row for row in top_dims.itertuples(index=False) if str(row.group) in gene_weights]
    if not rows:
        raise ValueError("No matching gene weights found for the selected top dimensions.")

    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 5 * len(rows)), constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, row in zip(axes, rows):
        weights = np.asarray(gene_weights[str(row.group)])
        if weights.shape[0] != len(adata.var_names):
            weights = weights.T

        dim_idx = int(str(row.dim).split()[-1]) - 1
        values = weights[:, dim_idx]

        # Take the strongest positive and negative genes for this dimension.
        pos_idx = np.argsort(values)[-top_n_genes:]
        neg_idx = np.argsort(values)[:top_n_genes]
        idx = np.r_[neg_idx, pos_idx]
        idx = idx[np.argsort(values[idx])]

        genes = adata.var_names[idx].to_numpy()
        vals = values[idx]
        y = np.arange(len(idx))

        print(f"{row.group} / {row.dim}")
        print("  negative:", ", ".join(adata.var_names[neg_idx].astype(str)))
        print("  positive:", ", ".join(adata.var_names[pos_idx].astype(str)))

        ax.axvline(0, color="0.5", lw=1)
        for yi, gene, val in zip(y, genes, vals):
            color = "tab:blue" if val >= 0 else "tab:red"
            ax.hlines(yi, 0, val, color=color, lw=2)
            ax.plot(val, yi, "o", color=color, ms=4)
        ax.set_yticks(y)
        ax.set_yticklabels(genes, fontsize=8)
        ax.set_title(f"{row.group} - {row.dim}")
        ax.set_xlabel("gene weight")

    plt.show()
    
