import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sns
from statsmodels.stats.multitest import multipletests


def test_anisotropy(data, alpha=0.1):

    N = data.shape[0]
    m = data.shape[1]
    X = data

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

    # one-tailed FDR correction for high-variance PCs only. In this setup, high variance in PC k -> smaller Es[k]

    shape, theta = N * (m - 1) / 2, 2 / (N * (m - 1))
    var = sp.stats.gamma(shape, scale=theta)

    # Lower-tail p-values detect high-variance (over-dispersed) PCs
    pvals = var.cdf(Es)
    pvals = np.minimum(pvals, 1.0)

    # Apply FDR correction
    rejected, pvals_corrected, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")

    return Es, rejected, pvals_corrected


def run_trajantula(adata, group, obsm="X_pca", uns_key="Trajantula", local_weights=True):

    Es_results = {}
    rejected_results = {}
    pvals_corrected_results = {}
    obsm_key = obsm

    anisotropy_score = {}
    gene_weight_dict = {}

    if "pca" not in adata.uns or "variance" not in adata.uns["pca"]:
        raise ValueError("PCA results not found in `adata.uns['pca']`. Please run PCA before running Trajantula.")
    variance_exp = adata.uns["pca"]["variance"]

    for group_name in np.unique(adata.obs[group]):
        # subset cluster
        x = adata[adata.obs[group] == group_name].obsm[obsm]

        # run test
        Es, rejected, pvals_corrected = test_anisotropy(x)

        # store test results
        Es_results[group_name] = Es
        rejected_results[group_name] = rejected
        pvals_corrected_results[group_name] = pvals_corrected

        # store anisotropy score
        anisotropy_score[group_name] = np.sum(variance_exp[rejected] * np.maximum(1 - Es[rejected], 0))

        if local_weights:
            mask = (adata.obs[group] == group_name).to_numpy()
            gxcell_sub = adata.X.T[:, mask]
            cellxPC_sub = adata[mask].obsm[obsm]
            gxPC_sub = gxcell_sub @ cellxPC_sub

            # genes x PCs matrix of Pearson correlation coefficients (range: [-1, 1]) - Note: sparse-aware implementation
            n = mask.sum()
            Sc = cellxPC_sub - cellxPC_sub.mean(0, keepdims=True)  # center scores (dense, small)
            sigma_pc = Sc.std(0, ddof=1)  # (n_PCs,)

            mu_g = np.asarray(gxcell_sub.mean(axis=1)).ravel()  # per-gene mean (sparse-aware)
            var_g = (
                np.asarray(gxcell_sub.multiply(gxcell_sub).mean(axis=1)).ravel() - mu_g**2
            )  # per-gene variance (sparse-aware)
            sigma_g = np.sqrt(np.clip(var_g * n / (n - 1), 0, None))  # per-gene sd, ddof=1

            gxPC_sub = (gxcell_sub @ Sc) / (n - 1)  # covariance (score already centered, X need not be)
            gxPC_sub = gxPC_sub / (sigma_g[:, None] * sigma_pc[None, :] + 1e-8)  # -> Pearson r, genes x PCs

            # OPTIONAL: flag unreliable genes (too few expressing cells, or ~zero variance)
            n_expressed = np.asarray((gxcell_sub > 0).sum(axis=1)).ravel()  # cells expressing each gene
            valid = (n_expressed >= 10) & (sigma_g > 1e-8)  # <-- the floor/filter
            gxPC_sub[~valid, :] = 0

            gene_weight_dict[group_name] = gxPC_sub
        else:
            # use global PC loadings as gene weights for this group (not specific to the subset of cells in this group)
            gene_weight_dict[group_name] = adata.varm["PCs"]

    # map anisotropy score back to adata.obs
    adata.obs["anisotropy_score"] = adata.obs[group].map(anisotropy_score).astype(float)
    # store as a DataFrame in adata.uns for easier access
    anisotropy_df = pd.DataFrame(
        list(anisotropy_score.values()), index=list(anisotropy_score.keys()), columns=["anisotropy_score"]
    )

    # store results in adata.uns
    adata.uns[uns_key] = {
        "Es": Es_results,
        "rejected": rejected_results,
        "pvals_corrected": pvals_corrected_results,
        "obsm_key": obsm_key,
        "group": group,
        "gene_weights": gene_weight_dict,
        "anisotropy_score": anisotropy_df,
    }


def plot_anisotropy_heatmap(adata, uns_key="Trajantula", binary=False, dim_prefix="PC ", figsize=(12, 4)):

    obsm_key = adata.uns[uns_key]["obsm_key"]
    if binary:
        results = adata.uns[uns_key]["rejected"]
        cmap = "vlag"
        cbar = False
    else:
        results = adata.uns[uns_key]["Es"]
        cmap = "Reds_r"
        cbar = True

    idx = [f"{dim_prefix}{i + 1}" for i in range(adata.obsm[obsm_key].shape[1])]
    heatmap_df = pd.DataFrame(results, index=idx)

    # Plot the heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(heatmap_df.T, cmap=cmap, cbar=cbar, linewidths=0.5)
    plt.title("Anisotropy scores across cell types")
    plt.tight_layout()
    plt.show()


def top_n_results(
    adata, uns_key="Trajantula", n=5, dim_prefix="PC ", annotate=False, database="GO_Biological_Process_2026"
):

    if uns_key not in adata.uns:
        raise ValueError(f"`adata.uns['{uns_key}']` not found. Run `run_trajantula()` first.")

    results = adata.uns[uns_key]
    results_cols = ["Es", "rejected", "pvals_corrected"]

    groups = list(results["Es"].keys())
    rows = []

    for group in groups:
        ref = results["Es"].get(group)
        if ref is None:
            continue

        n_dims = len(ref)

        for i in range(n_dims):
            row = {"group": group, "dim": f"{dim_prefix}{i + 1}", "dim_index": i}

            for key in results_cols:
                values = results[key].get(group)
                row[key] = values[i] if values is not None else np.nan

            rows.append(row)

    df = pd.DataFrame(rows, columns=["group", "dim", "dim_index"] + results_cols)

    df = df.sort_values("Es", ascending=True)
    df = df[df["rejected"].eq(True)]  # not df[df["rejected"]]: groups without results have NaN

    if annotate:
        df = annotate_top_n_results(df, adata.uns[uns_key]["gene_weights"], adata.var.index, database=database)
    if n == "full":
        return df.reset_index(drop=True)
    return df.head(n).reset_index(drop=True)


def annotate_top_n_results(
    df,
    weight_dict,
    gene_id,
    database="GO_Biological_Process_2026",
    n_genes=100,
    gsea_min_size=3,
    gsea_max_size=100,
    seed=42,
    n_annotations=5,
):
    """Annotate the top n results from the Trajantula analysis using gseapy. Returns a DataFrame with the top annotations for each group and dimension.

    df: DataFrame containing the top n results from the Trajantula analysis, output of tnt.top_n_results()
    weight_dict: -per group dictionary of gene weights, usually output of adata.uns['Trajantula']['gene_weights']
    gene_id: index of the gene list (fetched from adata.var.index)
    database: gene set database to use. please see `gseapy.get_library_name()` for available databases. Default is 'GO_Biological_Process_2026'.
    n_genes: number of top genes to consider for GSEA
    gsea_min_size: minimum size of gene sets to consider in gseapy.prerank()
    gsea_max_size: maximum size of gene sets to consider in gseapy.prerank()
    seed: random seed for reproducibility
    n_annotations: number of top annotations to return
    """
    from contextlib import redirect_stderr
    from io import StringIO

    import gseapy

    # initialize columns
    df["positive_gsea"] = None
    df["negative_gsea"] = None
    results_pos = []
    results_neg = []

    # GSEApy accept only upper case gene names
    gene_id = gene_id.str.upper()

    for _, row in df.iterrows():
        group = row["group"]
        dim_idx = row["dim_index"]
        weights = weight_dict[group][:, dim_idx]
        weights_array = pd.Series(weights, index=gene_id)

        pos_rnk = weights_array.sort_values(ascending=False).head(n_genes)
        pos_rnk = pos_rnk[pos_rnk > 0]

        neg_rnk = (-weights_array).sort_values(ascending=False).head(n_genes)  # reverse sign for negative weights
        neg_rnk = neg_rnk[neg_rnk > 0]

        with redirect_stderr(StringIO()):
            try:
                pos_res = gseapy.prerank(
                    rnk=pos_rnk,
                    gene_sets=database,
                    min_size=gsea_min_size,
                    max_size=gsea_max_size,
                    seed=seed,
                    sample_norm_method=None,
                )
                pos_res = pos_res.res2d["Term"].head(n_annotations).to_list()
            except Exception:
                pos_res = pos_rnk.head(n_annotations).index.tolist()  # if no results, return top n_annotations genes

            results_pos.append(pos_res)

            try:
                neg_res = gseapy.prerank(
                    rnk=neg_rnk,
                    gene_sets=database,
                    min_size=gsea_min_size,
                    max_size=gsea_max_size,
                    seed=seed,
                    sample_norm_method=None,
                )
                neg_res = neg_res.res2d["Term"].head(n_annotations).to_list()
            except Exception:
                neg_res = neg_rnk.head(n_annotations).index.tolist()

            results_neg.append(neg_res)

    df["positive_gsea"] = results_pos
    df["negative_gsea"] = results_neg
    return df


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

    for ax, row in zip(axes, rows, strict=False):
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
        for yi, val in zip(y, vals, strict=True):
            color = "tab:blue" if val >= 0 else "tab:red"
            ax.hlines(yi, 0, val, color=color, lw=2)
            ax.plot(val, yi, "o", color=color, ms=4)
        ax.set_yticks(y)
        ax.set_yticklabels(genes, fontsize=8)
        ax.set_title(f"{row.group} - {row.dim}")
        ax.set_xlabel("gene weight")

    plt.show()
