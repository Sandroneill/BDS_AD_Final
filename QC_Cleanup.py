"""Phase 2: QC and cleanup of the GSE125583 fusiform gyrus bulk RNA-seq counts.

Steps (project outline, Phase 2):
  1. Filter low-count genes.
  2. Flag outlier samples by library size, PCA and hierarchical clustering (sample connectivity),
     plus a reported-vs-expressed sex check. Every exclusion and its reason goes to exclusions.csv.
  3. Assess batch. GSE125583 is a single study, so the batch proxies are "subject also sequenced
     in GSE95587" and sequencing depth. These become model covariates in Phase 3; counts are NOT corrected.
  4. Check confounders: age, sex, Braak stage, library size, mitochondrial read fraction and
     cell-type composition (marker-gene scores). PMI and RIN are not available for GSE125583 and
     are not used.

Inputs:  results/phase1/{metadata.csv, counts_raw.tsv.gz, gene_annotation.tsv}  (from DataPreprocessing.py)
Outputs: results/phase2/
    counts_filtered.tsv.gz    RAW counts, kept genes x kept samples (input for Phase 3 DE)
    sample_qc.csv             metadata + QC metrics + outlier flags + cell-type scores + PCs, all samples
    exclusions.csv            every excluded sample and why
    group_comparisons.csv     AD vs Control comparison of each potential confounder
    pc_covariate_r2.csv       variance of each top PC explained by each covariate (R^2)
    qc_summary.txt            key numbers from this run
    figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

import plot_style as ps

DATA_DIR = Path(__file__).resolve().parent
IN_DIR = DATA_DIR / "results" / "phase1"
OUT_DIR = DATA_DIR / "results" / "phase2"
FIG_DIR = OUT_DIR / "figures"

# ---- Parameters (change here; every threshold used below is defined in this block) ----
MIN_CPM = 1.0            # a gene is "expressed" in a sample at >= 1 count per million
# A gene is kept if expressed in at least as many samples as the smaller group (Controls), edgeR-style.
N_TOP_VAR_GENES = 500    # most variable genes used for PCA
N_PCS = 10
LIBSIZE_MAD_CUTOFF = 3   # flag LOW library size: robust z of log10 reads below -this (deep libraries are not a defect)
PCA_Z_CUTOFF = 3         # flag |robust z| on PC1 or PC2 above this
CONNECTIVITY_Z_CUTOFF = -3  # flag standardized sample connectivity below this (Oldham et al. 2012)
MIN_FLAGS_TO_EXCLUDE = 2    # exclude a sample flagged by >= this many of: library size, PCA, connectivity
# Sex check: estimate the share of opposite-sex signal in each sample, e.g. for a reported male
# 2^(XIST - median XIST of reported females). Samples at or above this are excluded on their own:
# a swapped sample sits near 100%, a mixed/contaminated one in between. Typical background is < 1%.
OPPOSITE_SEX_FRACTION_CUTOFF = 0.05
SEED = 0

Y_GENES = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "USP9Y", "ZFY"]
# Canonical cell-type markers for bulk-brain deconvolution-style scoring.
CELL_MARKERS = {
    "Neuron": ["SNAP25", "SYT1", "STMN2", "RBFOX3", "GAD1", "SLC17A7"],
    "Astrocyte": ["GFAP", "AQP4", "SLC1A2", "ALDH1L1"],
    "Microglia": ["P2RY12", "CX3CR1", "CSF1R", "C1QB"],
    "Oligodendrocyte": ["MBP", "MOG", "PLP1", "MOBP"],
    "OPC": ["PDGFRA", "CSPG4", "VCAN"],
    "Endothelial": ["CLDN5", "FLT1", "VWF"],
}


# ---------------------------------------------------------------- helpers
def robust_z(x):
    """(x - median) / (1.4826 * MAD): a z-score that outliers themselves cannot inflate."""
    x = np.asarray(x, dtype=float)
    mad = np.median(np.abs(x - np.median(x)))
    return (x - np.median(x)) / (1.4826 * mad)


def log_cpm(counts, lib_size):
    """log2 counts per million with a small prior count (limma-voom style)."""
    return np.log2((counts + 0.5) / (lib_size + 1.0) * 1e6)


def expressed_gene_mask(counts, lib_size, min_samples):
    cpm = counts / lib_size * 1e6
    return (cpm >= MIN_CPM).sum(axis=1) >= min_samples


def run_pca(logcpm, n_top=N_TOP_VAR_GENES, n_pcs=N_PCS):
    """PCA of samples on the most variable genes (genes centered). Returns (scores df, % variance)."""
    top = logcpm.var(axis=1).nlargest(n_top).index
    pca = PCA(n_components=n_pcs, random_state=SEED)
    scores = pca.fit_transform(logcpm.loc[top].T.values)
    cols = [f"PC{i + 1}" for i in range(n_pcs)]
    return pd.DataFrame(scores, index=logcpm.columns, columns=cols), pca.explained_variance_ratio_ * 100


def r_squared(y, x):
    """R^2 of y regressed on covariate x (numeric -> linear, categorical -> one-hot). NaNs dropped."""
    ok = ~(pd.isna(x) | pd.isna(y))
    y, x = np.asarray(y[ok], float), x[ok]
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > 2:
        X = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    else:
        X = pd.get_dummies(x.astype(str), drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(X)), X.values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid.var() / y.var()


def symbols_to_ids(annot, symbols):
    lookup = annot.reset_index().drop_duplicates("Symbol").set_index("Symbol")["GeneID"]
    return {s: lookup[s] for s in symbols if s in lookup.index}


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def legend_handles(colors, labels=None):
    return [plt.Line2D([], [], marker="o", ls="", ms=7, color=c, label=(labels or {}).get(k, k))
            for k, c in colors.items()]


def label_points(ax, x, y, names):
    for xi, yi, n in zip(x, y, names):
        ax.annotate(n, (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=7, color=ps.INK)


# ---------------------------------------------------------------- steps
def sex_check(counts, lib_size, annot, meta):
    """Compare reported sex with XIST (female) and mean chrY-gene (male) expression.

    opposite_sex_fraction: for a reported male, XIST relative to the median reported female;
    for a reported female, chrY score relative to the median reported male (both on the linear scale).
    """
    ids = symbols_to_ids(annot, ["XIST"] + Y_GENES)
    lc = log_cpm(counts.loc[list(ids.values())], lib_size)
    lc.index = list(ids.keys())
    xist = lc.loc["XIST"]
    y_score = lc.loc[[g for g in Y_GENES if g in lc.index]].mean()
    is_m = meta["sex"] == "M"
    frac = np.where(is_m, 2 ** (xist - xist[~is_m].median()), 2 ** (y_score - y_score[is_m].median()))
    out = pd.DataFrame({"XIST_logCPM": xist, "chrY_logCPM": y_score,
                        "inferred_sex": np.where(y_score > xist, "M", "F"), "opposite_sex_fraction": frac})
    out["sex_mismatch"] = out["opposite_sex_fraction"] >= OPPOSITE_SEX_FRACTION_CUTOFF
    return out


def celltype_scores(logcpm, annot):
    """Per cell type: mean of the z-scored logCPM of its markers (markers that passed the gene filter)."""
    z = logcpm.sub(logcpm.mean(axis=1), axis=0).div(logcpm.std(axis=1), axis=0)
    scores, used = {}, {}
    for ct, genes in CELL_MARKERS.items():
        ids = symbols_to_ids(annot, genes)
        ids = {s: g for s, g in ids.items() if g in z.index}
        used[ct] = list(ids)
        scores[f"score_{ct}"] = z.loc[list(ids.values())].mean()
    return pd.DataFrame(scores), used


def compare_groups(qc, covariates):
    """AD vs Control for each covariate: Mann-Whitney U (numeric) or chi-square (categorical)."""
    rows = []
    ad, ctl = qc[qc["group"] == "AD"], qc[qc["group"] == "Control"]
    for name, kind in covariates.items():
        if kind == "numeric":
            a, c = ad[name].dropna(), ctl[name].dropna()
            p = stats.mannwhitneyu(a, c).pvalue
            rows.append(dict(covariate=name, test="Mann-Whitney U",
                             control=f"median {c.median():.3g} (IQR {c.quantile(.25):.3g}-{c.quantile(.75):.3g})",
                             AD=f"median {a.median():.3g} (IQR {a.quantile(.25):.3g}-{a.quantile(.75):.3g})",
                             p_value=p))
        else:
            tab = pd.crosstab(qc[name], qc["group"])
            p = stats.chi2_contingency(tab).pvalue
            fmt = lambda col: ", ".join(f"{k}: {v}" for k, v in tab[col].items())
            rows.append(dict(covariate=name, test="Chi-square", control=fmt("Control"), AD=fmt("AD"), p_value=p))
    df = pd.DataFrame(rows)
    df["q_value_BH"] = multipletests(df["p_value"], method="fdr_bh")[1]
    return df


# ---------------------------------------------------------------- figures
def fig_library_size(qc):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    rng = np.random.default_rng(SEED)
    for i, g in enumerate(["Control", "AD"]):
        d = qc[qc["group"] == g]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d["lib_size"] / 1e6, s=14,
                   color=ps.GROUP_COLORS[g], alpha=0.8, linewidths=0)
    med, mad = np.median(np.log10(qc["lib_size"])), stats.median_abs_deviation(np.log10(qc["lib_size"]))
    ax.axhline(10 ** (med - LIBSIZE_MAD_CUTOFF * 1.4826 * mad) / 1e6, color=ps.INK_MUTED, ls="--", lw=1)
    flagged = qc[qc["flag_libsize"]]
    ax.scatter([0 if g == "Control" else 1 for g in flagged["group"]], flagged["lib_size"] / 1e6,
               s=60, facecolors="none", edgecolors=ps.HIGHLIGHT, lw=1.2)
    ax.set_yscale("log")
    ax.set_xticks([0, 1], [f"Control (n={sum(qc.group == 'Control')})", f"AD (n={sum(qc.group == 'AD')})"])
    ax.set_ylabel("Library size (million reads, log scale)")
    ax.set_title(f"Library size per sample: {len(flagged)} low (circled, below dashed line = "
                 f"-{LIBSIZE_MAD_CUTOFF} robust SD)", fontsize=9)
    save(fig, "01_library_size.png")


def fig_sex_check(sex, meta):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    for s, c in ps.SEX_COLORS.items():
        d = sex[meta["sex"] == s]
        ax.scatter(d["XIST_logCPM"], d["chrY_logCPM"], s=16, color=c, alpha=0.8, linewidths=0)
    lim = [min(sex.min(numeric_only=True)), max(sex.max(numeric_only=True))]
    ax.plot(lim, lim, color=ps.INK_MUTED, ls="--", lw=1)
    mm = sex[sex["sex_mismatch"]]
    ax.scatter(mm["XIST_logCPM"], mm["chrY_logCPM"], s=70, facecolors="none", edgecolors=ps.HIGHLIGHT, lw=1.2)
    label_points(ax, mm["XIST_logCPM"], mm["chrY_logCPM"], mm.index)
    ax.legend(handles=legend_handles(ps.SEX_COLORS, {"F": "Reported female", "M": "Reported male"}), loc="upper right")
    ax.set_xlabel("XIST (log2 CPM)")
    ax.set_ylabel("Mean chrY genes (log2 CPM)")
    ax.set_title(f"Sex check: {len(mm)} sample(s) with >= {OPPOSITE_SEX_FRACTION_CUTOFF:.0%} opposite-sex signal")
    save(fig, "02_sex_check.png")


def fig_pca_outliers(pcs, var, qc):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    for g, c in ps.GROUP_COLORS.items():
        d = pcs[qc["group"] == g]
        ax.scatter(d["PC1"], d["PC2"], s=16, color=c, alpha=0.8, linewidths=0)
    fl = qc["flag_pca"]
    ax.scatter(pcs.loc[fl, "PC1"], pcs.loc[fl, "PC2"], s=70, facecolors="none", edgecolors=ps.HIGHLIGHT, lw=1.2)
    label_points(ax, pcs.loc[fl, "PC1"], pcs.loc[fl, "PC2"], pcs.index[fl])
    ax.legend(handles=legend_handles(ps.GROUP_COLORS), loc="best")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title(f"PCA, all samples: {fl.sum()} flagged (|robust z| > {PCA_Z_CUTOFF})")
    save(fig, "03_pca_outliers.png")


def fig_dendrogram(link, qc):
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(ps.DOUBLE_COL[0], 4.5), height_ratios=[12, 1], sharex=True)
    with plt.rc_context({"lines.linewidth": 0.6}):
        dn = hierarchy.dendrogram(link, ax=ax, no_labels=True, color_threshold=0, above_threshold_color=ps.INK_SECONDARY)
    ax.grid(False)
    ax.set_ylabel("1 - Pearson r")
    order = qc.index[dn["leaves"]]
    xs = 5 + 10 * np.arange(len(order))  # scipy places leaves at 5, 15, 25, ...
    bar.bar(xs, 1, width=10, color=[ps.GROUP_COLORS[g] for g in qc.loc[order, "group"]], linewidth=0)
    bar.set_yticks([])
    bar.grid(False)
    bar.spines[:].set_visible(False)
    fl = qc.loc[order, "flag_connectivity"].values
    for x in xs[fl]:
        ax.axvline(x, color=ps.HIGHLIGHT, lw=0.8, ls=":")
    ax.legend(handles=legend_handles(ps.GROUP_COLORS), loc="upper right")
    ax.set_title(f"Hierarchical clustering (average linkage); dotted lines = {fl.sum()} low-connectivity sample(s)")
    save(fig, "04_dendrogram.png")


def fig_correlation_heatmap(corr, link, qc):
    colors = qc["group"].map(ps.GROUP_COLORS).astype(str).rename("Group")
    g = sns.clustermap(corr, row_linkage=link, col_linkage=link, cmap=ps.SEQUENTIAL_CMAP,
                       row_colors=colors, col_colors=colors, xticklabels=False, yticklabels=False,
                       figsize=(7, 7), cbar_kws={"label": "Pearson r"}, dendrogram_ratio=0.12)
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.figure.suptitle("Sample-sample correlation (log2 CPM, expressed genes)", y=1.01, fontweight="bold")
    g.ax_col_dendrogram.legend(handles=legend_handles(ps.GROUP_COLORS), loc="upper left", ncol=2,
                               bbox_to_anchor=(1.0, 1.0))
    g.savefig(FIG_DIR / "05_sample_correlation.png")
    plt.close(g.figure)


def fig_pca_covariates(pcs, var, qc):
    panels = [("group", "Diagnosis", ps.GROUP_COLORS, None),
              ("sex", "Sex", ps.SEX_COLORS, {"F": "Female", "M": "Male"}),
              ("in_GSE95587", "Batch proxy: GSE95587 overlap", ps.COHORT_COLORS, ps.COHORT_LABELS),
              ("log10_lib_size", "Library size (log10 reads)", None, None),
              ("age", "Age at death", None, None),
              ("score_Neuron", "Neuronal marker score", None, None)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (col, title, cmap, labels) in zip(axes.flat, panels):
        if cmap:
            for k, c in cmap.items():
                d = pcs[qc[col] == k]
                ax.scatter(d["PC1"], d["PC2"], s=12, color=c, alpha=0.8, linewidths=0)
            ax.legend(handles=legend_handles(cmap, labels), loc="best", fontsize=7)
        else:
            sc = ax.scatter(pcs["PC1"], pcs["PC2"], c=qc[col], s=12, cmap=ps.SEQUENTIAL_CMAP, linewidths=0)
            fig.colorbar(sc, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    fig.suptitle("PCA of retained samples, colored by candidate covariates", fontweight="bold")
    fig.tight_layout()
    save(fig, "06_pca_covariates.png")


def fig_pc_r2(r2, var):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(r2, ax=ax, cmap=ps.SEQUENTIAL_CMAP, vmin=0, vmax=max(0.5, r2.values.max()), annot=True,
                fmt=".2f", annot_kws={"fontsize": 7}, cbar_kws={"label": "R²"}, linewidths=1, linecolor=ps.SURFACE)
    ax.set_xticklabels([f"{c}\n{v:.1f}%" for c, v in zip(r2.columns, var)], rotation=0)
    ax.grid(False)
    ax.set_title("Variance of each PC explained by each covariate (retained samples)")
    save(fig, "07_pc_covariate_r2.png")


def fig_box_by_group(qc, cols, titles, name, suptitle, comparisons):
    ncol = 3
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.4 * nrow))
    rng = np.random.default_rng(SEED)
    for ax, col, title in zip(axes.flat, cols, titles):
        data = [qc.loc[qc.group == g, col].dropna() for g in ["Control", "AD"]]
        ax.boxplot(data, positions=[0, 1], widths=0.5, showfliers=False,
                   medianprops=dict(color=ps.INK, lw=1.5), boxprops=dict(color=ps.INK_MUTED),
                   whiskerprops=dict(color=ps.INK_MUTED), capprops=dict(color=ps.INK_MUTED))
        for i, (g, d) in enumerate(zip(["Control", "AD"], data)):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=8, color=ps.GROUP_COLORS[g], alpha=0.6, linewidths=0)
        q = comparisons.set_index("covariate").loc[col, "q_value_BH"]
        ax.set_title(f"{title}\nAD vs Control q = {q:.2g}")
        ax.set_xticks([0, 1], ["Control", "AD"])
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(suptitle, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_categorical_by_group(qc):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, title, order in [(axes[0], "sex", "Sex", ["F", "M"]),
                                  (axes[1], "in_GSE95587", "Also in GSE95587", [False, True]),
                                  (axes[2], "braak", "Braak stage", ["I", "II", "III", "IV", "V", "VI"])]:
        tab = pd.crosstab(qc[col], qc["group"]).reindex(order).fillna(0)
        frac = tab / tab.sum()
        x = np.arange(len(order))
        for j, g in enumerate(["Control", "AD"]):
            ax.bar(x + (j - 0.5) * 0.38, frac[g], width=0.36, color=ps.GROUP_COLORS[g], label=g)
        ax.set_xticks(x, [{False: "No", True: "Yes"}.get(o, str(o)) for o in order])
        ax.set_ylabel("Fraction of group")
        ax.set_title(title)
    fig.suptitle("Categorical covariates by diagnosis (retained samples)", fontweight="bold")
    fig.tight_layout()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in ps.GROUP_COLORS.items()],
               loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    save(fig, "10_categorical_by_group.png")


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()
    log = []

    def note(msg):
        print(msg)
        log.append(msg)

    meta = pd.read_csv(IN_DIR / "metadata.csv", index_col="sample")
    counts = pd.read_csv(IN_DIR / "counts_raw.tsv.gz", sep="\t", index_col="GeneID")[meta.index]
    annot = pd.read_csv(IN_DIR / "gene_annotation.tsv", sep="\t", index_col="GeneID", dtype={"EnsemblGeneID": str})
    note(f"Loaded {counts.shape[1]} samples x {counts.shape[0]} genes; groups {meta['group'].value_counts().to_dict()}")

    # ---- per-sample metrics
    lib_size = counts.sum(axis=0)
    qc = meta.copy()
    qc["lib_size"] = lib_size
    qc["log10_lib_size"] = np.log10(lib_size)
    qc["n_genes_detected"] = (counts > 0).sum(axis=0)
    mt_ids = annot.index[annot["chromosome"] == "MT"]
    qc["pct_mito"] = counts.loc[counts.index.intersection(mt_ids)].sum(axis=0) / lib_size * 100

    # ---- step 1 (preliminary): gene filter on all samples, used for outlier detection
    min_samples = int(meta["group"].value_counts().min())
    keep = expressed_gene_mask(counts, lib_size, min_samples)
    logcpm_all = log_cpm(counts[keep], lib_size)
    note(f"Preliminary gene filter (CPM >= {MIN_CPM} in >= {min_samples} samples): {keep.sum()} genes kept")

    # ---- step 2: outliers
    qc["libsize_robust_z"] = robust_z(qc["log10_lib_size"])
    qc["flag_libsize"] = qc["libsize_robust_z"] < -LIBSIZE_MAD_CUTOFF

    pcs_all, var_all = run_pca(logcpm_all)
    qc["PC1_robust_z_all"] = robust_z(pcs_all["PC1"])
    qc["PC2_robust_z_all"] = robust_z(pcs_all["PC2"])
    qc["flag_pca"] = (qc[["PC1_robust_z_all", "PC2_robust_z_all"]].abs() > PCA_Z_CUTOFF).any(axis=1)

    corr = np.corrcoef(logcpm_all.T.values)
    corr_df = pd.DataFrame(corr, index=qc.index, columns=qc.index)
    adjacency = ((1 + corr) / 2) ** 2
    np.fill_diagonal(adjacency, 0)
    k = adjacency.sum(axis=1)
    qc["connectivity_z"] = (k - k.mean()) / k.std()
    qc["flag_connectivity"] = qc["connectivity_z"] < CONNECTIVITY_Z_CUTOFF
    link = hierarchy.linkage(squareform(1 - corr, checks=False), method="average")

    sex = sex_check(counts, lib_size, annot, meta)
    qc = qc.join(sex)

    qc["n_outlier_flags"] = qc[["flag_libsize", "flag_pca", "flag_connectivity"]].sum(axis=1)
    reasons = []
    for s, r in qc.iterrows():
        why = []
        if r["sex_mismatch"]:
            marker = "XIST" if r["sex"] == "M" else "chrY genes"
            other = "female" if r["sex"] == "M" else "male"
            # a true swap shows the opposite sex's marker at about its full level (~100%)
            kind = "likely sex mislabel/swap" if r["opposite_sex_fraction"] >= 0.5 else "possible mixed/contaminated sample"
            why.append(f"reported {r['sex']} but {marker} at {r['opposite_sex_fraction']:.0%} of typical {other} level ({kind})")
        if r["n_outlier_flags"] >= MIN_FLAGS_TO_EXCLUDE:
            parts = []
            if r["flag_libsize"]:
                parts.append(f"library size robust z = {r['libsize_robust_z']:.1f}")
            if r["flag_pca"]:
                parts.append(f"PCA robust z PC1 = {r['PC1_robust_z_all']:.1f}, PC2 = {r['PC2_robust_z_all']:.1f}")
            if r["flag_connectivity"]:
                parts.append(f"connectivity z = {r['connectivity_z']:.1f}")
            why.append("outlier on " + "; ".join(parts))
        reasons.append("; ".join(why))
    qc["exclusion_reason"] = reasons
    qc["excluded"] = qc["exclusion_reason"] != ""

    note(f"Flags: library size {qc.flag_libsize.sum()}, PCA {qc.flag_pca.sum()}, "
         f"connectivity {qc.flag_connectivity.sum()}, sex mismatch {qc.sex_mismatch.sum()}")
    single = qc[(qc["n_outlier_flags"] == 1) & ~qc["excluded"]]
    note(f"Flagged by only one outlier method (kept, listed for review): {list(single.index) or 'none'}")
    exclusions = qc.loc[qc["excluded"], ["case_id", "group", "sex", "age", "lib_size", "exclusion_reason"]]
    exclusions.to_csv(OUT_DIR / "exclusions.csv", index_label="sample")
    note(f"Excluded {len(exclusions)} sample(s): {exclusions['exclusion_reason'].to_dict() or 'none'}")

    fig_library_size(qc)
    fig_sex_check(sex, meta)
    fig_pca_outliers(pcs_all, var_all, qc)
    fig_dendrogram(link, qc)
    fig_correlation_heatmap(corr_df, link, qc)

    # ---- step 1 (final): re-filter genes on the retained samples
    kept = qc.index[~qc["excluded"]]
    qk = qc.loc[kept].copy()
    counts_k, lib_k = counts[kept], lib_size[kept]
    min_samples = int(qk["group"].value_counts().min())
    keep = expressed_gene_mask(counts_k, lib_k, min_samples)
    counts_filtered = counts_k[keep]
    counts_filtered.to_csv(OUT_DIR / "counts_filtered.tsv.gz", sep="\t")
    gene_types = annot.loc[counts_filtered.index, "GeneType"].value_counts().to_dict()
    note(f"Final: {len(kept)} samples {qk['group'].value_counts().to_dict()}; "
         f"{keep.sum()} of {len(keep)} genes kept (CPM >= {MIN_CPM} in >= {min_samples} samples); "
         f"gene types {gene_types}")
    logcpm = log_cpm(counts_filtered, lib_k)

    # ---- step 4: cell-type composition scores
    scores, used = celltype_scores(logcpm, annot)
    qk = qk.join(scores)
    for ct, genes in used.items():
        missing = sorted(set(CELL_MARKERS[ct]) - set(genes))
        note(f"Cell-type markers {ct}: used {genes}" + (f"; not expressed/filtered out: {missing}" if missing else ""))

    # ---- step 3: batch and confounder structure on retained samples
    pcs, var = run_pca(logcpm)
    qk = qk.join(pcs)
    covars = ["group", "age", "sex", "braak_stage", "in_GSE95587", "log10_lib_size", "n_genes_detected",
              "pct_mito"] + list(scores.columns)
    r2 = pd.DataFrame({pc: [r_squared(qk[pc], qk[c]) for c in covars] for pc in pcs.columns}, index=covars)
    r2.to_csv(OUT_DIR / "pc_covariate_r2.csv")
    note("Top covariate per PC (R²): " + "; ".join(
        f"{pc} ({v:.1f}%): {r2[pc].idxmax()} {r2[pc].max():.2f}" for pc, v in zip(pcs.columns[:5], var[:5])))

    numeric = ["age", "log10_lib_size", "n_genes_detected", "pct_mito"] + list(scores.columns)
    comparisons = compare_groups(qk, {**{c: "numeric" for c in numeric}, "sex": "categorical",
                                      "in_GSE95587": "categorical"})
    comparisons.to_csv(OUT_DIR / "group_comparisons.csv", index=False)
    note("AD vs Control (BH q): " + "; ".join(f"{r.covariate} {r.q_value_BH:.2g}" for r in comparisons.itertuples()))
    note("Braak stage by group:\n" + pd.crosstab(qk["braak"], qk["group"]).to_string())

    fig_pca_covariates(pcs, var, qk)
    fig_pc_r2(r2, var)
    fig_box_by_group(qk, ["age", "log10_lib_size", "pct_mito"], ["Age at death", "Library size (log10 reads)",
                     "Mitochondrial reads (%)"], "08_numeric_covariates_by_group.png",
                     "Numeric covariates by diagnosis (retained samples)", comparisons)
    fig_box_by_group(qk, list(scores.columns), [c.replace("score_", "") + " score" for c in scores.columns],
                     "09_celltype_scores_by_group.png",
                     "Cell-type marker scores (mean z-scored log2 CPM of markers)", comparisons)
    fig_categorical_by_group(qk)

    # ---- save per-sample table (all samples; PCs and scores only for retained ones)
    qc.join(qk[list(scores.columns) + list(pcs.columns)]).to_csv(OUT_DIR / "sample_qc.csv", index_label="sample")
    (OUT_DIR / "qc_summary.txt").write_text("\n".join(log) + "\n")
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
