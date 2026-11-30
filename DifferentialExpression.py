"""Phase 3: expression-based sample QC, then differential expression (AD vs Control) with PyDESeq2.

Part A - sample outlier checks on DESeq2-normalized data, BEFORE the DE model is fit
(samples are those kept by Phase 2's library-size QC):
    1. Sex check: XIST (female) vs mean chrY-gene (male) expression, log2 of DESeq2 size-factor-
       normalized counts. A sample with >= OPPOSITE_SEX_FRACTION_CUTOFF of the opposite sex's signal
       is excluded on its own (sex swap or mixed/contaminated sample).
    2. PCA outliers: blind VST (design-free variance-stabilizing transform), top variable genes;
       a sample with |robust z| > PCA_Z_CUTOFF on PC1 or PC2 is excluded.
    Hierarchical clustering of the blind VST (dendrogram, sample correlation heatmap) is shown as a
    visual check only; it does not flag or exclude samples.

Part B - differential expression on the remaining samples. DESeq2 models RAW counts (negative
binomial GLM with its own size-factor normalization). One model, AD vs Control (reference):
    base        ~ age + sex + cohort + group
"age" and "sex" are the Phase 2 confounder candidates; "cohort" = subject also sequenced in
GSE95587 (within-study batch proxy). Age is z-scored.
Cell-type composition (e.g. neuronal loss) is not adjusted for (team decision); state it as a limitation.
Note: genes were filtered in Phase 2 on the samples kept there; they are not refiltered here.

Part C - descriptive PCA on the model's VST: PCs explaining > MIN_PC_VARIANCE_PCT of the
variance, colored by diagnosis, confounders (age, sex) and batch proxies (GSE95587 overlap,
library size), with the R^2 of each covariate on each PC.

Inputs:
    results/phase2/{counts_filtered.tsv.gz, sample_qc.csv}
    results/phase1/gene_annotation.tsv
    gene_sets/metabolic_gene_sets.tsv  (built by GeneSets.py if missing)
Outputs (results/phase3/):
    sample_qc.csv                    Phase 2 sample table + Phase 3 QC metrics/flags; `excluded` = final status
    exclusions.csv                   samples excluded in Phase 3 and why
    de_<model>_all_genes.csv         full transcriptome results
    de_<model>_metabolic_genes.csv   genes in any metabolic gene set
    vst_counts.tsv.gz                variance-stabilized expression (base design), for Phase 4 per-sample scoring
    pca_scores.csv                   PC scores per sample (VST, kept PCs)
    pc_covariate_r2.csv              R^2 of each covariate on each kept PC
    de_summary.csv, de_summary.txt
    figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

import GeneSets
import plot_style as ps
from QC_Cleanup import robust_z

DATA_DIR = Path(__file__).resolve().parent
P1_DIR = DATA_DIR / "results" / "phase1"
P2_DIR = DATA_DIR / "results" / "phase2"
OUT_DIR = DATA_DIR / "results" / "phase3"
FIG_DIR = OUT_DIR / "figures"

# ---- Sample QC parameters ----
N_TOP_VAR_GENES = 500       # most variable genes used for PCA
MIN_PC_VARIANCE_PCT = 5     # descriptive PCA keeps PCs explaining more than this % of variance
PCA_Z_CUTOFF = 3           # exclude |robust z| on PC1 or PC2 above this
# Sex check: share of opposite-sex signal, e.g. for a reported male 2^(XIST - median XIST of reported
# females). A swapped sample sits near 100%, a mixed/contaminated one in between; background is < 1%.
OPPOSITE_SEX_FRACTION_CUTOFF = 0.05
Y_GENES = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "USP9Y", "ZFY"]
SEED = 0

# ---- DE parameters ----
ALPHA = 0.05   # FDR (Benjamini-Hochberg adjusted p) cutoff
N_CPUS = 8
MODELS = {
    "base": "~ age_z + sex + cohort + group",
}
CONTRAST = ["group", "AD", "Control"]
SHRINK_COEFF = "group[T.AD]"
SET_COLORS = {"MitoCarta3.0": "#1baf7a", "KEGG_OXPHOS": "#6250d6", "KEGG_Glycolysis": "#e87ba4"}
# Covariates checked against the PCs: diagnosis, confounders (age, sex), batch proxies
PCA_COVARIATES = ["group", "age", "sex", "in_GSE95587", "log10_lib_size"]
N_VOLCANO_LABELS = 5   # most significant up- and down-regulated genes labeled on the volcano plot


# ---------------------------------------------------------------- helpers
def zscore(x):
    return (x - x.mean()) / x.std()


def to_anndata_counts(counts):
    """genes x samples -> samples x genes with string gene names (what PyDESeq2/AnnData expect)."""
    counts_t = counts.T
    counts_t.columns = counts_t.columns.astype(str)
    return counts_t


def run_pca(expr, n_pcs=None, n_top=N_TOP_VAR_GENES):
    """PCA of samples on the most variable genes (genes centered). Returns (scores df, % variance).

    n_pcs given: the first n_pcs PCs. n_pcs=None: the PCs explaining > MIN_PC_VARIANCE_PCT of the
    variance (always at least PC1 and PC2, which the scatter plots use).
    """
    top = expr.var(axis=1).nlargest(n_top).index
    pca = PCA(random_state=SEED)
    scores = pca.fit_transform(expr.loc[top].T.values)
    var = pca.explained_variance_ratio_ * 100
    n_keep = n_pcs if n_pcs is not None else max(2, int((var > MIN_PC_VARIANCE_PCT).sum()))
    cols = [f"PC{i + 1}" for i in range(n_keep)]
    return pd.DataFrame(scores[:, :n_keep], index=expr.columns, columns=cols), var[:n_keep]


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


STACKED_OFFSETS = [(6, 8), (6, 22), (6, 36), (6, 50), (6, 64), (6, 78)]       # labels stacked upward
STAGGERED_OFFSETS = [(6, 6), (6, -12), (-72, 6), (-72, -12), (6, 18), (-72, 18)]  # labels around the points


def label_points(ax, x, y, names, offsets=STACKED_OFFSETS):
    """Label flagged points (left to right), each with its own offset so nearby labels don't overlap."""
    order = np.argsort(np.asarray(x, float))
    for rank, i in enumerate(order):
        ax.annotate(list(names)[i], (list(x)[i], list(y)[i]), xytext=offsets[rank % len(offsets)],
                    textcoords="offset points", fontsize=7, color=ps.INK,
                    arrowprops=dict(arrowstyle="-", color=ps.INK_MUTED, lw=0.5))


# ---------------------------------------------------------------- Part A: sample QC
def normalize_for_qc(counts, qc, inference):
    """DESeq2 size-factor-normalized counts (log2) and a blind VST, for all samples kept by Phase 2."""
    dds = DeseqDataSet(counts=to_anndata_counts(counts), metadata=qc[["group"]].astype(str),
                       design="~ group", inference=inference, quiet=True)
    dds.fit_size_factors()
    log_norm = pd.DataFrame(np.log2(dds.layers["normed_counts"] + 0.5).T, index=counts.index, columns=counts.columns)
    dds.vst(use_design=False)  # blind: ignores diagnosis, as recommended for QC
    vst = pd.DataFrame(dds.layers["vst_counts"].T, index=counts.index, columns=counts.columns)
    return log_norm, vst


def sex_check(log_norm, annot, qc):
    """Compare reported sex with XIST (female) and mean chrY-gene (male) expression.

    opposite_sex_fraction: for a reported male, XIST relative to the median reported female;
    for a reported female, chrY score relative to the median reported male (both on the linear scale).
    """
    ids = {s: g for s, g in symbols_to_ids(annot, ["XIST"] + Y_GENES).items() if g in log_norm.index}
    if "XIST" not in ids or len(ids) < 2:
        raise ValueError(f"Sex-check genes missing after the Phase 2 gene filter: found {list(ids)}")
    lc = log_norm.loc[list(ids.values())]
    lc.index = list(ids.keys())
    xist = lc.loc["XIST"]
    y_score = lc.loc[[g for g in Y_GENES if g in lc.index]].mean()
    is_m = qc["sex"] == "M"
    frac = np.where(is_m, 2 ** (xist - xist[~is_m].median()), 2 ** (y_score - y_score[is_m].median()))
    out = pd.DataFrame({"XIST_log2norm": xist, "chrY_log2norm": y_score,
                        "inferred_sex": np.where(y_score > xist, "M", "F"), "opposite_sex_fraction": frac})
    out["sex_mismatch"] = out["opposite_sex_fraction"] >= OPPOSITE_SEX_FRACTION_CUTOFF
    return out, [g for g in Y_GENES if g in ids]


def flag_outliers(vst, qc):
    """PCA outlier flags on the blind VST, plus the sample clustering used for the (visual-only) figures.

    Returns (qc with flags, PCA scores, % var, correlation matrix, linkage).
    """
    qc = qc.copy()
    pcs, var = run_pca(vst, n_pcs=2)
    qc["PC1_robust_z"] = robust_z(pcs["PC1"])
    qc["PC2_robust_z"] = robust_z(pcs["PC2"])
    qc["flag_pca"] = (qc[["PC1_robust_z", "PC2_robust_z"]].abs() > PCA_Z_CUTOFF).any(axis=1)

    corr = np.corrcoef(vst.T.values)
    link = hierarchy.linkage(squareform(1 - corr, checks=False), method="average")
    return qc, pcs, var, pd.DataFrame(corr, index=qc.index, columns=qc.index), link


def exclusion_reasons(qc):
    qc = qc.copy()
    reasons = []
    for _, r in qc.iterrows():
        why = []
        if r["sex_mismatch"]:
            marker = "XIST" if r["sex"] == "M" else "chrY genes"
            other = "female" if r["sex"] == "M" else "male"
            # a true swap shows the opposite sex's marker at about its full level (~100%)
            kind = "likely sex mislabel/swap" if r["opposite_sex_fraction"] >= 0.5 else "possible mixed/contaminated sample"
            why.append(f"reported {r['sex']} but {marker} at {r['opposite_sex_fraction']:.0%} of typical {other} level ({kind})")
        if r["flag_pca"]:
            why.append(f"PCA outlier (robust z PC1 = {r['PC1_robust_z']:.1f}, PC2 = {r['PC2_robust_z']:.1f})")
        reasons.append("; ".join(why))
    qc["exclusion_reason_phase3"] = reasons
    qc["excluded_phase3"] = qc["exclusion_reason_phase3"] != ""
    return qc


def fig_sex_check(sex, qc, y_genes):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    for s, c in ps.SEX_COLORS.items():
        d = sex[qc["sex"] == s]
        ax.scatter(d["XIST_log2norm"], d["chrY_log2norm"], s=16, color=c, alpha=0.8, linewidths=0)
    lim = [min(sex.min(numeric_only=True)), max(sex.max(numeric_only=True))]
    ax.plot(lim, lim, color=ps.INK_MUTED, ls="--", lw=1)
    mm = sex[sex["sex_mismatch"]]
    ax.scatter(mm["XIST_log2norm"], mm["chrY_log2norm"], s=70, facecolors="none", edgecolors=ps.HIGHLIGHT, lw=1.2)
    label_points(ax, mm["XIST_log2norm"], mm["chrY_log2norm"], mm.index, offsets=STAGGERED_OFFSETS)
    ax.legend(handles=legend_handles(ps.SEX_COLORS, {"F": "Reported female", "M": "Reported male"}), loc="upper right")
    ax.set_xlabel("XIST (log2 DESeq2-normalized counts)")
    ax.set_ylabel(f"Mean chrY genes, n={len(y_genes)} (log2 normalized)")
    ax.set_title(f"Sex check: {len(mm)} sample(s) with >= {OPPOSITE_SEX_FRACTION_CUTOFF:.0%} opposite-sex signal")
    save(fig, "01_sex_check.png")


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
    ax.set_title(f"PCA outlier check (blind VST): {fl.sum()} flagged (|robust z| > {PCA_Z_CUTOFF})", fontsize=9)
    save(fig, "02_pca_outliers.png")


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
    ax.legend(handles=legend_handles(ps.GROUP_COLORS), loc="upper right")
    ax.set_title("Hierarchical clustering of blind VST (average linkage, 1 - Pearson r)")
    save(fig, "03_dendrogram.png")


def fig_correlation_heatmap(corr, link, qc):
    colors = qc["group"].map(ps.GROUP_COLORS).astype(str).rename("Group")
    g = sns.clustermap(corr, row_linkage=link, col_linkage=link, cmap=ps.SEQUENTIAL_CMAP,
                       row_colors=colors, col_colors=colors, xticklabels=False, yticklabels=False,
                       figsize=(7, 7), cbar_kws={"label": "Pearson r"}, dendrogram_ratio=0.12)
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.figure.suptitle("Sample-sample correlation (blind VST, expressed genes)", y=1.01, fontweight="bold")
    g.ax_col_dendrogram.legend(handles=legend_handles(ps.GROUP_COLORS), loc="upper left", ncol=2,
                               bbox_to_anchor=(1.0, 1.0))
    g.savefig(FIG_DIR / "04_sample_correlation.png")
    plt.close(g.figure)


# ---------------------------------------------------------------- Part B: differential expression
def model_metadata(qc):
    return pd.DataFrame({
        "group": pd.Categorical(qc["group"], categories=["Control", "AD"]),
        "sex": qc["sex"].astype(str),
        "cohort": np.where(qc["in_GSE95587"], "also_GSE95587", "new"),
        "age_z": zscore(qc["age"]),
    }, index=qc.index)


def run_model(name, design, counts, meta, inference):
    print(f"\n=== Model {name}: {design}")
    dds = DeseqDataSet(counts=counts, metadata=meta, design=design, refit_cooks=True, inference=inference, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=CONTRAST, alpha=ALPHA, inference=inference, quiet=True)
    ds.summary()
    res = ds.results_df.copy()
    ds.lfc_shrink(coeff=SHRINK_COEFF)  # apeGLM-style shrinkage; replaces log2FoldChange in ds.results_df
    res["log2FC_shrunk"] = ds.results_df["log2FoldChange"]
    return dds, res


def annotate(res, annot, sets):
    res = res.copy()
    res.index = res.index.astype(int)
    res.index.name = "GeneID"
    res.insert(0, "Symbol", annot.loc[res.index, "Symbol"])
    res.insert(1, "GeneType", annot.loc[res.index, "GeneType"])
    for s, ids in sets.items():
        res[f"in_{s}"] = res.index.isin(ids)
    return res


def summarize(name, res, sets):
    rows = []
    for label, mask in [("All genes", np.ones(len(res), bool))] + [(s, res[f"in_{s}"].values) for s in sets]:
        r = res[mask]
        sig = r["padj"] < ALPHA
        rows.append(dict(model=name, gene_set=label, genes_tested=len(r), significant=int(sig.sum()),
                         pct_significant=round(100 * sig.mean(), 1),
                         up_in_AD=int((sig & (r["log2FoldChange"] > 0)).sum()),
                         down_in_AD=int((sig & (r["log2FoldChange"] < 0)).sum()),
                         median_log2FC=round(r["log2FoldChange"].median(), 3)))
    return rows


def fig_dispersion(dds, name):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    mean = dds.var["_normed_means"].to_numpy()
    ok = mean > 0
    ax.scatter(mean[ok], dds.var["genewise_dispersions"].to_numpy()[ok], s=2, color=ps.INK_MUTED, alpha=0.4, linewidths=0,
               label="Gene-wise estimate")
    ax.scatter(mean[ok], dds.var["dispersions"].to_numpy()[ok], s=2, color=ps.GROUP_COLORS["Control"], alpha=0.4,
               linewidths=0, label="Final (shrunk) estimate")
    order = np.argsort(mean[ok])
    ax.plot(mean[ok][order], dds.var["fitted_dispersions"].to_numpy()[ok][order], color=ps.GROUP_COLORS["AD"], lw=2,
            label="Fitted trend")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean of normalized counts")
    ax.set_ylabel("Dispersion")
    ax.set_title(f"Dispersion estimates ({name} model)")
    ax.legend(markerscale=4, loc="lower left")
    save(fig, f"07_dispersion_{name}.png")


def fig_pvalue_hist(res, name, sets):
    fig, axes = plt.subplots(1, 1 + len(sets), figsize=(4 * (1 + len(sets)), 3.4))
    panels = [("All genes", res["pvalue"])] + [(s, res.loc[res[f"in_{s}"], "pvalue"]) for s in sets]
    for ax, (title, p) in zip(axes, panels):
        p = p.dropna()
        ax.hist(p, bins=np.linspace(0, 1, 21), color=ps.GROUP_COLORS["Control"], edgecolor=ps.SURFACE, linewidth=1)
        ax.axhline(len(p) / 20, color=ps.INK_MUTED, ls="--", lw=1)  # expected height if every null were true
        ax.set_title(f"{title} (n={len(p)})")
        ax.set_xlabel("Raw p-value")
    axes[0].set_ylabel("Genes")
    fig.suptitle(f"P-value histograms ({name} model); dashed = uniform (no signal)", fontweight="bold")
    fig.tight_layout()
    save(fig, f"08_pvalue_hist_{name}.png")


def fig_ma(res, name):
    fig, ax = plt.subplots(figsize=ps.SINGLE_COL)
    sig = res["padj"] < ALPHA
    ax.scatter(res.loc[~sig, "baseMean"], res.loc[~sig, "log2FC_shrunk"], s=2, color=ps.INK_MUTED, alpha=0.4,
               linewidths=0, label="Not significant")
    for direction, color in [(1, ps.GROUP_COLORS["AD"]), (-1, ps.GROUP_COLORS["Control"])]:
        m = sig & (np.sign(res["log2FoldChange"]) == direction)
        ax.scatter(res.loc[m, "baseMean"], res.loc[m, "log2FC_shrunk"], s=3, color=color, alpha=0.6, linewidths=0,
                   label=f"{'Up' if direction > 0 else 'Down'} in AD (FDR < {ALPHA}): {m.sum()}")
    ax.axhline(0, color=ps.AXIS, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Mean of normalized counts")
    ax.set_ylabel("Shrunken log2 fold change (AD / Control)")
    ax.set_title(f"MA plot ({name} model)")
    ax.legend(markerscale=4, loc="upper right", fontsize=7)
    save(fig, f"09_ma_{name}.png")


def fig_volcano(res, name):
    """All genes: shrunken log2 fold change vs -log10 adjusted p. Labels the most significant up/down genes."""
    res = res.dropna(subset=["padj"])
    x = res["log2FC_shrunk"]
    y = -np.log10(res["padj"].clip(lower=1e-300))
    sig = res["padj"] < ALPHA
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x[~sig], y[~sig], s=3, color=ps.INK_MUTED, alpha=0.35, linewidths=0, rasterized=True,
               label="Not significant")
    for direction, color, word in [(1, ps.GROUP_COLORS["AD"], "Up"), (-1, ps.GROUP_COLORS["Control"], "Down")]:
        m = sig & (np.sign(res["log2FoldChange"]) == direction)
        ax.scatter(x[m], y[m], s=4, color=color, alpha=0.6, linewidths=0, rasterized=True,
                   label=f"{word} in AD (FDR < {ALPHA}): {m.sum()}")
    ax.axhline(-np.log10(ALPHA), color=ps.INK_SECONDARY, ls="--", lw=0.8)
    ax.axvline(0, color=ps.AXIS, lw=0.8)

    # label the most significant genes in each direction, in a column at that side of the plot
    xlim = np.nanmax(np.abs(x)) * 1.15
    ytop = y.max()
    for direction in (1, -1):
        top = res[sig & (np.sign(res["log2FoldChange"]) == direction)].nsmallest(N_VOLCANO_LABELS, "padj")
        for i, (_, row) in enumerate(top.iterrows()):
            ax.annotate(row["Symbol"], (row["log2FC_shrunk"], -np.log10(row["padj"])),
                        xytext=(direction * xlim * 0.95, ytop * (0.97 - 0.07 * i)), textcoords="data",
                        ha="right" if direction > 0 else "left", va="center", fontsize=7, color=ps.INK,
                        arrowprops=dict(arrowstyle="-", color=ps.INK_MUTED, lw=0.5, shrinkA=1, shrinkB=2))
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(0, ytop * 1.05)
    ax.set_xlabel("Expression (shrunken log2 fold change, AD / Control)")
    ax.set_ylabel("Significance (−log10 adjusted p-value)")
    ax.set_title(f"Volcano plot, all genes ({name} model); dashed = FDR {ALPHA}")
    ax.legend(markerscale=4, loc="upper center", fontsize=7)
    save(fig, f"10_volcano_{name}.png")


# ---------------------------------------------------------------- Part C: descriptive PCA
def pca_covariates(vst, qc):
    """PCA of the VST data (PCs with > MIN_PC_VARIANCE_PCT variance) and R^2 of each covariate on each PC."""
    pcs, var = run_pca(vst)
    r2 = pd.DataFrame({pc: [r_squared(pcs[pc], qc.loc[pcs.index, c]) for c in PCA_COVARIATES]
                       for pc in pcs.columns}, index=PCA_COVARIATES)
    return pcs, var, r2


def fig_pca_covariates(pcs, var, qc):
    qc = qc.loc[pcs.index]
    panels = [("group", "Diagnosis", ps.GROUP_COLORS, None),
              ("sex", "Sex", ps.SEX_COLORS, {"F": "Female", "M": "Male"}),
              ("in_GSE95587", "Batch proxy: GSE95587 overlap", ps.COHORT_COLORS, ps.COHORT_LABELS),
              ("log10_lib_size", "Batch proxy: library size (log10 reads)", None, None),
              ("age", "Age at death", None, None)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes.flat[-1].set_visible(False)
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
    fig.suptitle("PCA of normalized expression (VST, retained samples), colored by diagnosis, confounders "
                 "and batch proxies", fontweight="bold")
    fig.tight_layout()
    save(fig, "05_pca_covariates.png")


def fig_pc_r2(r2, var):
    fig, ax = plt.subplots(figsize=(1.6 * r2.shape[1] + 2.5, 0.5 * r2.shape[0] + 1.5))
    sns.heatmap(r2, ax=ax, cmap=ps.SEQUENTIAL_CMAP, vmin=0, vmax=max(0.5, r2.values.max()), annot=True,
                fmt=".2f", annot_kws={"fontsize": 7}, cbar_kws={"label": "R²"}, linewidths=1, linecolor=ps.SURFACE)
    ax.set_xticklabels([f"{c}\n{v:.1f}%" for c, v in zip(r2.columns, var)], rotation=0)
    ax.grid(False)
    ax.set_title(f"Variance of each PC explained by each covariate (VST; PCs with > {MIN_PC_VARIANCE_PCT}% variance)",
                 fontsize=9)
    save(fig, "06_pc_covariate_r2.png")


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()
    lines = []

    def note(msg):
        print(msg)
        lines.append(msg)

    qc_all = pd.read_csv(P2_DIR / "sample_qc.csv", index_col="sample")
    qc = qc_all[~qc_all["excluded"]].copy()
    counts = pd.read_csv(P2_DIR / "counts_filtered.tsv.gz", sep="\t", index_col="GeneID")[qc.index]
    annot = pd.read_csv(P1_DIR / "gene_annotation.tsv", sep="\t", index_col="GeneID")
    sets = GeneSets.load()
    inference = DefaultInference(n_cpus=N_CPUS)
    note(f"Input from Phase 2: {counts.shape[1]} samples {qc['group'].value_counts().to_dict()} x {counts.shape[0]} genes")

    # ---- Part A: sample QC on DESeq2-normalized data (before fitting the model)
    log_norm, vst_blind = normalize_for_qc(counts, qc, inference)
    sex, y_genes = sex_check(log_norm, annot, qc)
    qc = qc.join(sex)
    qc, pcs_qc, var_qc, corr, link = flag_outliers(vst_blind, qc)
    qc = exclusion_reasons(qc)
    note(f"Phase 3 flags: sex check {qc.sex_mismatch.sum()}, PCA {qc.flag_pca.sum()}")
    excl = qc.loc[qc["excluded_phase3"], ["case_id", "group", "sex", "age", "lib_size", "exclusion_reason_phase3"]]
    excl.to_csv(OUT_DIR / "exclusions.csv", index_label="sample")
    note(f"Excluded {len(excl)} sample(s) in Phase 3: {excl['exclusion_reason_phase3'].to_dict() or 'none'}")
    fig_sex_check(sex, qc, y_genes)
    fig_pca_outliers(pcs_qc, var_qc, qc)
    fig_dendrogram(link, qc)
    fig_correlation_heatmap(corr, link, qc)

    # Final per-sample table: all Phase 1 samples, final `excluded` status and combined reason
    final = qc_all.join(qc.drop(columns=qc_all.columns.intersection(qc.columns)))
    p3 = final["excluded_phase3"].fillna(False).astype(bool)
    final["exclusion_reason"] = final["exclusion_reason"].fillna("").where(~p3, final["exclusion_reason_phase3"])
    final["excluded"] = final["excluded"] | p3
    final["excluded_in_phase"] = np.select([qc_all["excluded"], p3], ["phase2", "phase3"], "kept")
    final.to_csv(OUT_DIR / "sample_qc.csv", index_label="sample")

    # ---- Part B: differential expression on retained samples
    qc = qc[~qc["excluded_phase3"]]
    counts = counts[qc.index]
    meta = model_metadata(qc)
    note(f"Samples for DE: {len(qc)} {qc['group'].value_counts().to_dict()}; genes: {counts.shape[0]}")
    for s, ids in sets.items():
        note(f"{s}: {len(ids)} genes in set, {counts.index.isin(ids).sum()} pass the Phase 2 filter")

    results, summary = {}, []
    for name, design in MODELS.items():
        dds, res = run_model(name, design, to_anndata_counts(counts), meta, inference)
        res = annotate(res, annot, sets)
        results[name] = res
        res.sort_values("pvalue").to_csv(OUT_DIR / f"de_{name}_all_genes.csv")
        metab = res[res[[f"in_{s}" for s in sets]].any(axis=1)]
        metab.sort_values("pvalue").to_csv(OUT_DIR / f"de_{name}_metabolic_genes.csv")
        summary += summarize(name, res, sets)
        fig_dispersion(dds, name)
        fig_pvalue_hist(res, name, sets)
        fig_ma(res, name)
        fig_volcano(res, name)
        if name == "base":
            # Variance-stabilized expression for Phase 4 per-sample gene-set scoring (GSVA/ssGSEA)
            dds.vst(use_design=True)
            vst = pd.DataFrame(dds.layers["vst_counts"].T, index=dds.var_names.astype(int), columns=dds.obs_names)
            vst.index.name = "GeneID"
            vst.to_csv(OUT_DIR / "vst_counts.tsv.gz", sep="\t", float_format="%.4f")

            # ---- Part C: descriptive PCA on the normalized data: do batch proxies or confounders drive it?
            pcs, var, r2 = pca_covariates(vst, qc)
            pcs.to_csv(OUT_DIR / "pca_scores.csv", index_label="sample")
            r2.to_csv(OUT_DIR / "pc_covariate_r2.csv")
            fig_pca_covariates(pcs, var, qc)
            fig_pc_r2(r2, var)
            pca_lines = [f"PCA on VST (top {N_TOP_VAR_GENES} variable genes), PCs with > {MIN_PC_VARIANCE_PCT}% "
                         "variance: " + ", ".join(f"{pc} {v:.1f}%" for pc, v in zip(pcs.columns, var)),
                         "R² of each covariate on each PC:", r2.round(3).to_string()]

    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "de_summary.csv", index=False)
    lines += ["", f"Design formulas: {MODELS}", f"Contrast: {CONTRAST}; FDR cutoff {ALPHA}", "",
              summary.to_string(index=False), ""] + pca_lines
    for name, res in results.items():
        top = res[res[[f"in_{s}" for s in sets]].any(axis=1)].nsmallest(10, "padj")
        lines += ["", f"Top 10 metabolic genes, {name} model:",
                  top[["Symbol", "baseMean", "log2FoldChange", "padj"]].to_string(
                      formatters={"baseMean": "{:.0f}".format, "log2FoldChange": "{:.3f}".format, "padj": "{:.2e}".format})]
    (OUT_DIR / "de_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[lines.index(""):]))
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
