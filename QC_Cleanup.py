"""Phase 2: QC and cleanup of the GSE125583 fusiform gyrus bulk RNA-seq counts.

Steps (project outline, Phase 2):
  1. Outliers by library size: samples with LOW library size are excluded here. All outlier checks
     that depend on normalized expression (sex check, PCA, sample clustering) run at the start of
     Phase 3 on DESeq2-normalized data, before the DE model is fit.
  2. Filter low-count genes (on the samples kept here).
  3. Batch: GSE125583 is a single study, so the batch proxies are "subject also sequenced in
     GSE95587" and sequencing depth (both recorded in sample_qc.csv). In Phase 3 the GSE95587 overlap
     becomes a model covariate (sequencing depth is handled by DESeq2's size factors), and both are
     assessed by PCA on DESeq2-normalized (VST) data. Counts are NOT corrected.
  4. Check confounders: age and sex only (team decision), compared between AD and Control.
     PMI and RIN are not available for GSE125583 and are not used.
     Note: Phase 3 may exclude a few more samples; these tests use the samples kept here.

Inputs:  results/phase1/{metadata.csv, counts_raw.tsv.gz, gene_annotation.tsv}  (from DataPreprocessing.py)
Outputs: results/phase2/
    counts_filtered.tsv.gz    RAW counts, kept genes x kept samples (input for Phase 3)
    sample_qc.csv             metadata + library size metrics + flag/exclusion, all samples
    exclusions.csv            every sample excluded here and why
    group_comparisons.csv     AD vs Control comparison of each confounder candidate (age, sex)
    qc_summary.txt            key numbers from this run
    figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import plot_style as ps

DATA_DIR = Path(__file__).resolve().parent
IN_DIR = DATA_DIR / "results" / "phase1"
OUT_DIR = DATA_DIR / "results" / "phase2"
FIG_DIR = OUT_DIR / "figures"

# ---- Parameters (change here; every threshold used below is defined in this block) ----
MIN_CPM = 1.0            # a gene is "expressed" in a sample at >= 1 count per million
LIBSIZE_MAD_CUTOFF = 3   # exclude LOW library size: robust z of log10 reads below -this (deep libraries are not a defect)
SEED = 0

CONFOUNDERS = {"age": "numeric", "sex": "categorical"}


# ---------------------------------------------------------------- helpers
def robust_z(x):
    """(x - median) / (1.4826 * MAD): a z-score that outliers themselves cannot inflate."""
    x = np.asarray(x, dtype=float)
    mad = np.median(np.abs(x - np.median(x)))
    return (x - np.median(x)) / (1.4826 * mad)


def expressed_gene_mask(counts, lib_size, min_samples):
    cpm = counts / lib_size * 1e6
    return (cpm >= MIN_CPM).sum(axis=1) >= min_samples


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


# ---------------------------------------------------------------- steps
def compare_groups(qc, covariates):
    """AD vs Control for each covariate: Welch's t-test (numeric) or chi-square (categorical).

    Welch's t-test (unequal variances) because the groups differ in size and spread.
    """
    rows = []
    ad, ctl = qc[qc["group"] == "AD"], qc[qc["group"] == "Control"]
    for name, kind in covariates.items():
        if kind == "numeric":
            a, c = ad[name].dropna(), ctl[name].dropna()
            p = stats.ttest_ind(a, c, equal_var=False).pvalue
            rows.append(dict(covariate=name, test="Welch t-test",
                             control=f"mean {c.mean():.3g} (SD {c.std():.2g})",
                             AD=f"mean {a.mean():.3g} (SD {a.std():.2g})",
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
    ax.set_title(f"Library size per sample: {len(flagged)} excluded (circled, below dashed line = "
                 f"-{LIBSIZE_MAD_CUTOFF} robust SD)", fontsize=9)
    save(fig, "01_library_size.png")


def fig_confounders_by_group(qc, comparisons):
    """Age (box + points) and sex (fraction of each group) by diagnosis."""
    p = comparisons.set_index("covariate")["p_value"]
    fig, (ax_age, ax_sex) = plt.subplots(1, 2, figsize=(9, 3.6))
    rng = np.random.default_rng(SEED)
    data = [qc.loc[qc.group == g, "age"] for g in ["Control", "AD"]]
    ax_age.boxplot(data, positions=[0, 1], widths=0.5, showfliers=False,
                   medianprops=dict(color=ps.INK, lw=1.5), boxprops=dict(color=ps.INK_MUTED),
                   whiskerprops=dict(color=ps.INK_MUTED), capprops=dict(color=ps.INK_MUTED))
    for i, (g, d) in enumerate(zip(["Control", "AD"], data)):
        ax_age.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=8, color=ps.GROUP_COLORS[g], alpha=0.6, linewidths=0)
    ax_age.set_xticks([0, 1], ["Control", "AD"])
    ax_age.set_ylabel("Age at death (years)")
    ax_age.set_title(f"Age\nWelch t-test p = {p['age']:.2g}")

    frac = pd.crosstab(qc["sex"], qc["group"], normalize="columns").reindex(["F", "M"])
    x = np.arange(2)
    for j, g in enumerate(["Control", "AD"]):
        ax_sex.bar(x + (j - 0.5) * 0.38, frac[g], width=0.36, color=ps.GROUP_COLORS[g], label=g)
    ax_sex.set_xticks(x, ["Female", "Male"])
    ax_sex.set_ylabel("Fraction of group")
    ax_sex.set_title(f"Sex\nChi-square p = {p['sex']:.2g}")
    ax_sex.set_ylim(0, 0.75)
    ax_sex.legend(loc="upper center", ncol=2)
    fig.suptitle("Confounder candidates by diagnosis (samples kept after library-size QC)", fontweight="bold")
    fig.tight_layout()
    save(fig, "02_confounders_by_group.png")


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

    # ---- step 1: library-size outliers
    lib_size = counts.sum(axis=0)
    qc = meta.copy()
    qc["lib_size"] = lib_size
    qc["log10_lib_size"] = np.log10(lib_size)
    qc["libsize_robust_z"] = robust_z(qc["log10_lib_size"])
    qc["flag_libsize"] = qc["libsize_robust_z"] < -LIBSIZE_MAD_CUTOFF
    qc["exclusion_reason"] = np.where(
        qc["flag_libsize"],
        [f"low library size ({ls / 1e6:.1f}M reads, robust z = {z:.1f})"
         for ls, z in zip(qc["lib_size"], qc["libsize_robust_z"])], "")
    qc["excluded"] = qc["flag_libsize"]
    exclusions = qc.loc[qc["excluded"], ["case_id", "group", "sex", "age", "lib_size", "exclusion_reason"]]
    exclusions.to_csv(OUT_DIR / "exclusions.csv", index_label="sample")
    note(f"Excluded {len(exclusions)} sample(s) for low library size: "
         f"{exclusions['group'].value_counts().to_dict()}; {list(exclusions.index)}")
    fig_library_size(qc)

    # ---- step 2: gene filter on the kept samples
    kept = qc.index[~qc["excluded"]]
    qk = qc.loc[kept].copy()
    counts_k, lib_k = counts[kept], lib_size[kept]
    # a gene is kept if expressed in at least as many samples as the smaller group (Controls), edgeR-style
    min_samples = int(qk["group"].value_counts().min())
    keep = expressed_gene_mask(counts_k, lib_k, min_samples)
    counts_filtered = counts_k[keep]
    counts_filtered.to_csv(OUT_DIR / "counts_filtered.tsv.gz", sep="\t")
    gene_types = annot.loc[counts_filtered.index, "GeneType"].value_counts().to_dict()
    note(f"Kept: {len(kept)} samples {qk['group'].value_counts().to_dict()}; "
         f"{keep.sum()} of {len(keep)} genes kept (CPM >= {MIN_CPM} in >= {min_samples} samples); "
         f"gene types {gene_types}")

    # ---- step 4: confounders (age, sex) on kept samples
    comparisons = compare_groups(qk, CONFOUNDERS)
    comparisons.to_csv(OUT_DIR / "group_comparisons.csv", index=False)
    note("AD vs Control (p): " + "; ".join(f"{r.covariate} {r.p_value:.2g} ({r.test})" for r in comparisons.itertuples()))
    fig_confounders_by_group(qk, comparisons)

    # ---- save per-sample table (all samples)
    qc.to_csv(OUT_DIR / "sample_qc.csv", index_label="sample")
    (OUT_DIR / "qc_summary.txt").write_text("\n".join(log) + "\n")
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
