"""Phase 3: differential expression, AD vs Control, with PyDESeq2.

DESeq2 models RAW counts (negative binomial GLM with its own size-factor normalization),
so the input is Phase 2's filtered raw count matrix, not normalized values.

One model, comparing AD to Control (reference):
    base        ~ age + sex + cohort + group
"age" and "sex" are the Phase 2 confounder candidates; "cohort" = subject also sequenced in
GSE95587 (within-study batch proxy, from Phase 2). Age is z-scored.
Cell-type composition (e.g. neuronal loss) is not adjusted for (team decision); state it as a limitation.

Inputs:
    results/phase2/{counts_filtered.tsv.gz, sample_qc.csv}
    results/phase1/gene_annotation.tsv
    gene_sets/metabolic_gene_sets.tsv  (built by GeneSets.py if missing)
Outputs (results/phase3/):
    de_<model>_all_genes.csv         full transcriptome results
    de_<model>_metabolic_genes.csv   genes in any metabolic gene set
    vst_counts.tsv.gz                variance-stabilized expression (base design), for Phase 4 per-sample scoring
    de_summary.csv, de_summary.txt
    figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats

import GeneSets
import plot_style as ps

DATA_DIR = Path(__file__).resolve().parent
P1_DIR = DATA_DIR / "results" / "phase1"
P2_DIR = DATA_DIR / "results" / "phase2"
OUT_DIR = DATA_DIR / "results" / "phase3"
FIG_DIR = OUT_DIR / "figures"

ALPHA = 0.05   # FDR (Benjamini-Hochberg adjusted p) cutoff
N_CPUS = 8
MODELS = {
    "base": "~ age_z + sex + cohort + group",
}
CONTRAST = ["group", "AD", "Control"]
SHRINK_COEFF = "group[T.AD]"
SET_COLORS = {"MitoCarta3.0": "#1baf7a", "KEGG_OXPHOS": "#6250d6", "KEGG_Glycolysis": "#e87ba4"}


def zscore(x):
    return (x - x.mean()) / x.std()


def load_inputs():
    qc = pd.read_csv(P2_DIR / "sample_qc.csv", index_col="sample")
    qc = qc[~qc["excluded"]]
    counts = pd.read_csv(P2_DIR / "counts_filtered.tsv.gz", sep="\t", index_col="GeneID")[qc.index]
    meta = pd.DataFrame({
        "group": pd.Categorical(qc["group"], categories=["Control", "AD"]),
        "sex": qc["sex"].astype(str),
        "cohort": np.where(qc["in_GSE95587"], "also_GSE95587", "new"),
        "age_z": zscore(qc["age"]),
    }, index=qc.index)
    annot = pd.read_csv(P1_DIR / "gene_annotation.tsv", sep="\t", index_col="GeneID")
    counts_t = counts.T
    counts_t.columns = counts_t.columns.astype(str)  # AnnData wants string gene names
    return counts_t, meta, annot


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


# ---------------------------------------------------------------- figures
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
    fig.savefig(FIG_DIR / f"dispersion_{name}.png")
    plt.close(fig)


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
    fig.savefig(FIG_DIR / f"pvalue_hist_{name}.png")
    plt.close(fig)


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
    fig.savefig(FIG_DIR / f"ma_{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()

    counts, meta, annot = load_inputs()
    sets = GeneSets.load()
    print(f"{counts.shape[0]} samples x {counts.shape[1]} genes; groups {meta['group'].value_counts().to_dict()}")
    for s, ids in sets.items():
        print(f"{s}: {len(ids)} genes in set, {counts.columns.isin([str(i) for i in ids]).sum()} pass the Phase 2 filter")

    inference = DefaultInference(n_cpus=N_CPUS)
    results, summary = {}, []
    for name, design in MODELS.items():
        dds, res = run_model(name, design, counts, meta, inference)
        res = annotate(res, annot, sets)
        results[name] = res
        res.sort_values("pvalue").to_csv(OUT_DIR / f"de_{name}_all_genes.csv")
        metab = res[res[[f"in_{s}" for s in sets]].any(axis=1)]
        metab.sort_values("pvalue").to_csv(OUT_DIR / f"de_{name}_metabolic_genes.csv")
        summary += summarize(name, res, sets)
        fig_dispersion(dds, name)
        fig_pvalue_hist(res, name, sets)
        fig_ma(res, name)
        if name == "base":
            # Variance-stabilized expression for Phase 4 per-sample gene-set scoring (GSVA/ssGSEA)
            dds.vst(use_design=True)
            vst = pd.DataFrame(dds.layers["vst_counts"].T, index=dds.var_names.astype(int), columns=dds.obs_names)
            vst.index.name = "GeneID"
            vst.to_csv(OUT_DIR / "vst_counts.tsv.gz", sep="\t", float_format="%.4f")

    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "de_summary.csv", index=False)

    lines = [f"Design formulas: {MODELS}", f"Contrast: {CONTRAST}; FDR cutoff {ALPHA}", "", summary.to_string(index=False)]
    for name, res in results.items():
        top = res[res[[f"in_{s}" for s in sets]].any(axis=1)].nsmallest(10, "padj")
        lines += ["", f"Top 10 metabolic genes, {name} model:",
                  top[["Symbol", "baseMean", "log2FoldChange", "padj"]].to_string(
                      formatters={"baseMean": "{:.0f}".format, "log2FoldChange": "{:.3f}".format, "padj": "{:.2e}".format})]
    (OUT_DIR / "de_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
