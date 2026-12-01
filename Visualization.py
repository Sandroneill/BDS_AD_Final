"""Phase 5: figures for the report.

For each metabolic gene set (MitoCarta3.0, KEGG_OXPHOS, KEGG_Glycolysis): a volcano plot with that set's
genes highlighted, and two heatmaps of that set's significant genes (VST expression, and VST expression with
the age, sex and cohort effects removed).
Per-sample gene-set scores by Braak stage: each set's score is the mean z-score of ALL its genes (not only the
significant ones) on the covariate-adjusted VST, tested for a monotonic trend with Braak stage (Spearman), in all
samples and in AD only (Braak V-VI are all AD, so the all-sample trend partly reflects the AD vs Control difference).
Needs the outputs of DifferentialExpression.py (and GeneSets.py, via the in_<set> columns it adds).

Inputs:
    results/phase3/sample_qc.csv  (final sample QC: Phase 2 library size + Phase 3 expression checks)
    results/phase3/de_all_genes.csv
    results/phase3/vst_counts.tsv.gz
Outputs (results/phase5/):
    figures/01_volcano_<set>.png
    figures/02_heatmap_<set>.png
    figures/03_heatmap_<set>_covariate_adjusted.png
    figures/04_braak_set_scores.png
    heatmap_genes.csv              genes shown in each set's heatmaps
    braak_set_scores.csv           per-sample gene-set scores with Braak stage and diagnosis
    braak_trend.csv                Spearman correlation of each set's score with Braak stage
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

import plot_style as ps
from DifferentialExpression import ALPHA, LFC_THRESHOLD, zscore
from GeneSets import GENE_SET_ORDER

DATA_DIR = Path(__file__).resolve().parent
P3_DIR = DATA_DIR / "results" / "phase3"
OUT_DIR = DATA_DIR / "results" / "phase5"
FIG_DIR = OUT_DIR / "figures"

N_LABELS = 8          # most significant genes of the set labeled on its volcano plot
N_HEATMAP_GENES = 40  # at most this many genes per heatmap (lowest adjusted p first)
Z_CLIP = 2.5          # color scale limit for the z-scores
BRAAK_LABELS = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
SEED = 0


def load_de():
    return pd.read_csv(P3_DIR / "de_all_genes.csv", index_col="GeneID")


# volcano plots
def fig_volcano(res, gene_set, xlim):
    fig, ax = plt.subplots(figsize=(5.5, ps.DOUBLE_COL[1]))
    res = res.dropna(subset=["padj"])
    # unshrunk log2FC: the value the 1.5-fold cutoff is applied to, so the cutoff lines match
    x, y = res["log2FoldChange"], -np.log10(res["padj"].clip(lower=1e-300))
    ymax = y.max()
    in_set = res[f"in_{gene_set}"]
    ax.scatter(x[~in_set], y[~in_set], s=2, color=ps.INK_MUTED, alpha=0.25, linewidths=0, rasterized=True)
    ax.scatter(x[in_set], y[in_set], s=7, color=ps.SET_COLORS[gene_set], alpha=0.85, linewidths=0)
    ax.axhline(-np.log10(ALPHA), color=ps.INK_SECONDARY, ls="--", lw=0.8)
    for t in (-LFC_THRESHOLD, LFC_THRESHOLD):
        ax.axvline(t, color=ps.INK_SECONDARY, ls="--", lw=0.8)
    ax.axvline(0, color=ps.AXIS, lw=0.8)

    genes = res[in_set]
    sig = genes["significant"]  # FDR < ALPHA and |log2FC| >= LFC_THRESHOLD (set in Phase 3)
    # ring around the set's significant genes
    ax.scatter(genes.loc[sig, "log2FoldChange"], -np.log10(genes.loc[sig, "padj"].clip(lower=1e-300)), s=45,
               facecolors="none", edgecolors=ps.HIGHLIGHT, linewidths=0.9)
    n_down = (sig & (genes["log2FoldChange"] < 0)).sum()
    n_up = (sig & (genes["log2FoldChange"] > 0)).sum()
    ax.set_title(f"Significant {gene_set} genes (FDR < {ALPHA}, |log2FC| ≥ {LFC_THRESHOLD:.2f}): "
                 f"{n_down} down, {n_up} up in AD", fontsize=9)
    # label the most significant genes of the set, in a column on the side they fall on
    top = genes[sig].nsmallest(N_LABELS, "padj")
    for side in (-1, 1):
        rows = top[np.sign(top["log2FoldChange"]) == side]
        for i, (gid, row) in enumerate(rows.iterrows()):
            ax.annotate(row["Symbol"], (row["log2FoldChange"], -np.log10(row["padj"])),
                        xytext=(side * xlim * 0.92, ymax * (0.95 - 0.055 * i)), textcoords="data", fontsize=6.5,
                        color=ps.INK, ha="right" if side > 0 else "left", va="center",  # text stays inside
                        arrowprops=dict(arrowstyle="-", color=ps.INK_MUTED, lw=0.5, shrinkA=1, shrinkB=2))
    ax.set_xlim(-xlim, xlim)
    ax.set_xlabel("Expression (log2 fold change, AD / Control)")
    ax.set_ylim(0, ymax * 1.08)
    ax.set_ylabel("Significance (−log10 adjusted p-value)")

    handles = [Line2D([], [], marker="o", ls="", color=ps.SET_COLORS[gene_set], label=f"{gene_set} genes"),
               Line2D([], [], marker="o", ls="", ms=8, markerfacecolor="none", markeredgecolor=ps.HIGHLIGHT,
                      label=f"Significant {gene_set} genes"),
               Line2D([], [], marker="o", ls="", color=ps.INK_MUTED, alpha=0.5, label="Other genes"),
               Line2D([], [], ls="--", color=ps.INK_SECONDARY, lw=0.8,
                      label=f"FDR = {ALPHA}, |log2FC| = {LFC_THRESHOLD:.2f}")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Differential expression, AD vs Control: {gene_set} genes highlighted", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"01_volcano_{gene_set}.png", bbox_inches="tight")
    plt.close(fig)


# heatmaps
def select_heatmap_genes(res, gene_set):
    """Most significant genes of one set (significant = FDR < ALPHA and |log2FC| >= LFC_THRESHOLD)."""
    genes = res[res[f"in_{gene_set}"] & res["significant"]]
    top = genes.nsmallest(N_HEATMAP_GENES, "padj")
    return top.sort_values("log2FoldChange")  # biggest decrease in AD at the top


def remove_covariates(vst, qc):
    """Remove the age, sex and cohort effects from the expression values (the DE model's covariates).

    Used for the covariate-adjusted heatmaps and the Braak-stage set scores. The AD vs control difference is kept.
    """
    X = np.column_stack([
        np.ones(len(qc)),
        (qc["group"] == "AD").astype(float),
        zscore(qc["age"]),
        (qc["sex"] == "M").astype(float),
        qc["in_GSE95587"].astype(float),
    ])
    Y = vst[qc.index].to_numpy().T                      # rows are samples
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    adjusted = Y - X[:, 2:] @ beta[2:]                  # subtract everything except the intercept and group
    return pd.DataFrame(adjusted.T, index=vst.index, columns=qc.index)


def fig_heatmap(vst, qc, genes, gene_set, n_sig, filename, value_label):
    # controls first, then AD; inside each group, samples sorted by their mean z-score over the shown genes
    expr = vst.loc[genes.index, qc.index]
    z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1), axis=0)
    qc = (qc.assign(_order=qc["group"].map({"Control": 0, "AD": 1}), _mean_z=z.mean(axis=0))
            .sort_values(["_order", "_mean_z"], ascending=[True, False]))
    z = z[qc.index].clip(-Z_CLIP, Z_CLIP)

    height = max(3.8, 0.17 * len(genes) + 2.6)  # scale with the number of genes shown
    fig = plt.figure(figsize=(10, height))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.35, max(2.0, 0.17 * len(genes))], width_ratios=[12, 0.25],
                          hspace=0.06, wspace=0.03)
    ax_grp, ax_hm, ax_cb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # color bar on top for diagnosis
    grp_rgb = np.array([[matplotlib.colors.to_rgb(ps.GROUP_COLORS[g]) for g in qc["group"]]])
    ax_grp.imshow(grp_rgb, aspect="auto", interpolation="nearest")
    ax_grp.set_xticks([])
    ax_grp.set_yticks([0])
    ax_grp.set_yticklabels(["Diagnosis"])
    ax_grp.yaxis.tick_right()
    ax_grp.grid(False)
    for spine in ax_grp.spines.values():
        spine.set_visible(False)

    im = ax_hm.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-Z_CLIP, vmax=Z_CLIP, interpolation="nearest")
    n_ctrl = (qc["group"] == "Control").sum()
    for ax in (ax_grp, ax_hm):
        ax.axvline(n_ctrl - 0.5, color=ps.INK, lw=1)
    ax_hm.set_yticks(range(len(genes)), genes["Symbol"], fontsize=6.5)
    ax_hm.tick_params(axis="y", length=0)
    ax_hm.set_xticks([n_ctrl / 2, n_ctrl + (len(qc) - n_ctrl) / 2])
    ax_hm.set_xticklabels([f"Control (n={n_ctrl})", f"AD (n={len(qc) - n_ctrl})"])
    ax_hm.tick_params(axis="x", length=0)
    ax_hm.grid(False)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)

    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label(value_label)
    cb.outline.set_visible(False)

    handles = [Patch(color=ps.GROUP_COLORS[g], label=g) for g in ["Control", "AD"]]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    top = f"Top {len(genes)} of {n_sig}" if n_sig > len(genes) else f"All {len(genes)}"
    fig.suptitle(f"{gene_set}: {top} significant genes (FDR < {ALPHA}, |log2FC| ≥ {LFC_THRESHOLD:.2f})",
                 fontweight="bold")
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)


# gene-set scores by Braak stage
def fig_braak_scores(scores, trend):
    """One panel per gene set: score by Braak stage (box per stage, points colored by diagnosis)."""
    stages = sorted(scores["braak_stage"].unique())
    fig, axes = plt.subplots(1, len(GENE_SET_ORDER), figsize=(13, 4.2), sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, gene_set in zip(axes, GENE_SET_ORDER):
        data = [scores.loc[scores["braak_stage"] == b, gene_set] for b in stages]
        ax.boxplot(data, positions=range(len(stages)), widths=0.6, showfliers=False,
                   medianprops=dict(color=ps.INK, lw=1.5), boxprops=dict(color=ps.INK_MUTED),
                   whiskerprops=dict(color=ps.INK_MUTED), capprops=dict(color=ps.INK_MUTED))
        for g, c in ps.GROUP_COLORS.items():
            d = scores[scores["group"] == g]
            x = d["braak_stage"].map({b: i for i, b in enumerate(stages)})
            ax.scatter(x + rng.uniform(-0.2, 0.2, len(d)), d[gene_set], s=8, color=c, alpha=0.6, linewidths=0)
        ax.axhline(0, color=ps.AXIS, lw=0.8)
        ax.set_xticks(range(len(stages)),
                      [f"{BRAAK_LABELS[b]}\n(n={len(v)})" for b, v in zip(stages, data)])
        ax.set_xlabel("Braak stage")
        t = trend[trend["gene_set"] == gene_set].set_index("samples")
        ax.set_title(f"{gene_set}\nSpearman, all samples: ρ = {t.loc['All', 'spearman_rho']:.2f} "
                     f"(p = {t.loc['All', 'p_value']:.1g})\nAD only: ρ = {t.loc['AD only', 'spearman_rho']:.2f} "
                     f"(p = {t.loc['AD only', 'p_value']:.1g})", fontsize=9)
    axes[0].set_ylabel("Gene-set score\n(mean z-score, age, sex, cohort removed)")
    handles = [Line2D([], [], marker="o", ls="", color=ps.GROUP_COLORS[g], label=g) for g in ["Control", "AD"]]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Metabolic gene-set scores by Braak stage", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_braak_set_scores.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()

    res = load_de()
    qc = pd.read_csv(P3_DIR / "sample_qc.csv", index_col="sample")
    qc = qc[~qc["excluded"]]
    vst = pd.read_csv(P3_DIR / "vst_counts.tsv.gz", sep="\t", index_col="GeneID")
    vst_adj = remove_covariates(vst, qc)

    # same symmetric x-axis on every volcano plot
    xlim = float(np.ceil(res["log2FoldChange"].abs().max() * 1.05 * 2) / 2)

    shown = []
    for gene_set in GENE_SET_ORDER:
        fig_volcano(res, gene_set, xlim)
        n_sig = int((res[f"in_{gene_set}"] & res["significant"]).sum())
        genes = select_heatmap_genes(res, gene_set)
        if genes.empty:
            print(f"{gene_set}: no significant genes; heatmaps skipped")
            continue
        fig_heatmap(vst, qc, genes, gene_set, n_sig, f"02_heatmap_{gene_set}.png", "Expression z-score (VST)")
        fig_heatmap(vst_adj, qc, genes, gene_set, n_sig, f"03_heatmap_{gene_set}_covariate_adjusted.png",
                    "Expression z-score (age, sex, cohort removed)")
        shown.append(genes[["Symbol", "baseMean", "log2FoldChange", "padj"]].assign(gene_set=gene_set))
        print(f"{gene_set}: {n_sig} significant genes, {len(genes)} in heatmaps")

    pd.concat(shown)[["gene_set", "Symbol", "baseMean", "log2FoldChange", "padj"]].to_csv(OUT_DIR / "heatmap_genes.csv")

    # per-sample score of each gene set (all its genes) vs Braak stage; samples without a Braak score are left out
    staged = qc.dropna(subset=["braak_stage"])
    scores = staged[["group", "braak_stage"]].astype({"braak_stage": int})
    for gene_set in GENE_SET_ORDER:
        expr = vst_adj.loc[vst_adj.index.isin(res.index[res[f"in_{gene_set}"]]), staged.index]
        z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1), axis=0)
        scores[gene_set] = z.mean(axis=0)
    scores.to_csv(OUT_DIR / "braak_set_scores.csv", index_label="sample")
    rows = []
    for gene_set in GENE_SET_ORDER:
        for label, d in [("All", scores), ("AD only", scores[scores["group"] == "AD"])]:
            rho, p = stats.spearmanr(d["braak_stage"], d[gene_set])
            rows.append(dict(gene_set=gene_set, samples=label, n=len(d), spearman_rho=rho, p_value=p))
    trend = pd.DataFrame(rows)
    trend.to_csv(OUT_DIR / "braak_trend.csv", index=False)
    print(trend.round(4).to_string(index=False))
    fig_braak_scores(scores, trend)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
