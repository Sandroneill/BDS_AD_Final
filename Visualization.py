"""Phase 5: figures for the report (role D).

Makes a volcano plot and two heatmaps of the metabolic genes.
Needs the outputs of QC_Cleanup.py and DifferentialExpression.py.

Inputs:
    results/phase2/sample_qc.csv
    results/phase3/de_base_all_genes.csv
    results/phase3/de_neuron_adj_all_genes.csv
    results/phase3/vst_counts.tsv.gz
Outputs (results/phase5/):
    figures/01_volcano_metabolic.png
    figures/02_heatmap_metabolic.png
    figures/02b_heatmap_metabolic_neuron_adjusted.png
    heatmap_genes.csv
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_style as ps
from DifferentialExpression import ALPHA, SET_COLORS

DATA_DIR = Path(__file__).resolve().parent
P2_DIR = DATA_DIR / "results" / "phase2"
P3_DIR = DATA_DIR / "results" / "phase3"
OUT_DIR = DATA_DIR / "results" / "phase5"
FIG_DIR = OUT_DIR / "figures"

MODELS = {"base": "Base model", "neuron_adj": "Neuron-adjusted model"}
# if a gene is in more than one set, color it by the first set in this list
SET_PRIORITY = ["KEGG_OXPHOS", "KEGG_Glycolysis", "MitoCarta3.0"]
N_LABELS = 8          # genes labeled on each volcano panel
N_HEATMAP_GENES = 40  # genes shown in the heatmap
Z_CLIP = 2.5          # color scale limit for the z-scores


def load_de(name):
    res = pd.read_csv(P3_DIR / f"de_{name}_all_genes.csv", index_col="GeneID")
    res["primary_set"] = None
    for s in reversed(SET_PRIORITY):  # go in reverse so the first set in the list wins
        res.loc[res[f"in_{s}"], "primary_set"] = s
    return res


# volcano plot
def fig_volcano(results):
    fig, axes = plt.subplots(1, len(results), figsize=ps.DOUBLE_COL, sharex=True, sharey=True)
    ymax = max((-np.log10(r["padj"].dropna().clip(lower=1e-300))).max() for r in results.values())
    for ax, (name, res) in zip(axes, results.items()):
        res = res.dropna(subset=["padj"])
        x, y = res["log2FC_shrunk"], -np.log10(res["padj"].clip(lower=1e-300))
        other = res["primary_set"].isna()
        ax.scatter(x[other], y[other], s=2, color=ps.INK_MUTED, alpha=0.25, linewidths=0, rasterized=True)
        for s in reversed(SET_PRIORITY):  # draw MitoCarta first so the smaller sets show on top
            m = res["primary_set"] == s
            ax.scatter(x[m], y[m], s=7, color=SET_COLORS[s], alpha=0.8, linewidths=0)
        ax.axhline(-np.log10(ALPHA), color=ps.INK_SECONDARY, ls="--", lw=0.8)
        ax.axvline(0, color=ps.AXIS, lw=0.8)

        metab = res[~other]
        sig = metab["padj"] < ALPHA
        n_down = (sig & (metab["log2FoldChange"] < 0)).sum()
        n_up = (sig & (metab["log2FoldChange"] > 0)).sum()
        ax.set_title(f"{MODELS[name]}\nMetabolic genes FDR < {ALPHA}: {n_down} down, {n_up} up in AD")
        # label the top genes on the left side so the labels don't overlap
        top = metab.nsmallest(N_LABELS, "padj")
        for i, (gid, row) in enumerate(top.iterrows()):
            ax.annotate(row["Symbol"], (row["log2FC_shrunk"], -np.log10(row["padj"])),
                        xytext=(-1.25, ymax * (0.95 - 0.055 * i)), textcoords="data", fontsize=6.5, color=ps.INK,
                        ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", color=ps.INK_MUTED, lw=0.5, shrinkA=1, shrinkB=2))
        ax.set_xlabel("Shrunken log2 fold change (AD / Control)")
        ax.set_ylim(0, ymax * 1.08)
    axes[0].set_ylabel("−log10 adjusted p-value")

    handles = [Line2D([], [], marker="o", ls="", color=SET_COLORS[s], label=s) for s in SET_PRIORITY]
    handles += [Line2D([], [], marker="o", ls="", color=ps.INK_MUTED, alpha=0.5, label="Other genes"),
                Line2D([], [], ls="--", color=ps.INK_SECONDARY, lw=0.8, label=f"FDR = {ALPHA}")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Differential expression, AD vs Control: metabolic genes highlighted", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_volcano_metabolic.png")
    plt.close(fig)


# heatmaps
def select_heatmap_genes(res):
    """Most significant metabolic genes in the neuron-adjusted model."""
    metab = res[res["primary_set"].notna() & (res["padj"] < ALPHA)]
    top = metab.nsmallest(N_HEATMAP_GENES, "padj")
    return top.sort_values("log2FoldChange")  # biggest decrease in AD at the top


def remove_covariates(vst, qc):
    """Remove the age, sex, cohort and neuron score effects from the expression values.

    Only used for the second heatmap. The AD vs control difference is kept.
    """
    z = lambda x: (x - x.mean()) / x.std()
    X = np.column_stack([
        np.ones(len(qc)),
        (qc["group"] == "AD").astype(float),
        z(qc["age"]),
        (qc["sex"] == "M").astype(float),
        qc["in_GSE95587"].astype(float),
        z(qc["score_Neuron"]),
    ])
    Y = vst[qc.index].to_numpy().T                      # rows are samples
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    adjusted = Y - X[:, 2:] @ beta[2:]                  # subtract everything except the intercept and group
    return pd.DataFrame(adjusted.T, index=vst.index, columns=qc.index)


def fig_heatmap(vst, qc, genes, filename, value_label, subtitle):
    # controls first, then AD, sorted by neuron score inside each group
    qc = (qc.assign(_order=qc["group"].map({"Control": 0, "AD": 1}))
            .sort_values(["_order", "score_Neuron"], ascending=[True, False]))
    expr = vst.loc[genes.index, qc.index]
    z = expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1), axis=0).clip(-Z_CLIP, Z_CLIP)

    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.35, 0.35, 12], width_ratios=[0.25, 12, 0.25],
                          hspace=0.06, wspace=0.03)
    ax_grp, ax_neu = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    ax_set, ax_hm, ax_cb = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1]), fig.add_subplot(gs[2, 2])

    # color bars on top for diagnosis and neuron score
    grp_rgb = np.array([[matplotlib.colors.to_rgb(ps.GROUP_COLORS[g]) for g in qc["group"]]])
    ax_grp.imshow(grp_rgb, aspect="auto", interpolation="nearest")
    ax_neu.imshow(qc["score_Neuron"].to_numpy()[None, :], aspect="auto", cmap=ps.SEQUENTIAL_CMAP, interpolation="nearest")
    for ax, label in [(ax_grp, "Diagnosis"), (ax_neu, "Neuronal score")]:
        ax.set_xticks([])
        ax.set_yticks([0])
        ax.set_yticklabels([label])
        ax.yaxis.tick_right()
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # color bar on the left for the gene set
    set_rgb = np.array([[matplotlib.colors.to_rgb(SET_COLORS[s])] for s in genes["primary_set"]])
    ax_set.imshow(set_rgb, aspect="auto", interpolation="nearest")
    ax_set.set_xticks([])
    ax_set.set_yticks(range(len(genes)))
    ax_set.set_yticklabels(genes["Symbol"], fontsize=6.5)
    ax_set.grid(False)

    im = ax_hm.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-Z_CLIP, vmax=Z_CLIP, interpolation="nearest")
    n_ctrl = (qc["group"] == "Control").sum()
    for ax in (ax_grp, ax_neu, ax_hm):
        ax.axvline(n_ctrl - 0.5, color=ps.INK, lw=1)
    ax_hm.set_yticks([])
    ax_hm.set_xticks([n_ctrl / 2, n_ctrl + (len(qc) - n_ctrl) / 2])
    ax_hm.set_xticklabels([f"Control (n={n_ctrl})", f"AD (n={len(qc) - n_ctrl})"])
    ax_hm.tick_params(axis="x", length=0)
    ax_hm.grid(False)
    for ax in (ax_set, ax_hm):
        for spine in ax.spines.values():
            spine.set_visible(False)

    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label(value_label)
    cb.outline.set_visible(False)

    present = [s for s in SET_PRIORITY if (genes["primary_set"] == s).any()]
    handles = [Patch(color=SET_COLORS[s], label=s) for s in present]
    handles += [Patch(color=ps.GROUP_COLORS[g], label=g) for g in ["Control", "AD"]]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Top {len(genes)} metabolic genes (neuron-adjusted model, FDR < {ALPHA})\n{subtitle}",
                 fontweight="bold")
    fig.subplots_adjust(bottom=0.1, top=0.91)
    fig.savefig(FIG_DIR / filename)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()

    results = {name: load_de(name) for name in MODELS}
    qc = pd.read_csv(P2_DIR / "sample_qc.csv", index_col="sample")
    qc = qc[~qc["excluded"]]
    vst = pd.read_csv(P3_DIR / "vst_counts.tsv.gz", sep="\t", index_col="GeneID")

    fig_volcano(results)

    genes = select_heatmap_genes(results["neuron_adj"])
    genes = genes.join(results["base"][["log2FoldChange", "padj"]].add_suffix("_base"))
    fig_heatmap(vst, qc, genes, "02_heatmap_metabolic.png", "Expression z-score (VST)",
                "VST expression; samples sorted by neuronal score within group")
    fig_heatmap(remove_covariates(vst, qc), qc, genes, "02b_heatmap_metabolic_neuron_adjusted.png",
                "Adjusted expression z-score",
                "Age, sex, cohort and neuronal-score effects removed; samples sorted by neuronal score within group")
    cols = ["Symbol", "primary_set", "baseMean", "log2FoldChange", "padj", "log2FoldChange_base", "padj_base"]
    genes[cols].to_csv(OUT_DIR / "heatmap_genes.csv")

    print(f"Heatmap genes by set: {genes['primary_set'].value_counts().to_dict()}")
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
