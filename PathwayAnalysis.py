"""Phase 4: gene-set and pathway analysis (Role C) on GSE125583 differential expression and VST counts.

Runs two complementary gene-set analyses across the Phase 0 metabolic libraries
(MitoCarta3.0, KEGG_OXPHOS, KEGG_Glycolysis):
  1. Ranked Gene-Set Enrichment Analysis (GSEA / prerank) ranked by the DESeq2 Wald statistic
     (`stat`) from both the `base` and `neuron_adj` models.
  2. Per-sample pathway scoring (ssGSEA-style rank enrichment on VST expression from the `base`
     model), testing AD vs. Control differences (Mann-Whitney U) and correlation with Braak stage
     and neuronal marker score.
  3. Sensitivity analysis comparing `base` vs. `neuron_adj` enrichment and leave-one-study-out
     (`new` vs. `also_GSE95587` sub-cohorts) per-sample pathway score shifts.

Inputs:
    results/phase2/sample_qc.csv
    results/phase3/{de_base_all_genes.csv, de_neuron_adj_all_genes.csv, vst_counts.tsv.gz}
    gene_sets/metabolic_gene_sets.tsv  (built by GeneSets.py if missing)

Outputs (results/phase4/):
    gsea_results.csv               ranked enrichment (ES, NES, p-value, BH q-value) across models & gene sets
    sample_pathway_scores.csv      per-sample ssGSEA-style scores for retained samples
    pathway_group_tests.csv        AD vs Control and Braak correlation tests on per-sample scores
    sensitivity_analysis.csv       robustness across neuron adjustment and GSE95587 sub-cohorts
    phase4_summary.txt             plain-text summary of key numbers for reporting
    figures/*.png                  enrichment curves, NES dot plot, and per-sample score boxplots
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import GeneSets
import plot_style as ps

DATA_DIR = Path(__file__).resolve().parent
P2_DIR = DATA_DIR / "results" / "phase2"
P3_DIR = DATA_DIR / "results" / "phase3"
OUT_DIR = DATA_DIR / "results" / "phase4"
FIG_DIR = OUT_DIR / "figures"

N_PERM = 2000
SEED = 0
SET_COLORS = {
    "MitoCarta3.0": "#1baf7a",
    "KEGG_OXPHOS": "#6250d6",
    "KEGG_Glycolysis": "#e87ba4",
}


def run_prerank_gsea(ranked_stats: pd.Series, gene_set_ids: list[int], n_perm: int = N_PERM, seed: int = SEED):
    """Weighted Kolmogorov-Smirnov preranked GSEA (Subramanian et al. 2005) on DESeq2 Wald statistics."""
    s = ranked_stats.dropna().sort_values(ascending=False)
    genes = s.index.to_numpy()
    weights = np.abs(s.to_numpy())
    n_total = len(genes)

    in_set = np.isin(genes, gene_set_ids)
    n_hit = int(in_set.sum())
    n_miss = n_total - n_hit
    if n_hit == 0 or n_miss == 0:
        return dict(genes_in_set=n_hit, ES=np.nan, NES=np.nan, p_value=np.nan, running_es=np.zeros(n_total), hit_idx=np.array([]))

    hit_w = weights * in_set
    norm_hit = hit_w.sum()
    step = np.where(in_set, hit_w / norm_hit, -1.0 / n_miss)
    running_es = np.cumsum(step)

    max_es = running_es.max()
    min_es = running_es.min()
    es = max_es if abs(max_es) >= abs(min_es) else min_es

    rng = np.random.default_rng(seed)
    perm_es = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        perm_hits = rng.choice(n_total, size=n_hit, replace=False)
        perm_mask = np.zeros(n_total, dtype=bool)
        perm_mask[perm_hits] = True
        p_hit_w = weights * perm_mask
        p_step = np.where(perm_mask, p_hit_w / p_hit_w.sum(), -1.0 / n_miss)
        p_run = np.cumsum(p_step)
        p_max, p_min = p_run.max(), p_run.min()
        perm_es[i] = p_max if abs(p_max) >= abs(p_min) else p_min

    if es >= 0:
        pos = perm_es[perm_es >= 0]
        nes = es / pos.mean() if len(pos) and pos.mean() > 0 else np.nan
        pval = (np.sum(pos >= es) + 1) / (len(pos) + 1)
    else:
        neg = perm_es[perm_es < 0]
        nes = -es / neg.mean() if len(neg) and neg.mean() < 0 else np.nan
        pval = (np.sum(neg <= es) + 1) / (len(neg) + 1)

    return dict(
        genes_in_set=n_hit,
        ES=float(es),
        NES=float(nes),
        p_value=float(pval),
        running_es=running_es,
        hit_idx=np.flatnonzero(in_set),
    )


def compute_ssgsea_scores(vst: pd.DataFrame, sets: dict[str, list[int]], alpha: float = 0.25) -> pd.DataFrame:
    """Per-sample ssGSEA rank-weighted enrichment scores (Barbie et al. 2009) from VST expression."""
    ranks = vst.rank(axis=0, ascending=True, method="average")
    n_genes = len(vst)
    scores = {}
    for set_name, ids in sets.items():
        in_set = vst.index.isin(ids)
        if in_set.sum() == 0:
            scores[set_name] = np.nan
            continue
        w = np.power(ranks.values, alpha)
        order = np.argsort(-ranks.values, axis=0)
        in_sorted = in_set[order]
        w_sorted = np.take_along_axis(w, order, axis=0)
        hit_contrib = np.where(in_sorted, w_sorted, 0.0)
        hit_cdf = np.cumsum(hit_contrib, axis=0) / np.sum(hit_contrib, axis=0, keepdims=True)
        miss_cdf = np.cumsum(~in_sorted, axis=0) / (~in_set).sum()
        es = np.sum(hit_cdf - miss_cdf, axis=0) / n_genes
        scores[set_name] = es
    return pd.DataFrame(scores, index=vst.columns)


def fig_gsea_running(curves: dict, gsea_df: pd.DataFrame):
    models = ["base", "neuron_adj"]
    set_names = list(SET_COLORS.keys())
    fig, axes = plt.subplots(len(models), len(set_names), figsize=(4.2 * len(set_names), 3.3 * len(models)), sharey="row")
    for r, model in enumerate(models):
        for c, s in enumerate(set_names):
            ax = axes[r, c]
            info = curves[(model, s)]
            row = gsea_df[(gsea_df["model"] == model) & (gsea_df["gene_set"] == s)].iloc[0]
            run_es = info["running_es"]
            ax.plot(np.arange(len(run_es)), run_es, color=SET_COLORS[s], lw=1.8)
            ax.axhline(0, color=ps.AXIS, lw=0.8)
            for h in info["hit_idx"]:
                ax.axvline(h, ymin=0.0, ymax=0.08, color=ps.INK, alpha=0.25, lw=0.4)
            ax.set_title(f"{s} ({model})\nNES={row['NES']:.2f}, q={row['q_value_BH']:.2g}", fontsize=8.5)
            if c == 0:
                ax.set_ylabel("Running Enrichment Score")
            if r == len(models) - 1:
                ax.set_xlabel("Gene rank (DESeq2 Wald stat)")
    fig.suptitle("Preranked GSEA running enrichment across metabolic gene sets", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_gsea_enrichment_curves.png")
    plt.close(fig)


def fig_nes_dotplot(gsea_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    y_map = {s: i for i, s in enumerate(SET_COLORS.keys())}
    offsets = {"base": -0.12, "neuron_adj": 0.12}
    markers = {"base": "o", "neuron_adj": "s"}
    for model in ["base", "neuron_adj"]:
        sub = gsea_df[gsea_df["model"] == model]
        ys = [y_map[s] + offsets[model] for s in sub["gene_set"]]
        sizes = np.clip(-np.log10(sub["q_value_BH"].clip(lower=1e-6)) * 45, 35, 220)
        ax.scatter(
            sub["NES"],
            ys,
            s=sizes,
            c=[SET_COLORS[s] for s in sub["gene_set"]],
            marker=markers[model],
            edgecolors=ps.INK,
            linewidths=0.8,
            label=f"{model} model",
        )
    ax.axvline(0, color=ps.INK_MUTED, ls="--", lw=1)
    ax.set_yticks(list(y_map.values()), list(y_map.keys()))
    ax.set_xlabel("Normalized Enrichment Score (NES; AD vs Control)")
    ax.set_title("Pathway NES comparison: base vs. neuron-adjusted models")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_pathway_nes_dotplot.png")
    plt.close(fig)


def fig_sample_score_boxplots(df: pd.DataFrame, group_tests: pd.DataFrame):
    set_names = list(SET_COLORS.keys())
    fig, axes = plt.subplots(1, len(set_names), figsize=(4.0 * len(set_names), 3.6))
    rng = np.random.default_rng(SEED)
    for ax, s in zip(axes, set_names):
        data = [df.loc[df["group"] == g, s].dropna() for g in ["Control", "AD"]]
        ax.boxplot(
            data,
            positions=[0, 1],
            widths=0.5,
            showfliers=False,
            medianprops=dict(color=ps.INK, lw=1.5),
            boxprops=dict(color=ps.INK_MUTED),
            whiskerprops=dict(color=ps.INK_MUTED),
            capprops=dict(color=ps.INK_MUTED),
        )
        for i, (g, d) in enumerate(zip(["Control", "AD"], data)):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=9, color=ps.GROUP_COLORS[g], alpha=0.65, linewidths=0)
        q = group_tests.set_index("gene_set").loc[s, "q_value_BH"]
        ax.set_xticks([0, 1], ["Control", "AD"])
        ax.set_title(f"{s}\nAD vs Control q = {q:.2g}")
    axes[0].set_ylabel("Per-sample ssGSEA enrichment score")
    fig.suptitle("Per-sample metabolic pathway scores by diagnosis (VST expression)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_pathway_scores_by_group.png")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()

    sets = GeneSets.load()
    qc = pd.read_csv(P2_DIR / "sample_qc.csv", index_col="sample")
    qc = qc[~qc["excluded"]].copy()

    # 1. Ranked GSEA on DESeq2 Wald statistics (`stat`)
    gsea_rows = []
    curves = {}
    for model in ["base", "neuron_adj"]:
        de = pd.read_csv(P3_DIR / f"de_{model}_all_genes.csv", index_col="GeneID")
        ranked = de["stat"].dropna()
        for set_name, ids in sets.items():
            res = run_prerank_gsea(ranked, ids, n_perm=N_PERM, seed=SEED)
            curves[(model, set_name)] = res
            gsea_rows.append({
                "model": model,
                "gene_set": set_name,
                "genes_in_set": res["genes_in_set"],
                "ES": round(res["ES"], 4),
                "NES": round(res["NES"], 4),
                "p_value": res["p_value"],
            })

    gsea_df = pd.DataFrame(gsea_rows)
    gsea_df["q_value_BH"] = multipletests(gsea_df["p_value"], method="fdr_bh")[1]
    gsea_df.to_csv(OUT_DIR / "gsea_results.csv", index=False)

    # 2. Per-sample ssGSEA scores from Phase 3 VST counts
    vst = pd.read_csv(P3_DIR / "vst_counts.tsv.gz", sep="\t", index_col="GeneID")
    common = qc.index.intersection(vst.columns)
    qc = qc.loc[common]
    vst = vst[common]

    scores = compute_ssgsea_scores(vst, sets)
    sample_df = qc[["group", "age", "sex", "braak", "braak_stage", "in_GSE95587", "score_Neuron"]].join(scores)
    sample_df.to_csv(OUT_DIR / "sample_pathway_scores.csv", index_label="sample")

    group_rows = []
    for s in sets:
        ctl = sample_df.loc[sample_df["group"] == "Control", s].dropna()
        ad = sample_df.loc[sample_df["group"] == "AD", s].dropna()
        pval = stats.mannwhitneyu(ad, ctl).pvalue
        braak_ok = sample_df[["braak_stage", s]].dropna()
        rho_braak, p_braak = stats.spearmanr(braak_ok["braak_stage"], braak_ok[s])
        rho_neu, p_neu = stats.spearmanr(sample_df["score_Neuron"], sample_df[s])
        group_rows.append({
            "gene_set": s,
            "control_median": round(float(ctl.median()), 4),
            "ad_median": round(float(ad.median()), 4),
            "diff_median_AD_minus_Control": round(float(ad.median() - ctl.median()), 4),
            "p_value": float(pval),
            "spearman_braak_rho": round(float(rho_braak), 4),
            "spearman_braak_p": float(p_braak),
            "spearman_neuron_rho": round(float(rho_neu), 4),
            "spearman_neuron_p": float(p_neu),
        })
    group_df = pd.DataFrame(group_rows)
    group_df["q_value_BH"] = multipletests(group_df["p_value"], method="fdr_bh")[1]
    group_df.to_csv(OUT_DIR / "pathway_group_tests.csv", index=False)

    # 3. Sensitivity analysis: sub-cohort stability (new in GSE125583 vs also in GSE95587)
    sens_rows = []
    for cohort_flag, label in [(False, "new_in_GSE125583"), (True, "also_in_GSE95587")]:
        sub = sample_df[sample_df["in_GSE95587"] == cohort_flag]
        for s in sets:
            ctl = sub.loc[sub["group"] == "Control", s].dropna()
            ad = sub.loc[sub["group"] == "AD", s].dropna()
            pval = stats.mannwhitneyu(ad, ctl).pvalue
            sens_rows.append({
                "subcohort": label,
                "n_control": len(ctl),
                "n_AD": len(ad),
                "gene_set": s,
                "diff_median_AD_minus_Control": round(float(ad.median() - ctl.median()), 4),
                "p_value": float(pval),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df["q_value_BH"] = multipletests(sens_df["p_value"], method="fdr_bh")[1]
    sens_df.to_csv(OUT_DIR / "sensitivity_analysis.csv", index=False)

    # Figures
    fig_gsea_running(curves, gsea_df)
    fig_nes_dotplot(gsea_df)
    fig_sample_score_boxplots(sample_df, group_df)

    lines = [
        "Phase 4: Gene-Set & Pathway Analysis Summary (Role C)",
        "",
        "1. Preranked GSEA (DESeq2 Wald statistic):",
        gsea_df.to_string(index=False),
        "",
        "2. Per-Sample ssGSEA Scores (AD vs Control, Braak, Neuron Score):",
        group_df.to_string(index=False),
        "",
        "3. Sub-Cohort Sensitivity Analysis (GSE95587 Overlap):",
        sens_df.to_string(index=False),
    ]
    (OUT_DIR / "phase4_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()