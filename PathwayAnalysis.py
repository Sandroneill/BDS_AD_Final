"""Phase 4: gene-set and pathway analysis on GSE125583 differential expression.

Gene-set enrichment across the Phase 0 metabolic libraries (MitoCarta3.0, KEGG_OXPHOS, KEGG_Glycolysis):
preranked Gene-Set Enrichment Analysis with GSEApy (gseapy.prerank), genes ranked by the DESeq2
Wald statistic (`stat`) from Phase 3 (design ~ age + sex + cohort + group); N_PERM gene-set
permutations. Also run on each set's sub-pathways (MitoCarta MitoPathways, KEGG modules; see
GeneSets.py), plotted with gseapy.dotplot, one plot per gene set.

Inputs:
    results/phase3/de_all_genes.csv
    gene_sets/metabolic_gene_sets.tsv, gene_sets/metabolic_subpathways.tsv  (built by GeneSets.py if missing)

Outputs (results/phase4/):
    gsea_results.csv               GSEApy prerank results per gene set (ES, NES, nominal p, FDR q, leading edge)
    gsea_subpathways.csv           GSEApy prerank results for each gene set's sub-pathways
    significant_metabolic_genes.csv          significant DE genes (FDR < 0.05, |log2FC| >= log2 1.5) in any
                                             metabolic gene set, with set and sub-pathway membership
    significant_metabolic_genes_summary.csv  per-set counts of those genes (up/down in AD)
    figures/*.png                  one GSEA dot plot per gene set (sub-pathways)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gseapy
import GeneSets
import plot_style as ps

DATA_DIR = Path(__file__).resolve().parent
P3_DIR = DATA_DIR / "results" / "phase3"
OUT_DIR = DATA_DIR / "results" / "phase4"
FIG_DIR = OUT_DIR / "figures"

N_PERM = 2000
SEED = 0
SUB_MIN_SIZE = 3        # smallest sub-pathway tested (genes present in the ranking)
DOTPLOT_FDR = 0.05      # sub-pathways shown in the dot plots
DOTPLOT_TOP_TERMS = 15  # at most this many per plot (lowest FDR first)


def subpathway_gsea(ranked: pd.Series, subs: dict) -> pd.DataFrame:
    """GSEApy preranked GSEA of one gene set's sub-pathways. Returns res2d plus Count and GeneRatio."""
    pre = gseapy.prerank(rnk=ranked, gene_sets={k: [str(g) for g in v] for k, v in subs.items()},
                         min_size=SUB_MIN_SIZE, max_size=5000, permutation_num=N_PERM, seed=SEED, threads=4,
                         no_plot=True, outdir=None, verbose=False)
    d = pre.res2d.copy()
    d["Count"] = d["Tag %"].str.split("/").str[0].astype(int)            # leading-edge genes
    d["setSize"] = d["Tag %"].str.split("/").str[1].astype(int)
    d["GeneRatio"] = d["Count"] / d["setSize"]
    return d


def shared_nes_limit(sub_results: dict) -> float:
    """Symmetric x-limit shared by all sub-pathway dot plots: largest |NES| among the plotted (significant)
    sub-pathways, plus 15% padding, rounded up to the next 0.5."""
    nes = pd.concat([d.loc[d["FDR q-val"].astype(float) < DOTPLOT_FDR, "NES"].astype(float).abs()
                     for d in sub_results.values()])
    return float(np.ceil(nes.max() * 1.15 * 2) / 2)


def fig_subpathway_dotplot(d: pd.DataFrame, gene_set: str, fname: str, xlim: float):
    """GSEApy dot plot of one gene set's sub-pathways: x = NES (< 0 higher in Control, > 0 higher in AD),
    dot size = GeneRatio (share of the sub-pathway in the leading edge), color = -log10 FDR.
    Shows sub-pathways with FDR < DOTPLOT_FDR, at most DOTPLOT_TOP_TERMS. FDR = 0 (no permutation beat the
    observed score) is shown at the permutation floor 1/N_PERM."""
    d = d.copy()
    floor = 1 / N_PERM
    d["FDR q-val"] = d["FDR q-val"].astype(float).clip(lower=floor)
    n_sig = int((d["FDR q-val"] < DOTPLOT_FDR).sum())
    if n_sig == 0:
        print(f"{gene_set}: no sub-pathway with FDR < {DOTPLOT_FDR}; dot plot skipped")
        return
    n_show = min(n_sig, DOTPLOT_TOP_TERMS)
    ax = gseapy.dotplot(d, column="FDR q-val", title="", cutoff=DOTPLOT_FDR, top_term=DOTPLOT_TOP_TERMS, size=4,
                        figsize=(8, 0.75 * n_show + 3), cmap=ps.SEQUENTIAL_CMAP, wrap_width=55)
    ax.margins(y=0.6 / n_show + 0.05)  # keep the largest dots inside the axes
    ax.axvline(0, color=ps.INK_MUTED, ls="--", lw=1)
    ax.set_xlim(-xlim, xlim)  # same symmetric scale in every gene set's plot, centered on 0
    row_size = ax.get_yticklabels()[0].get_fontsize()
    ax.yaxis.set_tick_params(labelsize=row_size - 4)  # sub-pathway row labels 4 pt smaller than GSEApy's default
    top = f" (Top {n_show})" if n_sig > n_show else ""  # only some of the significant sub-pathways are shown
    ax.set_title(f"{gene_set} sub-pathways{top}: GSEA, AD vs Control (FDR < {DOTPLOT_FDR})", fontsize=11)
    # explanatory line under the x-axis label (offset in points, so it sits below the label at any figure size)
    ax.annotate("NES < 0 = higher in Control, NES > 0 = higher in AD", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -62),
                textcoords="offset points", ha="center", va="top", fontsize=10, color=ps.INK_SECONDARY)
    ax.figure.savefig(FIG_DIR / fname, bbox_inches="tight")
    plt.close(ax.figure)


def significant_gene_tables(de: pd.DataFrame, sets: dict, subpathways: dict):
    """Genes passing the Phase 3 DE filter (FDR < 0.05 and |log2FC| >= log2(1.5), column `significant`) that
    belong to at least one metabolic gene set, with their set and sub-pathway membership; plus a per-set count
    summary. Returns (genes table, summary table)."""
    sig = de[de["significant"]]
    rows = []
    for gid, r in sig.iterrows():
        member = {s: gid in set(ids) for s, ids in sets.items()}
        if not any(member.values()):
            continue
        row = {"GeneID": gid, "Symbol": r["Symbol"], "log2FoldChange": round(r["log2FoldChange"], 4),
               "padj": r["padj"], "direction": "Higher in AD" if r["log2FoldChange"] > 0 else "Higher in Control"}
        for s in sets:
            row[f"in_{s}"] = member[s]
            row[f"{s}_subpathways"] = "; ".join(sorted(sp for sp, ids in subpathways[s].items() if gid in ids))
        rows.append(row)
    genes = pd.DataFrame(rows).sort_values("padj")

    def counts(label, mask, tested):
        return dict(gene_set=label, genes_tested=int(tested), significant=int(mask.sum()),
                    pct_of_tested=round(100 * mask.sum() / tested, 1),
                    higher_in_AD=int((mask & (sig["log2FoldChange"] > 0)).sum()),
                    higher_in_Control=int((mask & (sig["log2FoldChange"] < 0)).sum()))
    summary = [counts(s, sig.index.isin(ids), de.index.isin(ids).sum()) for s, ids in sets.items()]
    any_set = de.index.isin({g for ids in sets.values() for g in ids})
    summary.append(counts("Any metabolic set", sig.index.isin(de.index[any_set]), any_set.sum()))
    summary.append(counts("All genes", np.ones(len(sig), bool), len(de)))
    return genes, pd.DataFrame(summary)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ps.apply()

    sets = GeneSets.load()
    subpathways = GeneSets.load_subpathways()

    # 1. Preranked GSEA (GSEApy) on DESeq2 Wald statistics (`stat`)
    de = pd.read_csv(P3_DIR / "de_all_genes.csv", index_col="GeneID")
    ranked = de["stat"].dropna()
    ranked.index = ranked.index.astype(str)
    pre = gseapy.prerank(rnk=ranked, gene_sets={k: [str(g) for g in v] for k, v in sets.items()},
                         min_size=5, max_size=5000, permutation_num=N_PERM, seed=SEED, threads=4,
                         no_plot=True, outdir=None, verbose=False)
    r = pre.res2d
    gsea_df = pd.DataFrame({
        "gene_set": r["Term"],
        "genes_in_set": r["Tag %"].str.split("/").str[1].astype(int),
        "leading_edge_genes": r["Tag %"].str.split("/").str[0].astype(int),
        "ES": r["ES"].astype(float).round(4),
        "NES": r["NES"].astype(float).round(4),
        "nominal_p": r["NOM p-val"].astype(float),   # 0 means p < 1/N_PERM
        "fdr_q": r["FDR q-val"].astype(float),
    })
    gsea_df.to_csv(OUT_DIR / "gsea_results.csv", index=False)

    # 1b. GSEA of each gene set's sub-pathways (MitoCarta MitoPathways, KEGG modules)
    sub_results = {}
    for set_name, subs in subpathways.items():
        sub_results[set_name] = subpathway_gsea(ranked, subs)
    sub_df = pd.concat([d.assign(gene_set=k) for k, d in sub_results.items()], ignore_index=True)
    sub_df = sub_df.rename(columns={"Term": "subpathway", "NOM p-val": "nominal_p", "FDR q-val": "fdr_q"})
    sub_df[["gene_set", "subpathway", "setSize", "Count", "GeneRatio", "ES", "NES", "nominal_p", "fdr_q",
            "Lead_genes"]].to_csv(OUT_DIR / "gsea_subpathways.csv", index=False)

    # 1c. Which significant DE genes fall into each metabolic gene set (and sub-pathway)
    sig_genes, sig_summary = significant_gene_tables(de, sets, subpathways)
    sig_genes.to_csv(OUT_DIR / "significant_metabolic_genes.csv", index=False)
    sig_summary.to_csv(OUT_DIR / "significant_metabolic_genes_summary.csv", index=False)
    print(sig_summary.to_string(index=False))

    # Figures
    nes_lim = shared_nes_limit(sub_results)
    for n, (set_name, d) in enumerate(sub_results.items(), start=1):
        fig_subpathway_dotplot(d, set_name, f"{n:02d}_gsea_dotplot_{set_name}.png", nes_lim)
    print(f"\nWrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()