"""Build the Phase 0 "metabolic fitness" gene sets as one table of Entrez GeneIDs (used in Phases 3 and 4).

Gene sets:
    MitoCarta3.0     all 1,136 human mitochondrial proteins (Rath et al. 2021, PMID 33174596)
    KEGG_OXPHOS      KEGG pathway hsa00190, Oxidative phosphorylation
    KEGG_Glycolysis  KEGG pathway hsa00010, Glycolysis / Gluconeogenesis

Sources (downloaded once into gene_sets/raw/, then reused):
    https://personal.broadinstitute.org/scalvo/MitoCarta3.0/Human.MitoCarta3.0.xls
    https://rest.kegg.jp/link/hsa/<pathway>   (KEGG REST API, free for academic use)

Sub-pathways of each set (used for the Phase 4 per-set dot plots):
    MitoCarta3.0     its MitoPathways (sheet "C MitoPathways"; nested, e.g. "OXPHOS > Complex I")
    KEGG sets        the KEGG modules of each pathway that have human genes (rest.kegg.jp/link/module/<map>
                     intersected with rest.kegg.jp/link/module/hsa), e.g. "Cytochrome c oxidase"

Outputs:
    gene_sets/metabolic_gene_sets.tsv     (columns: gene_set, GeneID, Symbol), long format
    gene_sets/metabolic_subpathways.tsv   (columns: gene_set, subpathway, GeneID), long format
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "gene_sets"
RAW_DIR = OUT_DIR / "raw"
OUT_FILE = OUT_DIR / "metabolic_gene_sets.tsv"
SUB_FILE = OUT_DIR / "metabolic_subpathways.tsv"
ANNOT_FILE = DATA_DIR / "results" / "phase1" / "gene_annotation.tsv"

MITOCARTA_URL = "https://personal.broadinstitute.org/scalvo/MitoCarta3.0/Human.MitoCarta3.0.xls"
KEGG_PATHWAYS = {"KEGG_OXPHOS": "hsa00190", "KEGG_Glycolysis": "hsa00010"}
GENE_SET_ORDER = ["MitoCarta3.0", "KEGG_OXPHOS", "KEGG_Glycolysis"]


def fetch(url, dest):
    """Download url to dest unless it is already there; return the local path."""
    if not dest.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
        print(f"Downloaded {url}")
    return dest


def mitocarta():
    path = fetch(MITOCARTA_URL, RAW_DIR / "Human.MitoCarta3.0.xls")
    df = pd.read_excel(path, sheet_name="A Human MitoCarta3.0", engine="calamine")
    ids = df["HumanGeneID"].astype(str).str.removesuffix(".0")
    # One entry (RP11_469A15.2) is listed by Ensembl ID instead of Entrez; translate any such IDs
    ensembl = ~ids.str.fullmatch(r"\d+")
    if ensembl.any():
        annot = pd.read_csv(ANNOT_FILE, sep="\t", usecols=["GeneID", "EnsemblGeneID"]).dropna()
        to_entrez = annot.drop_duplicates("EnsemblGeneID").set_index("EnsemblGeneID")["GeneID"].astype(str)
        ids[ensembl] = ids[ensembl].map(to_entrez)
        lost = df.loc[ensembl & ids.isna(), "Symbol"].tolist()
        if lost:
            print(f"MitoCarta3.0: dropped {lost} (Ensembl ID with no Entrez match)")
    return pd.DataFrame({"gene_set": "MitoCarta3.0", "GeneID": ids.dropna().astype(int)})


def kegg(name, pathway):
    path = fetch(f"https://rest.kegg.jp/link/hsa/{pathway}", RAW_DIR / f"kegg_{pathway}.tsv")
    links = pd.read_csv(path, sep="\t", header=None, names=["pathway", "gene"])
    ids = links["gene"].str.removeprefix("hsa:").astype(int)  # KEGG human gene IDs are Entrez GeneIDs
    return pd.DataFrame({"gene_set": name, "GeneID": ids})


def mitocarta_subpathways():
    """MitoPathways -> GeneIDs (symbols translated with MitoCarta's own Symbol -> HumanGeneID table)."""
    path = fetch(MITOCARTA_URL, RAW_DIR / "Human.MitoCarta3.0.xls")
    genes = pd.read_excel(path, sheet_name="A Human MitoCarta3.0", engine="calamine")
    genes = genes[genes["HumanGeneID"].astype(str).str.fullmatch(r"\d+(\.0)?")]
    to_id = genes.drop_duplicates("Symbol").set_index("Symbol")["HumanGeneID"].astype(float).astype(int)
    paths = pd.read_excel(path, sheet_name="C MitoPathways", engine="calamine").dropna(subset=["Genes"])
    rows = [(p, to_id[g.strip()]) for p, gl in zip(paths["MitoPathway"], paths["Genes"])
            for g in gl.split(",") if g.strip() in to_id.index]
    return pd.DataFrame(rows, columns=["subpathway", "GeneID"]).assign(gene_set="MitoCarta3.0")


def kegg_subpathways(name, pathway):
    """Human KEGG modules belonging to a KEGG pathway -> GeneIDs."""
    num = pathway.removeprefix("hsa")
    in_map = pd.read_csv(fetch(f"https://rest.kegg.jp/link/module/map{num}", RAW_DIR / f"kegg_modules_map{num}.tsv"),
                         sep="\t", header=None, names=["map", "module"])["module"].str.removeprefix("md:")
    hsa = pd.read_csv(fetch("https://rest.kegg.jp/link/module/hsa", RAW_DIR / "kegg_modules_hsa.tsv"),
                      sep="\t", header=None, names=["gene", "module"])
    hsa["module"] = hsa["module"].str.removeprefix("md:hsa_")
    names = pd.read_csv(fetch("https://rest.kegg.jp/list/module", RAW_DIR / "kegg_module_list.tsv"),
                        sep="\t", header=None, names=["module", "title"]).set_index("module")["title"]
    hsa = hsa[hsa["module"].isin(set(in_map))]
    return pd.DataFrame({"gene_set": name,
                         "subpathway": hsa["module"].map(lambda m: f"{names.get(m, m)} ({m})"),
                         "GeneID": hsa["gene"].str.removeprefix("hsa:").astype(int)})


def build_subpathways():
    subs = pd.concat([mitocarta_subpathways()] + [kegg_subpathways(n, p) for n, p in KEGG_PATHWAYS.items()],
                     ignore_index=True)
    return subs[["gene_set", "subpathway", "GeneID"]].drop_duplicates()


def load_subpathways():
    """{set name: {sub-pathway: list of GeneIDs}}; builds the table first if needed."""
    if not SUB_FILE.exists():
        main()
    df = pd.read_csv(SUB_FILE, sep="\t")
    return {s: {sp: g["GeneID"].tolist() for sp, g in df[df["gene_set"] == s].groupby("subpathway")}
            for s in GENE_SET_ORDER}


def build():
    sets = pd.concat([mitocarta()] + [kegg(n, p) for n, p in KEGG_PATHWAYS.items()], ignore_index=True)
    sets = sets.drop_duplicates()
    symbols = pd.read_csv(ANNOT_FILE, sep="\t", index_col="GeneID", usecols=["GeneID", "Symbol"])["Symbol"]
    sets["Symbol"] = sets["GeneID"].map(symbols)
    return sets


def load():
    """Gene sets as {set name: list of GeneIDs}; builds the table first if needed."""
    if not OUT_FILE.exists():
        main()
    df = pd.read_csv(OUT_FILE, sep="\t")
    return {s: df.loc[df["gene_set"] == s, "GeneID"].tolist() for s in GENE_SET_ORDER}


def main():
    sets = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sets.to_csv(OUT_FILE, sep="\t", index=False)
    print(sets.groupby("gene_set", sort=False).agg(genes=("GeneID", "size"),
                                                   not_in_annotation=("Symbol", lambda s: s.isna().sum())))
    print(f"Wrote {OUT_FILE}")
    subs = build_subpathways()
    subs.to_csv(SUB_FILE, sep="\t", index=False)
    print(subs.groupby("gene_set", sort=False)["subpathway"].nunique().rename("subpathways").to_string())
    print(f"Wrote {SUB_FILE}")


if __name__ == "__main__":
    main()
