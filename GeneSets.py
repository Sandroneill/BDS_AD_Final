"""Build the Phase 0 "metabolic fitness" gene sets as one table of Entrez GeneIDs (used in Phases 3 and 4).

Gene sets:
    MitoCarta3.0     all 1,136 human mitochondrial proteins (Rath et al. 2021, PMID 33174596)
    KEGG_OXPHOS      KEGG pathway hsa00190, Oxidative phosphorylation
    KEGG_Glycolysis  KEGG pathway hsa00010, Glycolysis / Gluconeogenesis

Sources (downloaded once into gene_sets/raw/, then reused):
    https://personal.broadinstitute.org/scalvo/MitoCarta3.0/Human.MitoCarta3.0.xls
    https://rest.kegg.jp/link/hsa/<pathway>   (KEGG REST API, free for academic use)

Output: gene_sets/metabolic_gene_sets.tsv  (columns: gene_set, GeneID, Symbol), long format.
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "gene_sets"
RAW_DIR = OUT_DIR / "raw"
OUT_FILE = OUT_DIR / "metabolic_gene_sets.tsv"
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


if __name__ == "__main__":
    main()
