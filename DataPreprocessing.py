"""Phase 1: build the GSE125583 sample metadata, raw-count matrix and gene annotation, and save them.

Inputs (in the repo folder):
    GSE125583_family.soft                      GEO SOFT file (sample metadata)
    GSE125583_raw_counts_GRCh38.p13_NCBI.tsv   NCBI raw counts, genes (Entrez GeneID) x samples (GSM)
    Human.GRCh38.p13.annot.tsv                 NCBI gene annotation for the same GeneIDs

Outputs (results/phase1/):
    metadata.csv          one row per sample (index = GSM ID)
    counts_raw.tsv.gz     raw counts, genes (rows, GeneID) x samples (columns, GSM ID)
    gene_annotation.tsv   GeneID -> Symbol, gene type, Ensembl ID, chromosome
"""
from pathlib import Path

import GEOparse
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent  # folder this script lives in, so it runs from any working directory
SOFT_FILE = DATA_DIR / "GSE125583_family.soft"
COUNTS_FILE = DATA_DIR / "GSE125583_raw_counts_GRCh38.p13_NCBI.tsv"
ANNOT_FILE = DATA_DIR / "Human.GRCh38.p13.annot.tsv"
OUT_DIR = DATA_DIR / "results" / "phase1"

BRAAK_STAGES = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
# RefSeq accessions of the sex chromosomes and the mitochondrial genome in GRCh38
CHROM_NAMES = {"NC_000023.11": "X", "NC_000024.10": "Y", "NC_012920.1": "MT"}


def load_phenotypes(soft_path):
    """Parse the SOFT file and return GEOparse's per-sample metadata table (index = GSM ID)."""
    gse = GEOparse.get_GEO(filepath=str(soft_path), silent=True)  # filepath= parses a local file instead of downloading
    # phenotype_data has one row per GSM; each "key: value" characteristic becomes
    # a column named "characteristics_ch1.<position>.<key>", e.g. "characteristics_ch1.3.age"
    return gse.phenotype_data


def clean_metadata(pheno):
    """Reduce GEOparse's wide phenotype table to the analysis columns, with tidy names and types.

    Samples missing age, sex or diagnosis are dropped (only GSM3577605, which is NA for all three).
    A missing Braak score is kept as NaN because Braak is not used as a model covariate.
    """
    meta = pheno[[
        "characteristics_ch1.1.case id",
        "characteristics_ch1.2.diagnosis",
        "characteristics_ch1.3.age",
        "characteristics_ch1.4.Sex",
        "characteristics_ch1.5.braak.score",
        "description",
    ]].copy()
    meta.columns = ["case_id", "diagnosis", "age", "sex", "braak", "description"]
    meta = meta.replace("NA", pd.NA)  # GEO writes missing values as the literal string "NA"

    required = ["age", "sex", "diagnosis"]
    missing = meta[required].isna().any(axis=1)
    if missing.any():
        print(f"Dropping samples missing {required}: {list(meta.index[missing])}")
    meta = meta[~missing]

    meta["age"] = pd.to_numeric(meta["age"])
    meta["group"] = pd.Categorical(
        meta["diagnosis"].map({"Alzheimer's disease": "AD", "control": "Control"}),
        categories=["Control", "AD"],  # Control first = reference level for later models
    )
    meta["braak_stage"] = meta["braak"].map(BRAAK_STAGES).astype("Int64")
    # "repeated in GSE95587: GSM2516875" -> subject was also sequenced in the earlier GSE95587 cohort
    # (from a different tissue block). Used in Phase 3 as a within-study batch proxy (model covariate).
    meta["in_GSE95587"] = ~meta["description"].str.endswith(": NA")
    return meta.drop(columns="description")


def load_counts(counts_path):
    """Read the gene x sample count matrix (index = Entrez GeneID, columns = GSM IDs)."""
    return pd.read_csv(counts_path, sep="\t", index_col="GeneID")


def load_annotation(annot_path, gene_ids):
    """Gene annotation for the GeneIDs in the count matrix, in the same order."""
    cols = ["GeneID", "Symbol", "Description", "GeneType", "EnsemblGeneID", "ChrAcc"]
    annot = pd.read_csv(annot_path, sep="\t", index_col="GeneID", usecols=cols, dtype={"EnsemblGeneID": str})
    annot["chromosome"] = annot["ChrAcc"].map(CHROM_NAMES).fillna("autosome/other")
    missing = gene_ids.difference(annot.index)
    if len(missing):
        print(f"{len(missing)} count-matrix genes have no annotation")
    return annot.reindex(gene_ids)


def build_dataset():
    """Return (metadata, counts, annotation) restricted to samples present in both metadata and counts."""
    meta = clean_metadata(load_phenotypes(SOFT_FILE))
    counts = load_counts(COUNTS_FILE)

    only_meta = meta.index.difference(counts.columns)
    only_counts = counts.columns.difference(meta.index)
    if len(only_meta) or len(only_counts):
        print(f"Unmatched samples - metadata only: {list(only_meta)}, counts only: {list(only_counts)}")
    samples = meta.index.intersection(counts.columns, sort=False)
    meta, counts = meta.loc[samples], counts[samples]

    annot = load_annotation(ANNOT_FILE, counts.index)
    return meta, counts, annot


if __name__ == "__main__":
    meta, counts, annot = build_dataset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT_DIR / "metadata.csv", index_label="sample")
    counts.to_csv(OUT_DIR / "counts_raw.tsv.gz", sep="\t")
    annot.to_csv(OUT_DIR / "gene_annotation.tsv", sep="\t")

    print(f"Samples: {len(meta)} {meta['group'].value_counts().to_dict()}; genes: {len(counts)}")
    print(f"Metadata NAs per column: {meta.isna().sum()[lambda s: s > 0].to_dict() or 'none'}")
    print(f"Wrote outputs to {OUT_DIR}")
