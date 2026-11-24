"""Join GEO SOFT sample metadata onto the GSE125583 raw-count matrix, one row per sample."""
from pathlib import Path

import GEOparse
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent  # new: folder this script lives in, so it runs from any working directory
SOFT_FILE = DATA_DIR / "GSE125583_family.soft"
COUNTS_FILE = DATA_DIR / "GSE125583_raw_counts_GRCh38.p13_NCBI.tsv"


def load_phenotypes(soft_path):
    """Parse the SOFT file and return GEOparse's per-sample metadata table (index = GSM ID)."""
    gse = GEOparse.get_GEO(filepath=str(soft_path), silent=True)  # new: filepath= parses a local file instead of downloading
    # new: phenotype_data has one row per GSM; each "key: value" characteristic becomes
    # a column named "characteristics_ch1.<position>.<key>", e.g. "characteristics_ch1.3.age"
    return gse.phenotype_data


def clean_metadata(pheno):
    """Reduce GEOparse's wide phenotype table to the analysis columns, with tidy names and types.
    Input columns of interest: "title", "characteristics_ch1.0.tissue", "characteristics_ch1.1.case id",
    "characteristics_ch1.2.diagnosis", "characteristics_ch1.3.age", "characteristics_ch1.4.Sex",
    "characteristics_ch1.5.braak.score". Index is the GSM ID; keep it.
    """
    cleanMdata = pheno[["characteristics_ch1.3.age", "characteristics_ch1.4.Sex", "characteristics_ch1.2.diagnosis"]]
    cleanMdata.columns = ['age', 'sex', 'diagnosis']
    cleanMdata = cleanMdata[~cleanMdata.isin(['NA']).any(axis = 1)] #remove NA values, dropna() doesn't work so has to be literally specified
    cleanMdata['age'] = pd.to_numeric(cleanMdata['age'])
    return cleanMdata


def load_counts(counts_path):
    """Read the gene x sample count matrix and flip it to sample x gene."""
    counts = pd.read_csv(counts_path, sep="\t", index_col="GeneID")
    counts = counts.T #Transpose so rows become GSM IDs and line up with the metadata index
    return counts


def build_dataset():
    meta = clean_metadata(load_phenotypes(SOFT_FILE))
    counts = load_counts(COUNTS_FILE)

    only_meta = meta.index.difference(counts.index)
    only_counts = counts.index.difference(meta.index)
    if len(only_meta) or len(only_counts):
        print(f"Unmatched samples - metadata only: {list(only_meta)}, counts only: {list(only_counts)}")
    return meta.join(counts, how="inner")  # join by index label (GSM ID)


if __name__ == "__main__":
    df = build_dataset()
    state = df['diagnosis'] == "Alzheimer's disease"
    diseased_df = df[state]
    control_df = df[~state]
