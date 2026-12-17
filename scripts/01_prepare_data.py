"""Build gene-level expression matrices and sample labels for both GEO series.

Train set : GSE183795 (normalized_matrix.txt.gz, Affymetrix HuGene 1.0 ST, GPL6244, gene-level)
Test set  : GSE28735  (series matrix, same platform)
Probes are collapsed to gene symbols using the GPL6244 annotation (probe with the
highest mean expression per gene).
"""
import gzip, re, io
import pandas as pd, numpy as np
from pathlib import Path

RAW = Path("data/raw"); OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)

# ---- platform annotation -------------------------------------------------
with gzip.open(RAW / "GPL6244.annot.gz", "rt") as fh:
    alines = fh.read().splitlines()
a0 = [i for i, l in enumerate(alines) if l.startswith("!platform_table_begin")][0]
a1 = [i for i, l in enumerate(alines) if l.startswith("!platform_table_end")]
a1 = a1[0] if a1 else len(alines)
ann = pd.read_csv(io.StringIO("\n".join(alines[a0 + 1:a1])), sep="\t", low_memory=False,
                  usecols=["ID", "Gene symbol"], dtype=str)
ann = ann.dropna(subset=["Gene symbol"])
ann["Gene symbol"] = ann["Gene symbol"].str.split("///").str[0].str.strip()
ann = ann[ann["Gene symbol"] != ""]
probe2gene = dict(zip(ann["ID"], ann["Gene symbol"]))

def collapse(expr):
    """expr: probes x samples (index = probe id as str)."""
    expr = expr[expr.index.isin(probe2gene)]
    genes = expr.index.map(probe2gene)
    order = expr.mean(axis=1).sort_values(ascending=False).index
    expr = expr.loc[order]
    genes = pd.Series(expr.index.map(probe2gene), index=expr.index)
    expr = expr[~genes.duplicated().values]
    expr.index = genes[~genes.duplicated()].values
    return expr

# ---- training set: GSE183795 --------------------------------------------
tr = pd.read_csv(RAW / "GSE183795_normalized_matrix.txt.gz", sep="\t", low_memory=False)
tr["ID"] = tr["ID"].astype(str)
tr = tr.set_index("ID").drop(columns=["Transcript ID", "gene_assignment", "RefSeq"])
tr.columns = [c[:-4] if c.endswith(".CEL") else c for c in tr.columns]

# sample sheet from the GEO series record (title + tissue)
import json
meta = json.load(open(RAW / "GSE183795_series_meta.json"))
rec = [r for r in meta["records"] if r["accession"] == "GSE183795"][0]
rows = []
for s in rec["samples"]:
    ch = {c["tag"]: c["value"] for c in s["characteristics"]}
    rows.append(dict(gsm=s["accession"], title=s["title"], tissue=ch.get("tissue")))
ss = pd.DataFrame(rows)
ss["label"] = (ss["tissue"] == "Tumor").astype(int)          # 1 = tumour, 0 = non-tumour
# patient id = the E-number in the sample title (tumour and adjacent tissue share it);
# samples without one (the "Hussain_*" normal-pancreas arrays) count as their own patient
ss["patient"] = ss["title"].str.extract(r"(?:^|_)(E\d+)")[0].fillna(ss["gsm"])
missing = set(ss["title"]) - set(tr.columns)
assert not missing, f"titles not in matrix: {list(missing)[:5]}"
tr = tr[ss["title"]]
tr.columns = ss["gsm"]
# the deposited matrix is already gene-level (ID = gene symbol); keep the
# highest-mean row if a symbol repeats
tr = tr.loc[tr.mean(axis=1).sort_values(ascending=False).index]
trg = tr[~tr.index.duplicated()]
ss.to_csv(OUT / "GSE183795_samples.csv", index=False)
trg.T.to_csv(OUT / "GSE183795_gene_expression.csv.gz")
print("GSE183795", trg.shape, ss["label"].value_counts().to_dict(), "patients", ss["patient"].nunique())

# ---- external set: GSE28735 ---------------------------------------------
with gzip.open(RAW / "GSE28735_series_matrix.txt.gz", "rt") as fh:
    lines = fh.read().splitlines()
titles = [l for l in lines if l.startswith("!Sample_geo_accession")][0].split("\t")[1:]
titles = [t.strip('"') for t in titles]
chars = [l.split("\t")[1:] for l in lines if l.startswith("!Sample_characteristics_ch1")]
tissue = [c for c in chars if c[0].strip('"').startswith("tissue")][0]
tissue = [t.strip('"').split(": ")[1] for t in tissue]
sample_title = [l for l in lines if l.startswith("!Sample_title")][0].split("\t")[1:]
sample_title = [t.strip('"') for t in sample_title]
start = [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")][0]
end = [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_end")][0]
te = pd.read_csv(io.StringIO("\n".join(lines[start + 1:end])), sep="\t", index_col=0)
te.index = te.index.astype(str); te.columns = [c.strip('"') for c in te.columns]
seg = collapse(te)
ss2 = pd.DataFrame(dict(gsm=titles, title=sample_title, tissue=tissue))
ss2["label"] = (ss2["tissue"] == "T").astype(int)
ss2.to_csv(OUT / "GSE28735_samples.csv", index=False)
seg.T.to_csv(OUT / "GSE28735_gene_expression.csv.gz")
print("GSE28735", seg.shape, ss2["label"].value_counts().to_dict())
print("shared genes:", len(set(trg.index) & set(seg.index)))
