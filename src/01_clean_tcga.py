import json
import os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

RAW_DIR = "data/raw/coadread_tcga_pan_can_atlas_2018"
OUT_PATH = "data/processed/tcga_crc_master.tsv"
os.makedirs("data/processed", exist_ok=True)

def find_col(df, candidates):
    cols_upper = {c.upper(): c for c in df.columns}
    for cand in candidates:
        if cand.upper() in cols_upper:
            return cols_upper[cand.upper()]
    return None

def clean_stage(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper()
    if "IV" in s:
        return "Stage IV"
    if "III" in s:
        return "Stage III"
    if "II" in s:
        return "Stage II"
    if "STAGE I" in s or s == "I":
        return "Stage I"
    return np.nan

def parse_status(series):
    def _parse(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if s.startswith("1"):
            return 1
        if s.startswith("0"):
            return 0
        return np.nan
    return series.apply(_parse)

print("1. Loading clinical tables...")
pat = pd.read_csv(f"{RAW_DIR}/data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
smp = pd.read_csv(f"{RAW_DIR}/data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)

clin = pd.merge(smp, pat, on="PATIENT_ID", how="inner", suffixes=("_sample", "_patient"))

col_age = find_col(clin, ["AGE", "DIAGNOSIS_AGE"])
col_sex = find_col(clin, ["SEX"])
col_stage = find_col(clin, ["AJCC_PATHOLOGIC_TUMOR_STAGE", "STAGE"])
col_subtype = find_col(clin, ["SUBTYPE"])
col_cancer = find_col(clin, ["CANCER_TYPE_DETAILED", "CANCER_TYPE"])
col_msisensor = find_col(clin, ["MSI_SENSOR_SCORE", "MSISENSOR_SCORE"])
col_mantis = find_col(clin, ["MSI_SCORE_MANTIS", "MSI_MANTIS_SCORE"])
col_tmb = find_col(clin, ["TMB_NONSYNONYMOUS"])
col_os_m = find_col(clin, ["OS_MONTHS"])
col_os_s = find_col(clin, ["OS_STATUS"])
col_pfs_m = find_col(clin, ["PFS_MONTHS"])
col_pfs_s = find_col(clin, ["PFS_STATUS"])
col_dss_m = find_col(clin, ["DSS_MONTHS"])
col_dss_s = find_col(clin, ["DSS_STATUS"])

master = pd.DataFrame({
    "Patient_ID": clin["PATIENT_ID"],
    "Sample_ID": clin["SAMPLE_ID"],
    "Cancer_Type": clin[col_cancer] if col_cancer else np.nan,
    "Subtype": clin[col_subtype] if col_subtype else np.nan,
    "Age": pd.to_numeric(clin[col_age], errors="coerce") if col_age else np.nan,
    "Sex": clin[col_sex] if col_sex else np.nan,
    "Stage_Raw": clin[col_stage] if col_stage else np.nan,
    "Stage": clin[col_stage].apply(clean_stage) if col_stage else np.nan,
    "MSIsensor_Score": pd.to_numeric(clin[col_msisensor], errors="coerce") if col_msisensor else np.nan,
    "MSI_MANTIS_Score": pd.to_numeric(clin[col_mantis], errors="coerce") if col_mantis else np.nan,
    "TMB_Nonsynonymous": pd.to_numeric(clin[col_tmb], errors="coerce") if col_tmb else np.nan,
    "OS_Months": pd.to_numeric(clin[col_os_m], errors="coerce") if col_os_m else np.nan,
    "OS_Event": parse_status(clin[col_os_s]) if col_os_s else np.nan,
    "PFS_Months": pd.to_numeric(clin[col_pfs_m], errors="coerce") if col_pfs_m else np.nan,
    "PFS_Event": parse_status(clin[col_pfs_s]) if col_pfs_s else np.nan,
    "DSS_Months": pd.to_numeric(clin[col_dss_m], errors="coerce") if col_dss_m else np.nan,
    "DSS_Event": parse_status(clin[col_dss_s]) if col_dss_s else np.nan,
})

print("2. Loading sequenced sample list and KRAS/BRAF/NRAS mutations...")
with open(f"{RAW_DIR}/sequenced_samples.json") as f:
    seq_obj = json.load(f)
seq_samples = set(seq_obj["sampleIds"] if isinstance(seq_obj, dict) else seq_obj)

with open(f"{RAW_DIR}/kras_braf_nras_mutations.json") as f:
    mut_raw = json.load(f)

entrez_map = {3845: "KRAS", 673: "BRAF", 4893: "NRAS"}
mut_rows = []
for m in mut_raw:
    mtype = m.get("mutationType", "")
    if mtype == "Silent":
        continue
    gene = m.get("gene", {}).get("hugoGeneSymbol") or entrez_map.get(m.get("entrezGeneId"))
    mut_rows.append({
        "Sample_ID": m.get("sampleId"),
        "Gene": gene,
        "Protein_Change": m.get("proteinChange", ""),
        "Mutation_Type": mtype
    })

mut_df = pd.DataFrame(mut_rows)

master["Has_WES"] = master["Sample_ID"].isin(seq_samples)
for g in ["KRAS", "BRAF", "NRAS"]:
    g_samples = set(mut_df.loc[mut_df["Gene"] == g, "Sample_ID"])
    col = pd.Series(
        np.where(master["Sample_ID"].isin(g_samples), f"{g}-Mut", f"{g}-WT"),
        index=master.index,
        dtype="object"
    )
    col.loc[~master["Has_WES"]] = np.nan
    master[f"{g}_Status"] = col

kras_variants = (
    mut_df[mut_df["Gene"] == "KRAS"]
    .groupby("Sample_ID")["Protein_Change"]
    .apply(lambda s: ";".join(sorted(set(x for x in s if x))))
)
kras_var_col = master["Sample_ID"].map(kras_variants).fillna("WT").astype("object")
kras_var_col.loc[~master["Has_WES"]] = np.nan
master["KRAS_Variant"] = kras_var_col

msi_col = pd.Series(
    np.where(master["MSIsensor_Score"] >= 3.5, "MSI-H", "MSS"),
    index=master.index,
    dtype="object"
)
msi_col.loc[master["MSIsensor_Score"].isna()] = np.nan
master["MSI_Status"] = msi_col

mantis_col = pd.Series(
    np.where(master["MSI_MANTIS_Score"] >= 0.4, "MSI-H", "MSS"),
    index=master.index,
    dtype="object"
)
mantis_col.loc[master["MSI_MANTIS_Score"].isna()] = np.nan
master["MSI_MANTIS_Status"] = mantis_col

print("3. Extracting checkpoint and immune signature genes from RSEM matrix...")
CHECKPOINTS = ["CD274", "PDCD1", "CD8A", "CTLA4"]
CYT_GENES = ["GZMA", "PRF1"]
GEP_18_GENES = [
    "TIGIT", "CD27", "CD8A", "PDCD1LG2", "LAG3", "CD274",
    "CXCR6", "CMKLR1", "NKG7", "CCL5", "PSMB10", "IDO1",
    "CXCL9", "HLA-DQA1", "CD276", "STAT1", "HLA-DRB1", "HLA-E"
]
CD8_GENES = ["CD8A", "CD8B"]
CYTOTOXIC_GENES = ["GZMA", "GZMB", "GZMH", "PRF1", "NKG7", "GNLY"]
TREG_GENES = ["FOXP3", "IL2RA", "CCR8", "IKZF2"]
MACROPHAGE_GENES = ["CD68", "CD84", "CD163", "MS4A4A"]
BCELL_GENES = ["MS4A1", "CD19", "CD79A", "BLK"]
OVERALL_IMMUNE_GENES = [
    "PTPRC", "CD3D", "CD3E", "CD8A", "CD8B", "GZMA", "PRF1",
    "NKG7", "IFNG", "CXCL9", "CXCL10", "HLA-DRA", "HLA-DRB1", "CD68", "MS4A1"
]
EXTRA_CHECKPOINTS = ["HAVCR2", "PDCD1LG2", "LAG3", "TIGIT", "IFNG", "CXCL9", "CXCL10"]

TARGET_GENES = sorted(set(
    CHECKPOINTS + CYT_GENES + GEP_18_GENES + CD8_GENES +
    CYTOTOXIC_GENES + TREG_GENES + MACROPHAGE_GENES +
    BCELL_GENES + OVERALL_IMMUNE_GENES + EXTRA_CHECKPOINTS
))

chunks = []
for chunk in pd.read_csv(f"{RAW_DIR}/data_mrna_seq_v2_rsem.txt", sep="\t", chunksize=2000, low_memory=False):
    sub = chunk[chunk["Hugo_Symbol"].isin(TARGET_GENES)]
    if not sub.empty:
        chunks.append(sub)

expr_raw = pd.concat(chunks, ignore_index=True)
expr_raw = expr_raw.drop(columns=["Entrez_Gene_Id"], errors="ignore")
sample_cols = [c for c in expr_raw.columns if c != "Hugo_Symbol"]
expr_raw[sample_cols] = expr_raw[sample_cols].apply(pd.to_numeric, errors="coerce")
expr_raw = expr_raw.groupby("Hugo_Symbol", as_index=True).mean(numeric_only=True)
expr_t = expr_raw.T
expr_t.index.name = "Sample_ID"
expr_log2 = np.log2(expr_t.clip(lower=0) + 1.0)
expr_log2 = expr_log2.reset_index()

found_genes = [g for g in TARGET_GENES if g in expr_log2.columns]
missing_genes = [g for g in TARGET_GENES if g not in expr_log2.columns]
print(f"   Matched {len(found_genes)}/{len(TARGET_GENES)} target genes. Missing: {missing_genes}")

master = pd.merge(master, expr_log2, on="Sample_ID", how="left")
master["Has_RNA"] = master["CD274"].notna()

cohort = master[
    master["Has_WES"] &
    master["Has_RNA"] &
    master["MSI_Status"].notna()
].copy()

cohort["Group_4"] = cohort["MSI_Status"] + " / " + cohort["KRAS_Status"]

def zscore_mean(df, genes):
    present = [g for g in genes if g in df.columns]
    z = (df[present] - df[present].mean()) / df[present].std(ddof=0)
    return z.mean(axis=1)

cohort["CYT_Score"] = 0.5 * (cohort["GZMA"] + cohort["PRF1"])
cohort["GEP_18_Score"] = zscore_mean(cohort, GEP_18_GENES)
cohort["CD8_Tcell_Score"] = zscore_mean(cohort, CD8_GENES)
cohort["Cytotoxic_Score"] = zscore_mean(cohort, CYTOTOXIC_GENES)
cohort["Treg_Score"] = zscore_mean(cohort, TREG_GENES)
cohort["Macrophage_Score"] = zscore_mean(cohort, MACROPHAGE_GENES)
cohort["Bcell_Score"] = zscore_mean(cohort, BCELL_GENES)
cohort["Overall_Immune_Score"] = zscore_mean(cohort, OVERALL_IMMUNE_GENES)

cohort.to_csv(OUT_PATH, sep="\t", index=False)

print("\n================ COHORT AUDIT ================")
print(f"Total clinical samples:               {len(master)}")
print(f"With WES (mutation data):             {master['Has_WES'].sum()}")
print(f"With RNA-seq (RSEM):                  {master['Has_RNA'].sum()}")
print(f"With MSI status (MSIsensor):          {master['MSI_Status'].notna().sum()}")
print(f"Final analytic cohort (WES+RNA+MSI):  {len(cohort)}")
print(f"Final cohort with valid OS data:      {(cohort['OS_Months'].notna() & cohort['OS_Event'].notna()).sum()} (Deaths: {int(cohort['OS_Event'].sum())})")

print("\n=== 2x2 Table: MSI_Status x KRAS_Status ===")
ct = pd.crosstab(cohort["MSI_Status"], cohort["KRAS_Status"])
print(ct)
odds_ratio, p_fisher = fisher_exact(ct.loc[["MSI-H", "MSS"], ["KRAS-Mut", "KRAS-WT"]])
print(f"Fisher's exact test (KRAS-Mut in MSI-H vs MSS): OR = {odds_ratio:.3f}, p = {p_fisher:.4e}")

print("\n=== Four Study Strata ===")
print(cohort["Group_4"].value_counts())

print("\n=== Top 8 KRAS Protein Variants ===")
print(cohort.loc[cohort["KRAS_Status"] == "KRAS-Mut", "KRAS_Variant"].value_counts().head(8))

print(f"\nSaved clean master table to: {OUT_PATH}")
