import gzip
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter

MATRIX_PATH = "data/raw/geo/GSE39582_series_matrix.txt.gz"
ANNOT_PATH = "data/raw/geo/GPL570.annot.gz"
TCGA_TME_PATH = "data/processed/tcga_tme_stats.tsv"
TCGA_COX_PATH = "data/processed/tcga_cox_results.tsv"
OUT_MASTER = "data/processed/geo_gse39582_master.tsv"
OUT_TME = "data/processed/geo_gse39582_tme_stats.tsv"
OUT_COX = "data/processed/geo_gse39582_cox_results.tsv"
os.makedirs("data/processed", exist_ok=True)
os.makedirs("figures", exist_ok=True)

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
TARGET_GENES = sorted(set(
    CHECKPOINTS + CYT_GENES + GEP_18_GENES + CD8_GENES +
    CYTOTOXIC_GENES + TREG_GENES + MACROPHAGE_GENES +
    BCELL_GENES + OVERALL_IMMUNE_GENES
))

ALIASES = {
    "CD274": ["CD274", "PDL1", "B7H1"],
    "PDCD1": ["PDCD1", "PD1"],
    "PDCD1LG2": ["PDCD1LG2", "PDL2", "CD273", "B7DC"],
    "TIGIT": ["TIGIT", "VSIG9", "VSTM3", "WUCAM"],
    "CD27": ["CD27", "TNFRSF7"],
    "CD276": ["CD276", "B7H3"],
    "IKZF2": ["IKZF2", "ZNFN1A2"],
    "MS4A1": ["MS4A1", "CD20"]
}
ALIAS_TO_CANON = {g: g for g in TARGET_GENES}
for g, alts in ALIASES.items():
    for alt in alts:
        ALIAS_TO_CANON[alt] = g

print("1. Mapping GPL570 probes to target immune genes...")
probe_to_gene = {}
in_table = False
header = None
with gzip.open(ANNOT_PATH, "rt", errors="replace") as f:
    for line in f:
        s = line.strip()
        if s == "!platform_table_begin":
            in_table, header = True, None
            continue
        if s == "!platform_table_end":
            break
        if not in_table:
            continue
        parts = line.rstrip("\n").split("\t")
        if header is None:
            header = parts
            id_idx = header.index("ID")
            sym_idx = next(i for i, h in enumerate(header) if h.lower() == "gene symbol")
            continue
        if len(parts) <= max(id_idx, sym_idx):
            continue
        pid, raw_sym = parts[id_idx].strip(), parts[sym_idx].strip()
        if not raw_sym or raw_sym == "---":
            continue
        syms = [x.strip() for x in raw_sym.split("///")]
        matched = [ALIAS_TO_CANON[x] for x in syms if x in ALIAS_TO_CANON]
        if matched:
            probe_to_gene[pid] = (matched[0], len(syms) == 1)

target_probes = set(probe_to_gene.keys())
mapped_genes = sorted(set(v[0] for v in probe_to_gene.values()))
print(f"   Matched {len(target_probes)} probes covering {len(mapped_genes)}/{len(TARGET_GENES)} genes.")

print("2. Streaming GSE39582 metadata and target probe expression...")
sample_ids, sample_titles, sample_sources, char_dicts, expr_rows = [], [], [], [], []
expr_cols, in_matrix = None, False
with gzip.open(MATRIX_PATH, "rt", errors="replace") as f:
    for line in f:
        if not in_matrix:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                char_dicts = [{} for _ in sample_ids]
            elif line.startswith("!Sample_title"):
                sample_titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                sample_sources = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                for i, cell in enumerate(vals):
                    if i < len(char_dicts) and ":" in cell:
                        k, v = cell.split(":", 1)
                        char_dicts[i][k.strip().lower()] = v.strip()
            elif line.startswith("!series_matrix_table_begin"):
                in_matrix = True
        else:
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\n").split("\t")
            if expr_cols is None:
                expr_cols = [x.strip().strip('"') for x in parts]
            else:
                pid = parts[0].strip().strip('"')
                if pid in target_probes:
                    expr_rows.append([pid] + parts[1:])
meta = pd.DataFrame(char_dicts)
meta.insert(0, "Sample_ID", sample_ids)
if len(sample_titles) == len(sample_ids):
    meta["Sample_Title"] = sample_titles
if len(sample_sources) == len(sample_ids):
    meta["Sample_Source"] = sample_sources

def pick_key(df_in, patterns):
    for p in patterns:
        for c in df_in.columns:
            if p == c.lower():
                return c
    for p in patterns:
        for c in df_in.columns:
            if p in c.lower():
                return c
    return None

k_tissue = pick_key(meta, ["tissue", "sample_source", "sample_title"])
k_kras = pick_key(meta, ["kras.mutation", "kras"])
k_braf = pick_key(meta, ["braf.mutation", "braf"])
k_mmr = pick_key(meta, ["mmr.status", "mmr", "msi"])
k_stage = pick_key(meta, ["tnm.stage", "stage"])
k_age = pick_key(meta, ["age.at.diagnosis", "age"])
k_sex = pick_key(meta, ["sex", "gender"])
k_rfs_e = pick_key(meta, ["rfs.event"])
k_rfs_t = pick_key(meta, ["rfs.delay"])
k_os_e = pick_key(meta, ["os.event"])
k_os_t = pick_key(meta, ["os.delay"])
print(f"   Matched keys -> KRAS:{k_kras} | BRAF:{k_braf} | MMR:{k_mmr} | Stage:{k_stage} | RFS:{k_rfs_t}/{k_rfs_e} | OS:{k_os_t}/{k_os_e}")

def parse_mut(val, prefix):
    if pd.isna(val): return np.nan
    s = str(val).strip().upper()
    if s in ["M", "MUT", "MUTANT", "YES", "1"]: return f"{prefix}-Mut"
    if s in ["WT", "WILDTYPE", "NO", "0"]: return f"{prefix}-WT"
    return np.nan

def parse_msi(val):
    if pd.isna(val): return np.nan
    s = str(val).strip().upper()
    if "DMMR" in s or "MSI-H" in s or s == "MSI": return "MSI-H"
    if "PMMR" in s or "MSS" in s: return "MSS"
    return np.nan

def parse_stage_high(val):
    if pd.isna(val): return np.nan
    s = str(val).strip().upper()
    if s in ["3", "4", "III", "IV", "STAGE III", "STAGE IV"]: return 1.0
    if s in ["0", "1", "2", "I", "II", "STAGE I", "STAGE II"]: return 0.0
    return np.nan

def parse_male(val):
    if pd.isna(val): return np.nan
    s = str(val).strip().upper()
    if s in ["MALE", "M"]: return 1.0
    if s in ["FEMALE", "F"]: return 0.0
    return np.nan

def is_non_tumor(row):
    text = " ".join(str(row.get(c, "")) for c in [k_tissue, "Sample_Title", "Sample_Source"] if c in row).lower()
    return ("non-tumoral" in text) or ("non tumoral" in text) or ("normal" in text)

clin = pd.DataFrame({
    "Sample_ID": meta["Sample_ID"],
    "Is_NonTumor": meta.apply(is_non_tumor, axis=1),
    "KRAS_Status": meta[k_kras].apply(lambda x: parse_mut(x, "KRAS")) if k_kras else np.nan,
    "BRAF_Status": meta[k_braf].apply(lambda x: parse_mut(x, "BRAF")) if k_braf else np.nan,
    "MSI_Status": meta[k_mmr].apply(parse_msi) if k_mmr else np.nan,
    "Stage_High": meta[k_stage].apply(parse_stage_high) if k_stage else np.nan,
    "Age": pd.to_numeric(meta[k_age], errors="coerce") if k_age else np.nan,
    "Male": meta[k_sex].apply(parse_male) if k_sex else np.nan,
    "RFS_Months": pd.to_numeric(meta[k_rfs_t], errors="coerce") if k_rfs_t else np.nan,
    "RFS_Event": pd.to_numeric(meta[k_rfs_e], errors="coerce") if k_rfs_e else np.nan,
    "OS_Months": pd.to_numeric(meta[k_os_t], errors="coerce") if k_os_t else np.nan,
    "OS_Event": pd.to_numeric(meta[k_os_e], errors="coerce") if k_os_e else np.nan,
})

print("3. Collapsing probes via highest IQR across tumors...")
expr_df = pd.DataFrame(expr_rows, columns=expr_cols).set_index(expr_cols[0]).apply(pd.to_numeric, errors="coerce")
tumor_ids = [s for s in clin.loc[~clin["Is_NonTumor"], "Sample_ID"] if s in expr_df.columns]
expr_tumor = expr_df[tumor_ids]
if np.nanmax(expr_tumor.values) > 50:
    expr_tumor = np.log2(expr_tumor.clip(lower=0) + 1.0)

iqr_vals = expr_tumor.quantile(0.75, axis=1) - expr_tumor.quantile(0.25, axis=1)
gene_to_probes = {}
for pid in expr_tumor.index:
    g, is_single = probe_to_gene[pid]
    gene_to_probes.setdefault(g, []).append((pid, is_single, float(iqr_vals.loc[pid])))

selected = {}
for g, plist in gene_to_probes.items():
    singles = [x for x in plist if x[1]]
    best_pid = max(singles if singles else plist, key=lambda x: x[2])[0]
    selected[g] = expr_tumor.loc[best_pid]

gene_expr = pd.DataFrame(selected)
gene_expr.index.name = "Sample_ID"
cohort = pd.merge(clin[~clin["Is_NonTumor"]], gene_expr.reset_index(), on="Sample_ID", how="inner")
cohort = cohort[cohort["KRAS_Status"].notna() & cohort["MSI_Status"].notna()].copy()
cohort["Group_4"] = cohort["MSI_Status"] + " / " + cohort["KRAS_Status"]
cohort["KRAS_bin"] = (cohort["KRAS_Status"] == "KRAS-Mut").astype(int)
cohort["MSI_bin"] = (cohort["MSI_Status"] == "MSI-H").astype(int)
cohort["BRAF_bin"] = np.where(cohort["BRAF_Status"].isna(), np.nan, (cohort["BRAF_Status"] == "BRAF-Mut").astype(float))
cohort["Age_10yr"] = cohort["Age"] / 10.0

def zscore_mean(df_in, genes):
    present = [g for g in genes if g in df_in.columns]
    return ((df_in[present] - df_in[present].mean()) / df_in[present].std(ddof=0)).mean(axis=1)

cohort["CYT_Score"] = 0.5 * (cohort["GZMA"] + cohort["PRF1"])
cohort["GEP_18_Score"] = zscore_mean(cohort, GEP_18_GENES)
cohort["CD8_Tcell_Score"] = zscore_mean(cohort, CD8_GENES)
cohort["Cytotoxic_Score"] = zscore_mean(cohort, CYTOTOXIC_GENES)
cohort["Treg_Score"] = zscore_mean(cohort, TREG_GENES)
cohort["Macrophage_Score"] = zscore_mean(cohort, MACROPHAGE_GENES)
cohort["Bcell_Score"] = zscore_mean(cohort, BCELL_GENES)
cohort["Overall_Immune_Score"] = zscore_mean(cohort, OVERALL_IMMUNE_GENES)
cohort.to_csv(OUT_MASTER, sep="\t", index=False)

print(f"\n=== GSE39582 AUDIT (N={len(cohort)}) ===")
ct = pd.crosstab(cohort["MSI_Status"], cohort["KRAS_Status"])
print(ct)
or_val, p_fish = fisher_exact(ct.loc[["MSI-H", "MSS"], ["KRAS-Mut", "KRAS-WT"]])
print(f"Fisher exact (KRAS-Mut in MSI-H vs MSS): OR={or_val:.3f}, p={p_fish:.4e}")
TME_SCORES = [
    "CYT_Score", "GEP_18_Score", "Overall_Immune_Score",
    "CD8_Tcell_Score", "Cytotoxic_Score", "Treg_Score",
    "Macrophage_Score", "Bcell_Score"
]
ALL_MARKERS = CHECKPOINTS + TME_SCORES
mss_df = cohort[cohort["MSI_Status"] == "MSS"]
msih_df = cohort[cohort["MSI_Status"] == "MSI-H"]

tme_rows = []
for m in ALL_MARKERS:
    p_mss = mannwhitneyu(mss_df.loc[mss_df["KRAS_Status"]=="KRAS-Mut", m].dropna(), mss_df.loc[mss_df["KRAS_Status"]=="KRAS-WT", m].dropna()).pvalue
    p_msi = mannwhitneyu(msih_df.loc[msih_df["KRAS_Status"]=="KRAS-Mut", m].dropna(), msih_df.loc[msih_df["KRAS_Status"]=="KRAS-WT", m].dropna()).pvalue
    tmp = cohort[["KRAS_bin", "MSI_bin", "BRAF_bin"]].copy()
    tmp["Y_z"] = (cohort[m] - cohort[m].mean()) / cohort[m].std(ddof=0)
    tb, tf = tmp[["KRAS_bin", "MSI_bin", "Y_z"]].dropna(), tmp.dropna()
    m_naive = smf.ols("Y_z ~ KRAS_bin", data=tb).fit()
    m_msi = smf.ols("Y_z ~ KRAS_bin + MSI_bin", data=tb).fit()
    m_braf = smf.ols("Y_z ~ KRAS_bin + MSI_bin + BRAF_bin", data=tf).fit()
    m_int = smf.ols("Y_z ~ KRAS_bin * MSI_bin", data=tb).fit()
    tme_rows.append({
        "Marker": m, "MSS_p": p_mss, "MSIH_p": p_msi,
        "OLS_Naive_Beta": m_naive.params["KRAS_bin"], "OLS_Naive_p": m_naive.pvalues["KRAS_bin"],
        "OLS_MSIAdj_Beta": m_msi.params["KRAS_bin"],
        "OLS_MSIAdj_CI_Lo": m_msi.conf_int().loc["KRAS_bin", 0],
        "OLS_MSIAdj_CI_Hi": m_msi.conf_int().loc["KRAS_bin", 1],
        "OLS_MSIAdj_p": m_msi.pvalues["KRAS_bin"],
        "OLS_MSIBRAF_Beta": m_braf.params["KRAS_bin"], "OLS_MSIBRAF_p": m_braf.pvalues["KRAS_bin"],
        "OLS_Interact_p": m_int.pvalues["KRAS_bin:MSI_bin"]
    })

geo_tme = pd.DataFrame(tme_rows)
geo_tme["OLS_MSIAdj_FDR"] = multipletests(geo_tme["OLS_MSIAdj_p"], method="fdr_bh")[1]
geo_tme.to_csv(OUT_TME, sep="\t", index=False)
print("\n=== GSE39582 PART A: CHECKPOINT & TME REGRESSION ===")
print(geo_tme[["Marker","MSS_p","OLS_Naive_Beta","OLS_Naive_p","OLS_MSIAdj_Beta","OLS_MSIAdj_p","OLS_MSIAdj_FDR","OLS_MSIBRAF_Beta","OLS_MSIBRAF_p","OLS_Interact_p"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

for m in ALL_MARKERS:
    cohort[f"{m}_z"] = (cohort[m] - cohort[m].mean()) / cohort[m].std(ddof=0)

BASE_COVS = ["KRAS_bin", "MSI_bin", "Stage_High", "Age_10yr", "Male"]
cox_rows = []
print("\n=== GSE39582 PART B: MULTIVARIABLE COX (RFS & OS) ===")
for ep, t_col, e_col in [("RFS", "RFS_Months", "RFS_Event"), ("OS", "OS_Months", "OS_Event")]:
    ep_df = cohort[cohort[t_col].notna() & (cohort[t_col] > 0) & cohort[e_col].notna()].copy()
    sb = ep_df[[t_col, e_col] + BASE_COVS].dropna().copy()
    cph = CoxPHFitter().fit(sb, duration_col=t_col, event_col=e_col)
    rk, rmsi = cph.summary.loc["KRAS_bin"], cph.summary.loc["MSI_bin"]
    print(f"\n[{ep} Base] N={len(sb)}, Events={int(sb[e_col].sum())}, C={cph.concordance_index_:.3f}")
    print(f"  KRAS-Mut: HR={rk['exp(coef)']:.3f} ({rk['exp(coef) lower 95%']:.3f}-{rk['exp(coef) upper 95%']:.3f}), p={rk['p']:.4f}")
    print(f"  MSI-H   : HR={rmsi['exp(coef)']:.3f} ({rmsi['exp(coef) lower 95%']:.3f}-{rmsi['exp(coef) upper 95%']:.3f}), p={rmsi['p']:.4f}")
    for cov in BASE_COVS:
        r = cph.summary.loc[cov]
        cox_rows.append({"Model": f"Base_{ep}", "Endpoint": ep, "Variable": cov, "N": len(sb), "Events": int(sb[e_col].sum()), "HR": r["exp(coef)"], "CI_Lo": r["exp(coef) lower 95%"], "CI_Hi": r["exp(coef) upper 95%"], "p": r["p"], "C_index": cph.concordance_index_})
    for m in ["CD274", "PDCD1", "CD8A", "CTLA4", "CYT_Score", "GEP_18_Score", "Cytotoxic_Score", "Treg_Score", "Overall_Immune_Score"]:
        sm = ep_df[[t_col, e_col] + BASE_COVS + [f"{m}_z"]].dropna().copy()
        cm = CoxPHFitter().fit(sm, duration_col=t_col, event_col=e_col)
        rm, rkm = cm.summary.loc[f"{m}_z"], cm.summary.loc["KRAS_bin"]
        print(f"  + {m:20s}: HR={rm['exp(coef)']:.3f} ({rm['exp(coef) lower 95%']:.3f}-{rm['exp(coef) upper 95%']:.3f}, p={rm['p']:.4f}) | KRAS HR={rkm['exp(coef)']:.3f} (p={rkm['p']:.4f})")
        cox_rows.append({"Model": f"Adjusted_{ep}_{m}", "Endpoint": ep, "Variable": m, "N": len(sm), "Events": int(sm[e_col].sum()), "HR": rm["exp(coef)"], "CI_Lo": rm["exp(coef) lower 95%"], "CI_Hi": rm["exp(coef) upper 95%"], "p": rm["p"], "C_index": cm.concordance_index_})

geo_cox = pd.DataFrame(cox_rows)
geo_cox.to_csv(OUT_COX, sep="\t", index=False)

tcga_tme, tcga_cox = pd.read_csv(TCGA_TME_PATH, sep="\t"), pd.read_csv(TCGA_COX_PATH, sep="\t")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

mt = pd.merge(tcga_tme[["Marker","OLS_MSIAdj_Beta","OLS_MSIAdj_CI_Lo","OLS_MSIAdj_CI_Hi"]], geo_tme[["Marker","OLS_MSIAdj_Beta","OLS_MSIAdj_CI_Lo","OLS_MSIAdj_CI_Hi"]], on="Marker", suffixes=("_TCGA","_GEO"))
yp = np.arange(len(mt))
ax1.axvline(0, color="black", linestyle="--", lw=1.0, alpha=0.8)
ax1.errorbar(mt["OLS_MSIAdj_Beta_TCGA"], yp-0.16, xerr=[mt["OLS_MSIAdj_Beta_TCGA"]-mt["OLS_MSIAdj_CI_Lo_TCGA"], mt["OLS_MSIAdj_CI_Hi_TCGA"]-mt["OLS_MSIAdj_Beta_TCGA"]], fmt="s", color="#C44E52", ecolor="#C44E52", elinewidth=1.7, capsize=3, ms=6, label="TCGA-COAD/READ (RNA-seq)")
ax1.errorbar(mt["OLS_MSIAdj_Beta_GEO"], yp+0.16, xerr=[mt["OLS_MSIAdj_Beta_GEO"]-mt["OLS_MSIAdj_CI_Lo_GEO"], mt["OLS_MSIAdj_CI_Hi_GEO"]-mt["OLS_MSIAdj_Beta_GEO"]], fmt="o", color="#2A9D8F", ecolor="#2A9D8F", elinewidth=1.7, capsize=3, ms=6, label="GSE39582 (Microarray)")
ax1.set_yticks(yp)
ax1.set_yticklabels([m.replace("_Score","").replace("_"," ") for m in mt["Marker"]], fontsize=9.5)
ax1.invert_yaxis()
ax1.set_xlabel("MSI-Adjusted KRAS Effect (Standardized Beta, 95% CI)", fontsize=10)
ax1.set_title("A. Cross-Cohort Replication of KRAS Immune Effects", fontsize=11.5, fontweight="bold", pad=10)
ax1.legend(loc="lower left", frameon=True, fontsize=9)

surv_items = [
    ("KRAS-Mut: TCGA PFS", tcga_cox[(tcga_cox["Endpoint"]=="PFS") & (tcga_cox["Variable"]=="KRAS_Mut")].iloc[0], "#C44E52"),
    ("KRAS-Mut: GEO RFS", geo_cox[(geo_cox["Model"]=="Base_RFS") & (geo_cox["Variable"]=="KRAS_bin")].iloc[0], "#2A9D8F"),
    ("KRAS-Mut: TCGA OS", tcga_cox[(tcga_cox["Model"]=="Base_OS") & (tcga_cox["Variable"]=="KRAS_Mut")].iloc[0], "#C44E52"),
    ("KRAS-Mut: GEO OS", geo_cox[(geo_cox["Model"]=="Base_OS") & (geo_cox["Variable"]=="KRAS_bin")].iloc[0], "#2A9D8F"),
    ("CD274 (+1 SD): TCGA OS", tcga_cox[(tcga_cox["Endpoint"]=="OS") & (tcga_cox["Variable"]=="CD274")].iloc[0], "#C44E52"),
    ("CD274 (+1 SD): GEO OS", geo_cox[(geo_cox["Endpoint"]=="OS") & (geo_cox["Variable"]=="CD274")].iloc[0], "#2A9D8F"),
    ("Cytotoxic (+1 SD): TCGA OS", tcga_cox[(tcga_cox["Endpoint"]=="OS") & (tcga_cox["Variable"]=="Cytotoxic_Score")].iloc[0], "#C44E52"),
    ("Cytotoxic (+1 SD): GEO OS", geo_cox[(geo_cox["Endpoint"]=="OS") & (geo_cox["Variable"]=="Cytotoxic_Score")].iloc[0], "#2A9D8F"),
    ("Cytotoxic (+1 SD): GEO RFS", geo_cox[(geo_cox["Endpoint"]=="RFS") & (geo_cox["Variable"]=="Cytotoxic_Score")].iloc[0], "#2A9D8F"),
]
y2 = np.arange(len(surv_items))
ax2.axvline(1.0, color="black", linestyle="--", lw=1.0, alpha=0.8)
max_hi = max(x[1]["CI_Hi"] for x in surv_items)
for i, (lbl, r, col) in enumerate(surv_items):
    ax2.errorbar(r["HR"], y2[i], xerr=[[r["HR"]-r["CI_Lo"]], [r["CI_Hi"]-r["HR"]]], fmt="s" if col=="#C44E52" else "o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=6.5)
    ax2.text(max_hi*1.05, y2[i], f"{r['HR']:.2f} ({r['CI_Lo']:.2f}-{r['CI_Hi']:.2f}), p={r['p']:.3f}", va="center", fontsize=8.3)
ax2.axhline(3.5, color="gray", linestyle=":", lw=1.0)
ax2.set_yticks(y2)
ax2.set_yticklabels([x[0] for x in surv_items], fontsize=9)
ax2.invert_yaxis()
ax2.set_xscale("log")
ax2.set_xlim(0.45, max_hi*3.1)
ax2.set_xlabel("Adjusted Hazard Ratio (log scale, 95% CI)", fontsize=10)
ax2.set_title("B. Multivariable Cox Replication (TCGA vs. GSE39582)", fontsize=11.5, fontweight="bold", pad=10)

plt.tight_layout()
plt.savefig("figures/fig5_geo_validation_comparison.png", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig5_geo_validation_comparison.pdf", bbox_inches="tight")
plt.close()
print("Saved GEO tables and figures/fig5_geo_validation_comparison.png (.pdf)")
