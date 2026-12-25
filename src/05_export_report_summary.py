import pandas as pd
from scipy.stats import fisher_exact

tcga = pd.read_csv("data/processed/tcga_crc_master.tsv", sep="\t")
geo = pd.read_csv("data/processed/geo_gse39582_master.tsv", sep="\t")
tcga_tme = pd.read_csv("data/processed/tcga_tme_stats.tsv", sep="\t")
geo_tme = pd.read_csv("data/processed/geo_gse39582_tme_stats.tsv", sep="\t")
tcga_cox = pd.read_csv("data/processed/tcga_cox_results.tsv", sep="\t")
geo_cox = pd.read_csv("data/processed/geo_gse39582_cox_results.tsv", sep="\t")

lines = []
def add(title, text):
    lines.append(f"\n================ {title} ================\n{text}\n")

for name, d in [("TCGA-COAD/READ", tcga), ("GEO GSE39582", geo)]:
    ct = pd.crosstab(d["MSI_Status"], d["KRAS_Status"])
    or_v, p_v = fisher_exact(ct.loc[["MSI-H", "MSS"], ["KRAS-Mut", "KRAS-WT"]])
    age_med, age_q1, age_q3 = d["Age"].median(), d["Age"].quantile(0.25), d["Age"].quantile(0.75)
    braf_n = (d["BRAF_Status"] == "BRAF-Mut").sum()
    braf_tot = d["BRAF_Status"].notna().sum()
    if "Sex" in d.columns:
        male_n = (d["Sex"] == "Male").sum()
        sex_tot = d["Sex"].notna().sum()
    else:
        male_n = (d["Male"] == 1).sum()
        sex_tot = d["Male"].notna().sum()
    if "Stage" in d.columns:
        st_hi = d["Stage"].isin(["Stage III", "Stage IV"]).sum()
        st_tot = d["Stage"].notna().sum()
    else:
        st_hi = (d["Stage_High"] == 1).sum()
        st_tot = d["Stage_High"].notna().sum()
    os_med = d["OS_Months"].median()
    os_ev = int(d["OS_Event"].sum())
    info = [
        f"N = {len(d)}",
        f"Age median (IQR): {age_med:.1f} ({age_q1:.1f}-{age_q3:.1f})",
        f"Male: {male_n}/{sex_tot} ({100*male_n/sex_tot:.1f}%)",
        f"Stage III-IV: {st_hi}/{st_tot} ({100*st_hi/st_tot:.1f}%)",
        f"BRAF-Mut: {braf_n}/{braf_tot} ({100*braf_n/braf_tot:.1f}%)",
        f"Median OS follow-up: {os_med:.1f} mo (Deaths: {os_ev})",
        f"Fisher exact (KRAS-Mut in MSI-H vs MSS): OR={or_v:.3f}, p={p_v:.4e}",
        str(ct),
        "Group_4 counts:\n" + str(d["Group_4"].value_counts())
    ]
    if "PFS_Months" in d.columns:
        info.append(f"Median PFS: {d['PFS_Months'].median():.1f} mo (Events: {int(d['PFS_Event'].sum())})")
    if "RFS_Months" in d.columns:
        info.append(f"Median RFS: {d['RFS_Months'].median():.1f} mo (Events: {int(d['RFS_Event'].sum())})")
    add(f"COHORT TABLE 1: {name}", "\n".join(info))

add("TCGA TME STATS", tcga_tme[["Marker","Naive_Delta","Naive_p","MSS_Delta","MSS_p","MSS_FDR","MSIH_Delta","MSIH_p","OLS_Naive_Beta","OLS_Naive_p","OLS_MSIAdj_Beta","OLS_MSIAdj_CI_Lo","OLS_MSIAdj_CI_Hi","OLS_MSIAdj_p","OLS_MSIAdj_FDR","OLS_MSIBRAF_Beta","OLS_MSIBRAF_p","OLS_Interact_p"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
add("GEO GSE39582 TME STATS", geo_tme[["Marker","MSS_p","MSIH_p","OLS_Naive_Beta","OLS_Naive_p","OLS_MSIAdj_Beta","OLS_MSIAdj_CI_Lo","OLS_MSIAdj_CI_Hi","OLS_MSIAdj_p","OLS_MSIAdj_FDR","OLS_MSIBRAF_Beta","OLS_MSIBRAF_p","OLS_Interact_p"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
add("TCGA COX RESULTS", tcga_cox.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
add("GEO GSE39582 COX RESULTS", geo_cox.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

out = "data/processed/manuscript_numbers_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(lines))
print(f"Wrote complete summary to {out}")
