import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test, proportional_hazard_test
from lifelines.plotting import add_at_risk_counts

IN_PATH = "data/processed/tcga_crc_master.tsv"
OUT_COX = "data/processed/tcga_cox_results.tsv"
os.makedirs("figures", exist_ok=True)

df = pd.read_csv(IN_PATH, sep="\t")

df["KRAS_Mut"] = (df["KRAS_Status"] == "KRAS-Mut").astype(int)
df["MSI_H"] = (df["MSI_Status"] == "MSI-H").astype(int)
df["Stage_High"] = np.where(
    df["Stage"].isna(), np.nan,
    df["Stage"].isin(["Stage III", "Stage IV"]).astype(int)
)
df["Age_10yr"] = df["Age"] / 10.0
df["Male"] = np.where(df["Sex"].isna(), np.nan, (df["Sex"] == "Male").astype(int))

MARKERS = [
    "CD274", "PDCD1", "CD8A", "CTLA4",
    "CYT_Score", "GEP_18_Score", "Cytotoxic_Score",
    "Treg_Score", "Overall_Immune_Score"
]
for m in MARKERS:
    df[f"{m}_z"] = (df[m] - df[m].mean()) / df[m].std(ddof=0)

os_df = df[df["OS_Months"].notna() & (df["OS_Months"] > 0) & df["OS_Event"].notna()].copy()
print(f"OS analytic cohort: N = {len(os_df)}, Deaths = {int(os_df['OS_Event'].sum())}")

GROUP_ORDER = [
    "MSS / KRAS-WT",
    "MSS / KRAS-Mut",
    "MSI-H / KRAS-WT",
    "MSI-H / KRAS-Mut"
]
PALETTE = {
    "MSS / KRAS-WT": "#4C72B0",
    "MSS / KRAS-Mut": "#DD8452",
    "MSI-H / KRAS-WT": "#55A868",
    "MSI-H / KRAS-Mut": "#C44E52"
}

lr_4 = multivariate_logrank_test(os_df["OS_Months"], os_df["Group_4"], os_df["OS_Event"])
print(f"\n=== KAPLAN-MEIER LOG-RANK TESTS (OVERALL SURVIVAL) ===")
print(f"4-Group (MSI x KRAS) log-rank p = {lr_4.p_value:.4f}")

for label, sub in [
    ("Overall (KRAS-Mut vs WT)", os_df),
    ("MSS only (KRAS-Mut vs WT)", os_df[os_df["MSI_Status"] == "MSS"]),
    ("MSI-H only (KRAS-Mut vs WT)", os_df[os_df["MSI_Status"] == "MSI-H"])
]:
    g1 = sub[sub["KRAS_Status"] == "KRAS-Mut"]
    g0 = sub[sub["KRAS_Status"] == "KRAS-WT"]
    lr = logrank_test(g1["OS_Months"], g0["OS_Months"], g1["OS_Event"], g0["OS_Event"])
    print(f"  {label:30s}: Mut n={len(g1)} (events={int(g1['OS_Event'].sum())}), WT n={len(g0)} (events={int(g0['OS_Event'].sum())}), p = {lr.p_value:.4f}")

cd274_med = os_df["CD274"].median()
os_df["CD274_High"] = np.where(os_df["CD274"] >= cd274_med, "CD274-High", "CD274-Low")
os_df["KRAS_CD274"] = os_df["KRAS_Status"] + " / " + os_df["CD274_High"]

for status in ["KRAS-WT", "KRAS-Mut"]:
    sub = os_df[os_df["KRAS_Status"] == status]
    hi = sub[sub["CD274_High"] == "CD274-High"]
    lo = sub[sub["CD274_High"] == "CD274-Low"]
    lr = logrank_test(hi["OS_Months"], lo["OS_Months"], hi["OS_Event"], lo["OS_Event"])
    print(f"  {status} (CD274 High vs Low)     : High n={len(hi)} (events={int(hi['OS_Event'].sum())}), Low n={len(lo)} (events={int(lo['OS_Event'].sum())}), p = {lr.p_value:.4f}")

BASE_COVS = ["KRAS_Mut", "MSI_H", "Stage_High", "Age_10yr", "Male"]
cox_base_df = os_df[["OS_Months", "OS_Event"] + BASE_COVS].dropna().copy()
cph_base = CoxPHFitter()
cph_base.fit(cox_base_df, duration_col="OS_Months", event_col="OS_Event")

print(f"\n=== MODEL 1: BASE MULTIVARIABLE COX PH (OS, N={len(cox_base_df)}, Events={int(cox_base_df['OS_Event'].sum())}, C-index={cph_base.concordance_index_:.3f}) ===")
base_sum = cph_base.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
print(base_sum.to_string(float_format=lambda x: f"{x:.4f}"))

ph_test = proportional_hazard_test(cph_base, cox_base_df, time_transform="rank")
print("\n=== SCHOENFELD RESIDUALS PH ASSUMPTION CHECK (MODEL 1) ===")
print(ph_test.summary[["test_statistic", "p"]].to_string(float_format=lambda x: f"{x:.4f}"))

cox_rows = []
for cov in BASE_COVS:
    r = cph_base.summary.loc[cov]
    cox_rows.append({
        "Model": "Base_OS",
        "Endpoint": "OS",
        "Variable": cov,
        "N": len(cox_base_df),
        "Events": int(cox_base_df["OS_Event"].sum()),
        "HR": r["exp(coef)"],
        "CI_Lo": r["exp(coef) lower 95%"],
        "CI_Hi": r["exp(coef) upper 95%"],
        "p": r["p"],
        "C_index": cph_base.concordance_index_
    })

print("\n=== MODEL 2: EACH IMMUNE MARKER (+1 SD) ADJUSTED FOR KRAS + MSI + STAGE + AGE + SEX (OS) ===")
marker_summary_rows = []
for m in MARKERS:
    m_z = f"{m}_z"
    sub = os_df[["OS_Months", "OS_Event"] + BASE_COVS + [m_z]].dropna().copy()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="OS_Months", event_col="OS_Event")
    rm = cph.summary.loc[m_z]
    rk = cph.summary.loc["KRAS_Mut"]
    marker_summary_rows.append({
        "Marker": m,
        "Marker_HR": rm["exp(coef)"],
        "Marker_CI_Lo": rm["exp(coef) lower 95%"],
        "Marker_CI_Hi": rm["exp(coef) upper 95%"],
        "Marker_p": rm["p"],
        "KRAS_HR_in_Model": rk["exp(coef)"],
        "KRAS_p_in_Model": rk["p"],
        "C_index": cph.concordance_index_
    })
    cox_rows.append({
        "Model": f"Adjusted_OS_{m}",
        "Endpoint": "OS",
        "Variable": m,
        "N": len(sub),
        "Events": int(sub["OS_Event"].sum()),
        "HR": rm["exp(coef)"],
        "CI_Lo": rm["exp(coef) lower 95%"],
        "CI_Hi": rm["exp(coef) upper 95%"],
        "p": rm["p"],
        "C_index": cph.concordance_index_
    })

m_df = pd.DataFrame(marker_summary_rows)
print(m_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== MODEL 3: INTERACTION CHECK (KRAS x IMMUNE MARKER IN OS COX MODEL) ===")
for m in ["CD274", "CD8A", "Cytotoxic_Score", "Overall_Immune_Score"]:
    m_z = f"{m}_z"
    sub = os_df[["OS_Months", "OS_Event"] + BASE_COVS + [m_z]].dropna().copy()
    sub["KRAS_x_Marker"] = sub["KRAS_Mut"] * sub[m_z]
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="OS_Months", event_col="OS_Event")
    ri = cph.summary.loc["KRAS_x_Marker"]
    print(f"  KRAS x {m:20s}: Interaction HR = {ri['exp(coef)']:.3f} (95% CI {ri['exp(coef) lower 95%']:.3f}-{ri['exp(coef) upper 95%']:.3f}), p = {ri['p']:.4f}")

print("\n=== SENSITIVITY CHECK: PFS & DSS BASE + CD274 / CYTOTOXIC MODELS ===")
for ep_name, t_col, e_col in [("PFS", "PFS_Months", "PFS_Event"), ("DSS", "DSS_Months", "DSS_Event")]:
    ep_df = df[df[t_col].notna() & (df[t_col] > 0) & df[e_col].notna()].copy()
    for m in [None, "CD274", "Cytotoxic_Score"]:
        cols = [t_col, e_col] + BASE_COVS + ([f"{m}_z"] if m else [])
        sub = ep_df[cols].dropna().copy()
        cph = CoxPHFitter()
        cph.fit(sub, duration_col=t_col, event_col=e_col)
        target = f"{m}_z" if m else "KRAS_Mut"
        rt = cph.summary.loc[target]
        rk = cph.summary.loc["KRAS_Mut"]
        label = f"{ep_name} + {m}" if m else f"{ep_name} Base (KRAS)"
        print(f"  {label:24s} (N={len(sub)}, Ev={int(sub[e_col].sum())}): {target} HR={rt['exp(coef)']:.3f} (p={rt['p']:.4f}) | KRAS HR={rk['exp(coef)']:.3f} (p={rk['p']:.4f})")
        cox_rows.append({
            "Model": label,
            "Endpoint": ep_name,
            "Variable": m if m else "KRAS_Mut",
            "N": len(sub),
            "Events": int(sub[e_col].sum()),
            "HR": rt["exp(coef)"],
            "CI_Lo": rt["exp(coef) lower 95%"],
            "CI_Hi": rt["exp(coef) upper 95%"],
            "p": rt["p"],
            "C_index": cph.concordance_index_
        })

pd.DataFrame(cox_rows).to_csv(OUT_COX, sep="\t", index=False)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=300)

kmfs_a = []
for grp in GROUP_ORDER:
    sub = os_df[os_df["Group_4"] == grp]
    kmf = KaplanMeierFitter()
    kmf.fit(sub["OS_Months"], event_observed=sub["OS_Event"], label=f"{grp} (n={len(sub)})")
    kmf.plot_survival_function(ax=ax1, ci_show=False, color=PALETTE[grp], linewidth=2.2)
    kmfs_a.append(kmf)

ax1.set_xlim(0, 120)
ax1.set_ylim(0, 1.05)
ax1.set_xlabel("Overall Survival (Months)", fontsize=10.5)
ax1.set_ylabel("Survival Probability", fontsize=10.5)
ax1.set_title(f"A. Overall Survival by MSI x KRAS Stratum\n(Log-rank p = {lr_4.p_value:.3f})", fontsize=11.5, fontweight="bold")
ax1.legend(loc="lower left", frameon=True, fontsize=8.5)
add_at_risk_counts(*kmfs_a, ax=ax1, rows_to_show=["At risk"], fontsize=8)

GROUP_B = [
    "KRAS-WT / CD274-High",
    "KRAS-WT / CD274-Low",
    "KRAS-Mut / CD274-High",
    "KRAS-Mut / CD274-Low"
]
PALETTE_B = {
    "KRAS-WT / CD274-High": "#2A9D8F",
    "KRAS-WT / CD274-Low": "#4C72B0",
    "KRAS-Mut / CD274-High": "#E9C46A",
    "KRAS-Mut / CD274-Low": "#C44E52"
}
lr_b = multivariate_logrank_test(os_df["OS_Months"], os_df["KRAS_CD274"], os_df["OS_Event"])
kmfs_b = []
for grp in GROUP_B:
    sub = os_df[os_df["KRAS_CD274"] == grp]
    kmf = KaplanMeierFitter()
    kmf.fit(sub["OS_Months"], event_observed=sub["OS_Event"], label=f"{grp} (n={len(sub)})")
    kmf.plot_survival_function(ax=ax2, ci_show=False, color=PALETTE_B[grp], linewidth=2.2)
    kmfs_b.append(kmf)

ax2.set_xlim(0, 120)
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("Overall Survival (Months)", fontsize=10.5)
ax2.set_ylabel("Survival Probability", fontsize=10.5)
ax2.set_title(f"B. Overall Survival by KRAS x CD274 (PD-L1) Median Split\n(Log-rank p = {lr_b.p_value:.3f})", fontsize=11.5, fontweight="bold")
ax2.legend(loc="lower left", frameon=True, fontsize=8.5)
add_at_risk_counts(*kmfs_b, ax=ax2, rows_to_show=["At risk"], fontsize=8)

plt.tight_layout()
plt.savefig("figures/fig3_km_survival_tcga.png", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig3_km_survival_tcga.pdf", bbox_inches="tight")
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300)

base_labels = {
    "KRAS_Mut": "KRAS Mutant (vs. WT)",
    "MSI_H": "MSI-H (vs. MSS)",
    "Stage_High": "Stage III-IV (vs. I-II)",
    "Age_10yr": "Age (per +10 yrs)",
    "Male": "Sex (Male vs. Female)"
}
y1 = np.arange(len(BASE_COVS))
hrs1 = [cph_base.summary.loc[c, "exp(coef)"] for c in BASE_COVS]
lo1 = [cph_base.summary.loc[c, "exp(coef) lower 95%"] for c in BASE_COVS]
hi1 = [cph_base.summary.loc[c, "exp(coef) upper 95%"] for c in BASE_COVS]
ps1 = [cph_base.summary.loc[c, "p"] for c in BASE_COVS]

ax1.axvline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
for i in range(len(BASE_COVS)):
    col = "#C44E52" if ps1[i] < 0.05 else "#4C72B0"
    ax1.errorbar(
        hrs1[i], y1[i],
        xerr=[[hrs1[i] - lo1[i]], [hi1[i] - hrs1[i]]],
        fmt="s", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6.5
    )
    ax1.text(
        max(hi1) * 1.06, y1[i],
        f"{hrs1[i]:.2f} ({lo1[i]:.2f}-{hi1[i]:.2f}), p={ps1[i]:.3f}",
        va="center", fontsize=8.5
    )
ax1.set_yticks(y1)
ax1.set_yticklabels([base_labels[c] for c in BASE_COVS], fontsize=9.5)
ax1.invert_yaxis()
ax1.set_xscale("log")
ax1.set_xlim(0.25, max(hi1) * 3.8)
ax1.set_xlabel("Hazard Ratio (log scale, 95% CI)", fontsize=10)
ax1.set_title(f"A. Base Multivariable Cox Model (OS)\nC-index = {cph_base.concordance_index_:.3f}", fontsize=11.5, fontweight="bold")

y2 = np.arange(len(m_df))
ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
for i, row in m_df.iterrows():
    col = "#2A9D8F" if row["Marker_p"] < 0.05 else "#666666"
    ax2.errorbar(
        row["Marker_HR"], y2[i],
        xerr=[[row["Marker_HR"] - row["Marker_CI_Lo"]], [row["Marker_CI_Hi"] - row["Marker_HR"]]],
        fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6.5
    )
    ax2.text(
        m_df["Marker_CI_Hi"].max() * 1.06, y2[i],
        f"{row['Marker_HR']:.2f} ({row['Marker_CI_Lo']:.2f}-{row['Marker_CI_Hi']:.2f}), p={row['Marker_p']:.3f}",
        va="center", fontsize=8.5
    )
ax2.set_yticks(y2)
ax2.set_yticklabels([m.replace("_Score", "").replace("_", " ") for m in m_df["Marker"]], fontsize=9.5)
ax2.invert_yaxis()
ax2.set_xscale("log")
ax2.set_xlim(0.55, m_df["Marker_CI_Hi"].max() * 2.2)
ax2.set_xlabel("Adjusted Hazard Ratio per +1 SD (log scale, 95% CI)", fontsize=10)
ax2.set_title("B. Immune Markers Adjusted for KRAS + MSI + Stage + Age + Sex", fontsize=11.5, fontweight="bold")

plt.tight_layout()
plt.savefig("figures/fig4_cox_forest_tcga.png", dpi=300, bbox_inches="tight")
plt.savefig("figures/fig4_cox_forest_tcga.pdf", bbox_inches="tight")
plt.close()

print(f"\nSaved Cox summary table to: {OUT_COX}")
print("Saved figures/fig3_km_survival_tcga.png (.pdf)")
print("Saved figures/fig4_cox_forest_tcga.png (.pdf)")
