import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, kruskal
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf

IN_PATH = "data/processed/tcga_crc_master.tsv"
OUT_STATS = "data/processed/tcga_tme_stats.tsv"
os.makedirs("figures", exist_ok=True)

df = pd.read_csv(IN_PATH, sep="\t")
df["KRAS_bin"] = (df["KRAS_Status"] == "KRAS-Mut").astype(int)
df["MSI_bin"] = (df["MSI_Status"] == "MSI-H").astype(int)
df["BRAF_bin"] = (df["BRAF_Status"] == "BRAF-Mut").astype(int)

CHECKPOINTS = ["CD274", "PDCD1", "CD8A", "CTLA4"]
TME_SCORES = [
    "CYT_Score", "GEP_18_Score", "Overall_Immune_Score",
    "CD8_Tcell_Score", "Cytotoxic_Score", "Treg_Score",
    "Macrophage_Score", "Bcell_Score"
]
ALL_MARKERS = CHECKPOINTS + TME_SCORES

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

def compare_two(sub_df, marker):
    mut = sub_df.loc[sub_df["KRAS_Status"] == "KRAS-Mut", marker].dropna()
    wt = sub_df.loc[sub_df["KRAS_Status"] == "KRAS-WT", marker].dropna()
    u_stat, p_val = mannwhitneyu(mut, wt, alternative="two-sided")
    r_rb = (2.0 * u_stat) / (len(mut) * len(wt)) - 1.0
    delta_med = mut.median() - wt.median()
    return mut.median(), wt.median(), delta_med, r_rb, p_val

rows = []
mss_df = df[df["MSI_Status"] == "MSS"]
msih_df = df[df["MSI_Status"] == "MSI-H"]

for m in ALL_MARKERS:
    mut_all, wt_all, d_all, r_all, p_all = compare_two(df, m)
    mut_mss, wt_mss, d_mss, r_mss, p_mss = compare_two(mss_df, m)
    mut_msi, wt_msi, d_msi, r_msi, p_msi = compare_two(msih_df, m)

    groups_data = [df.loc[df["Group_4"] == g, m].dropna() for g in GROUP_ORDER]
    kw_stat, kw_p = kruskal(*groups_data)

    z_col = (df[m] - df[m].mean()) / df[m].std(ddof=0)
    tmp = df[["KRAS_bin", "MSI_bin", "BRAF_bin"]].copy()
    tmp["Y_z"] = z_col
    tmp = tmp.dropna()

    m_naive = smf.ols("Y_z ~ KRAS_bin", data=tmp).fit()
    m_msi = smf.ols("Y_z ~ KRAS_bin + MSI_bin", data=tmp).fit()
    m_braf = smf.ols("Y_z ~ KRAS_bin + MSI_bin + BRAF_bin", data=tmp).fit()
    m_int = smf.ols("Y_z ~ KRAS_bin * MSI_bin", data=tmp).fit()

    rows.append({
        "Marker": m,
        "Category": "Checkpoint" if m in CHECKPOINTS else "TME_Score",
        "Naive_Mut_Med": mut_all,
        "Naive_WT_Med": wt_all,
        "Naive_Delta": d_all,
        "Naive_r": r_all,
        "Naive_p": p_all,
        "MSS_Mut_Med": mut_mss,
        "MSS_WT_Med": wt_mss,
        "MSS_Delta": d_mss,
        "MSS_r": r_mss,
        "MSS_p": p_mss,
        "MSIH_Mut_Med": mut_msi,
        "MSIH_WT_Med": wt_msi,
        "MSIH_Delta": d_msi,
        "MSIH_r": r_msi,
        "MSIH_p": p_msi,
        "KW_4Group_p": kw_p,
        "OLS_Naive_Beta": m_naive.params["KRAS_bin"],
        "OLS_Naive_CI_Lo": m_naive.conf_int().loc["KRAS_bin", 0],
        "OLS_Naive_CI_Hi": m_naive.conf_int().loc["KRAS_bin", 1],
        "OLS_Naive_p": m_naive.pvalues["KRAS_bin"],
        "OLS_MSIAdj_Beta": m_msi.params["KRAS_bin"],
        "OLS_MSIAdj_CI_Lo": m_msi.conf_int().loc["KRAS_bin", 0],
        "OLS_MSIAdj_CI_Hi": m_msi.conf_int().loc["KRAS_bin", 1],
        "OLS_MSIAdj_p": m_msi.pvalues["KRAS_bin"],
        "OLS_MSIBRAF_Beta": m_braf.params["KRAS_bin"],
        "OLS_MSIBRAF_p": m_braf.pvalues["KRAS_bin"],
        "OLS_Interact_Beta": m_int.params["KRAS_bin:MSI_bin"],
        "OLS_Interact_p": m_int.pvalues["KRAS_bin:MSI_bin"]
    })

res = pd.DataFrame(rows)
for p_col, q_col in [
    ("Naive_p", "Naive_FDR"),
    ("MSS_p", "MSS_FDR"),
    ("MSIH_p", "MSIH_FDR"),
    ("OLS_MSIAdj_p", "OLS_MSIAdj_FDR")
]:
    res[q_col] = multipletests(res[p_col], method="fdr_bh")[1]

res.to_csv(OUT_STATS, sep="\t", index=False)

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
print("\n=== COHORT COUNTS BY STRATUM ===")
print(df["Group_4"].value_counts().reindex(GROUP_ORDER))

print("\n=== PART A: MANN-WHITNEY U (NAIVE vs MSS-STRATIFIED vs MSI-H-STRATIFIED) ===")
cols_a = ["Marker", "Naive_Delta", "Naive_p", "Naive_FDR", "MSS_Delta", "MSS_p", "MSS_FDR", "MSIH_Delta", "MSIH_p", "MSIH_FDR"]
print(res[cols_a].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== PART B: STANDARDIZED OLS BETA FOR KRAS-MUT (CONFOUNDER CONTROL) ===")
cols_b = ["Marker", "OLS_Naive_Beta", "OLS_Naive_p", "OLS_MSIAdj_Beta", "OLS_MSIAdj_p", "OLS_MSIAdj_FDR", "OLS_MSIBRAF_Beta", "OLS_MSIBRAF_p", "OLS_Interact_p"]
print(res[cols_b].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

def fmt_p(p):
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=300)
titles = {
    "CD274": "CD274 (PD-L1)",
    "PDCD1": "PDCD1 (PD-1)",
    "CD8A": "CD8A (Cytotoxic T-cell)",
    "CTLA4": "CTLA4"
}
short_labels = ["MSS\nKRAS-WT", "MSS\nKRAS-Mut", "MSI-H\nKRAS-WT", "MSI-H\nKRAS-Mut"]

for ax, gene in zip(axes.flat, CHECKPOINTS):
    sns.boxplot(
        data=df, x="Group_4", y=gene, order=GROUP_ORDER,
        hue="Group_4", palette=PALETTE, legend=False,
        width=0.55, showfliers=False, ax=ax,
        boxprops={"alpha": 0.78, "linewidth": 1.2}
    )
    sns.stripplot(
        data=df, x="Group_4", y=gene, order=GROUP_ORDER,
        color="#222222", alpha=0.35, size=3.0, jitter=0.2, ax=ax
    )
    row = res.loc[res["Marker"] == gene].iloc[0]
    ymax = df[gene].max()
    yrange = df[gene].max() - df[gene].min()

    y1 = ymax + 0.06 * yrange
    ax.plot([0, 0, 1, 1], [y1 - 0.02 * yrange, y1, y1, y1 - 0.02 * yrange], lw=1.1, c="black")
    ax.text(0.5, y1 + 0.015 * yrange, fmt_p(row["MSS_p"]), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.plot([2, 2, 3, 3], [y1 - 0.02 * yrange, y1, y1, y1 - 0.02 * yrange], lw=1.1, c="black")
    ax.text(2.5, y1 + 0.015 * yrange, fmt_p(row["MSIH_p"]), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.axvline(1.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_ylim(df[gene].min() - 0.05 * yrange, ymax + 0.20 * yrange)
    ax.set_title(titles[gene], fontsize=12, fontweight="bold", pad=8)
    ax.set_ylabel("log2(RSEM + 1)", fontsize=10)
    ax.set_xlabel("")
    ax.set_xticks(range(4))
    ax.set_xticklabels(short_labels, fontsize=9.5)

fig.suptitle("Immune Checkpoint Expression Across MSI and KRAS Strata (TCGA-COAD/READ)", fontsize=13.5, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("figures/fig1_checkpoints_by_kras_msi.png", dpi=300)
plt.savefig("figures/fig1_checkpoints_by_kras_msi.pdf")
plt.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

y_pos = np.arange(len(ALL_MARKERS))
labels_clean = [m.replace("_Score", "").replace("_", " ") for m in ALL_MARKERS]

ax1.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
ax1.errorbar(
    res["OLS_Naive_Beta"], y_pos - 0.16,
    xerr=[res["OLS_Naive_Beta"] - res["OLS_Naive_CI_Lo"], res["OLS_Naive_CI_Hi"] - res["OLS_Naive_Beta"]],
    fmt="o", color="#999999", ecolor="#999999", elinewidth=1.5, capsize=3, markersize=6, label="Naive (Unadjusted)"
)
ax1.errorbar(
    res["OLS_MSIAdj_Beta"], y_pos + 0.16,
    xerr=[res["OLS_MSIAdj_Beta"] - res["OLS_MSIAdj_CI_Lo"], res["OLS_MSIAdj_CI_Hi"] - res["OLS_MSIAdj_Beta"]],
    fmt="s", color="#C44E52", ecolor="#C44E52", elinewidth=1.8, capsize=3, markersize=6, label="MSI-Adjusted"
)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels_clean, fontsize=9.5)
ax1.invert_yaxis()
ax1.set_xlabel("Standardized Effect of KRAS Mutation (SD units, 95% CI)", fontsize=10)
ax1.set_title("A. Effect of KRAS Mutation: Naive vs. MSI-Adjusted", fontsize=11.5, fontweight="bold", pad=10)
ax1.legend(loc="lower left", frameon=True, fontsize=9)

z_df = df.copy()
for m in ALL_MARKERS:
    z_df[m] = (z_df[m] - z_df[m].mean()) / z_df[m].std(ddof=0)
heat_data = z_df.groupby("Group_4")[ALL_MARKERS].median().reindex(GROUP_ORDER).T
heat_data.index = labels_clean
heat_data.columns = ["MSS\nKRAS-WT", "MSS\nKRAS-Mut", "MSI-H\nKRAS-WT", "MSI-H\nKRAS-Mut"]

sns.heatmap(
    heat_data, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    linewidths=0.6, linecolor="white", cbar_kws={"label": "Median Z-Score"}, ax=ax2
)
ax2.set_title("B. Median TME Profile by MSI x KRAS Stratum", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_xlabel("")
ax2.set_ylabel("")

plt.tight_layout()
plt.savefig("figures/fig2_tme_confounder_comparison.png", dpi=300)
plt.savefig("figures/fig2_tme_confounder_comparison.pdf")
plt.close()

print(f"\nSaved stats table to: {OUT_STATS}")
print("Saved figures/fig1_checkpoints_by_kras_msi.png (.pdf)")
print("Saved figures/fig2_tme_confounder_comparison.png (.pdf)")
