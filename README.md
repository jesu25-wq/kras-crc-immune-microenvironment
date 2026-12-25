# Confounder-Controlled Dissection of *KRAS* Mutations, Immune Checkpoints, and Survival in Colorectal Cancer

A reproducible multi-cohort bioinformatics study evaluating whether somatic *KRAS* mutations independently alter immune checkpoint expression (`CD274`, `PDCD1`, `CD8A`, `CTLA4`), tumor microenvironment (TME) infiltration scores, and patient survival in colorectal cancer (CRC) after strict control for microsatellite instability (MSI/MMR) and *BRAF* confounding across **1,027 primary tumors**.

## Key Findings

* **Replicated MSI Confounding:** *KRAS* mutations are under-represented in MSI-H vs. MSS tumors in both **TCGA-COAD/READ** (N = 529: 31.1% vs. 42.9%, OR = 0.601, p = 0.0575) and **GEO `GSE39582`** (N = 498: 29.2% vs. 42.7%, OR = 0.552, p = 0.0375).
* **Individual Checkpoints Are Confounder Artifacts:** Naive *KRAS*-linked depletion of `CD8A` (beta = -0.200, p = 0.023) and `CTLA4` (beta = -0.192, p = 0.030) in TCGA loses significance after MSI adjustment (q = 0.113). `CD274` (PD-L1) and `PDCD1` (PD-1) are null in both cohorts after MSI control (TCGA q = 0.330; GEO q >= 0.890).
* **Selective Cytotoxic Effector Dampening:** Multi-gene `Cytotoxic_Score` (beta = -0.246, q = 0.030) and `Treg_Score` (beta = -0.237, q = 0.039) survive MSI and *BRAF* adjustment in TCGA (p = 0.0185 and 0.0170). In `GSE39582`, `Cytotoxic_Score` shows the strongest cross-platform concordance (naive beta = -0.239, p = 0.0087; MSI-adjusted beta = -0.150, p = 0.0663), whereas Treg depletion does not replicate on microarrays.
* **Non-Mediated Progression Risk:** *KRAS* mutation independently predicts worse TCGA PFS (HR = 1.61, 95% CI 1.13-2.30, p = 0.0088) and trends toward worse `GSE39582` OS (HR = 1.30, p = 0.0958). Adding `CD274` or `Cytotoxic_Score` attenuates the *KRAS* log-HR by less than 4%, indicating parallel rather than immune-mediated progression risk.

## Repository Structure

```text
src/
  01_clean_tcga.py                 # TCGA WES/RNA/clinical merging and immune scoring
  02_checkpoint_tme_analysis.py    # Non-parametric and nested OLS confounder analysis (Figs 1-2)
  03_survival_cox_tcga.py          # Kaplan-Meier, Schoenfeld PH, and multivariable Cox (Figs 3-4)
  04_validate_geo_gse39582.py      # Affymetrix GPL570 external validation and cross-cohort Fig 5
  05_export_report_summary.py      # Automated export of verified manuscript tables
figures/                           # 300-DPI PNG and vector PDF publication figures (Figs 1-5)
report/
  main.tex                         # Publication-style LaTeX manuscript
  references.bib                   # BibTeX bibliography
  main.pdf                         # Compiled manuscript PDF
requirements.txt                   # Reproducible Python environment
```

## Reproducing the Analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 src/01_clean_tcga.py
python3 src/02_checkpoint_tme_analysis.py
python3 src/03_survival_cox_tcga.py
python3 src/04_validate_geo_gse39582.py
python3 src/05_export_report_summary.py
```

Raw TCGA-COAD/READ Pan-Cancer Atlas files (cBioPortal) and `GSE39582` / `GPL570` files (NCBI GEO) are excluded via `.gitignore` to keep the repository lightweight.

## Author

**Jesu M. Kashyap** - BS-MS Dual Degree Program, IISER Bhopal
