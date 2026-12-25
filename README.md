# cancer-screen-qc

Pan-cancer quality control (QC) audit CLI for public cancer cell-line and drug-screening datasets (**DepMap**, **PRISM**, **GDSC1/GDSC2**, **CTRP v2**).

Detects:
- **M-A — Lineage & Fusion Concordance**: cross-checks canonical diagnostic fusions (with paralog folding such as `SSX2B -> SSX2`, `SSX4B -> SSX4`) against registered `OncotreeLineage` / `OncotreePrimaryDisease` labels and optional Cellosaurus misidentified RRID lists.
- **M-B — Cross-Dataset Annotation & Duplicate Audit**: tracks ID mapping coverage across DepMap, GDSC, and CTRP; flags tissue/disease annotation drift and same-`PatientID` duplicate/sibling model clusters.
- **M-C — Dose-Response Curve Sanity Audit**: flags inverted 4PL curves (`slope <= 0`), extreme asymptotes, low `R²`, out-of-range finite `IC50` values, anomalous `AUC` (`< 0` or `> 1.5`), and failed STR profiling.
- **M-D — Cohort Overlap & Data Leakage Audit**: quantifies effective non-NaN `AUC` cell-line overlap across screens (including pre-dedup PRISM measured IDs and patient-aware biological sibling overlap) to prevent mislabeled "independent" validations.

## Installation

```bash
uv sync --extra dev
```

## Usage

```bash
uv run cancer-screen-qc audit \
  --depmap-model data/Model.csv \
  --depmap-fusions data/OmicsFusionFiltered.csv \
  --prism-primary data/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv \
  --prism-secondary data/secondary-screen-dose-response-curve-parameters.csv \
  --gdsc data/GDSC2_fitted_dose_response_27Oct23.xlsx \
  --ctrp data/CTRPv2.rds \
  --catalog config/canonical_fusions.yaml \
  --emit-forum-drafts \
  --out results/
```

All inputs are optional; supply any subset of datasets to run the corresponding QC modules.

Outputs written to `--out`:
- `qc_lineage_fusion_alerts.csv`
- `qc_cross_dataset_drift.csv`
- `qc_curve_anomalies.csv`
- `qc_cohort_overlap.csv`
- `qc_report.md`
- `qc_summary.json`
- `forum_drafts/*.md` (optional, when `--emit-forum-drafts` is set)

## Development

```bash
uv run pytest -v
```

## Data Attribution & Policies

No public datasets or analysis outputs are bundled with this repository (`data/`, `results/`, and `forum_drafts/` are git-ignored). Users must obtain datasets directly from their official providers under each provider's license and terms of use:
- **DepMap** (`Model.csv`, `OmicsFusionFiltered.csv`): Broad Institute Cancer Dependency Map
- **PRISM** (Primary & Secondary Repurposing screens): Broad Institute PRISM Lab
- **GDSC** (`GDSC1`/`GDSC2` fitted dose-response): Wellcome Sanger Institute / Genomics of Drug Sensitivity in Cancer
- **CTRP v2** (`CTRPv2.rds` PharmacoSet via ORCESTRA, or CTD² `v20.data.curves_post_qc.txt`): Broad Institute CTD² / BHK Lab ORCESTRA
- **Cellosaurus**: SIB Swiss Institute of Bioinformatics

## Disclaimer

**Research Use Only.** This software is intended strictly for quality auditing and reproducibility analysis of public preclinical research datasets. It is **not** intended for clinical diagnosis, treatment selection, or medical decision-making.

## License

MIT License — Copyright (c) 2026 Ryoichi Izumita. See [LICENSE](LICENSE).
