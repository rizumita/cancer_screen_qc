# cancer-screen-qc

Pan-cancer quality control (QC) audit CLI for public cancer cell-line and drug-screening datasets (**DepMap**, **PRISM**, **GDSC1/GDSC2**, **CTRP v2**).

Detects:
- **M-A — Lineage & Fusion Concordance**: cross-checks canonical diagnostic fusions (with paralog folding such as `SSX2B -> SSX2`, `SSX4B -> SSX4`) against registered `OncotreeLineage` / `OncotreePrimaryDisease` / `OncotreeSubtype` labels, honoring `excluded_lineages` and `specificity` (`high` vs `moderate`), plus optional Cellosaurus misidentified RRID lists.
- **M-B — Cross-Dataset Annotation & Duplicate Audit**: tracks row-order-invariant ID mapping coverage across DepMap, GDSC1/GDSC2, and CTRP (including ambiguous key detection); flags tissue/disease/sample-type drift using explicit TCGA/GDSC code mappings (separating `unresolved_code` from conflicts) and same-`PatientID` sibling model clusters.
- **M-C — Dose-Response Curve Sanity Audit**: flags negative/zero slope parameters, extreme asymptotes (normalizing CTRP `E_inf` percent scale to proportion scale), low `R²`, row-level concentration-range out-of-range finite `IC50` values, anomalous normalized `AUC` (`< 0` or `> 1.5`, skipping unnormalized CTD² `area_under_curve`), and explicit 4-state STR profiling status (`passed`/`failed`/`unknown`/`not_available`).
- **M-D — Cohort Overlap & Data Leakage Audit**: quantifies effective non-NaN `AUC` cell-line overlap across screens (including pre-dedup PRISM measured IDs, unmatched IDs, global vs stratum patient-aware sibling overlap, subtype scope, and small-sample flags) to prevent mislabeled "independent" validations.

## Installation

```bash
uv sync --extra dev
```

`config/canonical_fusions.yaml` is bundled inside the wheel as package data (`cancer_screen_qc/data/canonical_fusions.yaml`), so `cancer-screen-qc` finds the default catalog automatically from any working directory.

## Usage

```bash
uv run cancer-screen-qc audit \
  --depmap-model data/Model.csv \
  --depmap-fusions data/OmicsFusionFiltered.csv \
  --prism-primary data/Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv \
  --prism-secondary data/secondary-screen-dose-response-curve-parameters.csv \
  --gdsc data/GDSC2_fitted_dose_response_27Oct23.xlsx \
  --gdsc data/GDSC1_fitted_dose_response_27Oct23.xlsx \
  --ctrp data/CTRPv2.rds \
  --target-drugs "1S,3R-RSL-3;OLAPARIB;METHOTREXATE" \
  --emit-forum-drafts \
  --out results/
```

Notes:
- `--gdsc` is repeatable; when `--gdsc-label` is omitted, `GDSC1`/`GDSC2` is auto-detected from the `DATASET` column.
- `--ctrp` accepts `CTRPv2.rds`, `.txt`/`.csv`, or a CTD² directory (`--ctrp-dir` is also accepted as a compatibility alias).
- `--target-drugs` is repeatable and splits on `;` (preserving commas inside compound names such as `1S,3R-RSL-3`).
- Dedicated Sanger Cell Model Passports input loading is planned for `v0.2`.
- All inputs are optional; supply any subset of datasets to run the corresponding QC modules.

Outputs written to `--out`:
- `qc_lineage_fusion_alerts.csv`
- `qc_cross_dataset_drift.csv`
- `qc_curve_anomalies.csv`
- `qc_cohort_overlap.csv`
- `qc_report.md`
- `qc_summary.json` (strict RFC 8259 JSON with SHA-256 provenance)
- `forum_drafts/*.md` (optional, when `--emit-forum-drafts` is set)

## Documentation & Community Reports

- [Project Plan (`docs/project_plan.md`)](docs/project_plan.md) — design, `v0.1.0` scope, exact audit definitions, and `v0.2` roadmap
- [Public Release Checklist (`docs/release_checklist.md`)](docs/release_checklist.md) — license, data-redistribution boundaries, CI/wheel checks, disclosure etiquette, and manual publish steps
- Community report drafts (for manual human review before posting):
  - [DepMap Lineage–Fusion Concordance Report](docs/community_reports/depmap_lineage_fusion_report.md) (`ACH-001275`, `ACH-002047`, and 3 `EML4::ALK` context notes)
  - [PRISM / CTRPv2 / GDSC Dose-Response QC Report](docs/community_reports/prism_dose_response_qc_report.md) (`2,993` STR-passed negative-slope finite `IC50`s in PRISM Secondary, CTRPv2 `not_available` STR handling, and GDSC1/GDSC2 out-of-range `IC50`s)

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

## Manuscript Draft

- Application Note working draft: [docs/manuscript/cancer_screen_qc_application_note.md](docs/manuscript/cancer_screen_qc_application_note.md) (citation metadata in [CITATION.cff](CITATION.cff) / [.zenodo.json](.zenodo.json)).

## Disclaimer

**Research Use Only.** This software is intended strictly for quality auditing and reproducibility analysis of public preclinical research datasets. It is **not** intended for clinical diagnosis, treatment selection, or medical decision-making.

## License

MIT License — Copyright (c) 2026 Ryoichi Izumita. See [LICENSE](LICENSE).
