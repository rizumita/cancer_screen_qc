# `cancer-screen-qc`: A Pan-Cancer Quality-Control Audit CLI for Cell-Line Identity, Dose-Response Curves, and Cross-Screen Overlap Leakage

**Target Format**: Application Note (*Bioinformatics* / *NAR Genomics and Bioinformatics*)  
**Version**: `v0.1.1` (MIT License) | **Status**: Working Draft — **Research Use Only**

**Authors**: Ryoichi Izumita  
**Correspondence**: *(to be added prior to submission)*

---

## Abstract

**Motivation**: Large-scale public cancer pharmacogenomics resources—DepMap, PRISM, CTRP v2, and GDSC1/GDSC2—underpin target discovery, biomarker nomination, and drug repurposing. However, subtle data-quality hazards routinely distort downstream analyses when datasets are queried solely by registered lineage labels, unfiltered fitted `IC50` values, or nominal cell-line IDs: (i) lineage–fusion discordances, (ii) cross-dataset annotation drift, (iii) inverted, flat, or extrapolated four-parameter logistic (4PL) dose-response fits with unrecorded STR status, and (iv) hidden overlap caused by same-patient sibling cell lines across validation screens.

**Results**: We present `cancer-screen-qc`, an open-source, reproducible Python CLI that audits cell-line identity, cross-dataset metadata drift, dose-response curve integrity, and patient-aware cohort overlap with deterministic provenance (SHA-256) and strict RFC 8259 JSON outputs. Applied to DepMap Public 24Q4 (`2,105` models, `1,670` with filtered fusions), PRISM Secondary 19Q4 (`701,004` curves), CTRP v2 (`395,263` curves), GDSC1 (`333,161` curves), and GDSC2 (`242,036` curves) — totaling `1,671,464` dose-response records (`1,647,267` evaluated) — `cancer-screen-qc` separates two high-specificity lineage–fusion mismatches (`ACH-001275`/`OSA 1777` carrying `SS18::SSX2` at `FFPM = 8.7436`; `ACH-002047`/`HIRS-BM` carrying `PAX3::FOXO1` at `FFPM = 0.474`) from three moderate-specificity `EML4::ALK` context notes (`C10`, `HS-PSS`, `SNU-324`), isolates `2,993` PRISM Secondary STR-passed negative-slope curves with finite `IC50` (`2,981` `>0`, `12` `==0`) from `192,155` negative-slope fits (`165,195` with reversed asymptotes), distinguishes CTRP v2 (`65` negative / `20,907` zero slopes; STR `not_available`) and GDSC1/GDSC2 extrapolated `IC50`s (`203,105` / `174,545`), flags `163` patient-duplicate clusters (`359` models) and `25` annotation drifts, and decouples same-drug overlap from global-screen patient overlap.

**Availability and Implementation**: `cancer-screen-qc` (`v0.1.1`) is implemented in Python `>=3.11`, MIT-licensed, tested (`35/35` pytest cases, `0` warnings; isolated wheel smoke-tested), and available at `https://github.com/rizumita/cancer_screen_qc` (Zenodo metadata included).

**Disclaimer**: Research Use Only. Outputs flag candidate anomalies for manual verification and must not be used for clinical decision-making.

---

## 1. Introduction

Reproducible pharmacogenomic research relies on integrating cell-line perturbation atlases across consortia (Tsherniak et al., *Cell* 2017; Corsello et al., *Nat Cancer* 2020; Rees et al., *Nat Chem Biol* 2016; Yang et al., *Nucleic Acids Res* 2013). In practice, routine integration pipelines encounter four recurring failure modes:

1. **Lineage–fusion discordance**: Models harboring pathognomonic gene fusions may remain annotated under incompatible `OncotreeLineage` or `OncotreePrimaryDisease` labels, quietly contaminating subtype-stratified analyses.
2. **Cross-dataset annotation drift**: External screens encode tissue labels using incompatible ontologies (e.g., TCGA codes, legacy disease names) and collapse multiple lines derived from the same donor.
3. **Curve-fitting and metadata heterogeneity**: Fitting engines differ in Hill-slope sign conventions, asymptote scales (percentage vs proportion), tested dose-range availability, and STR profiling metadata. Treating negative-slope or extrapolated `IC50` values as exact potencies—or defaulting missing STR status to `passed`—creates severe false-positive potency claims.
4. **Silent validation leakage**: Evaluating a PRISM discovery hit in CTRP v2 or GDSC using `ModelID` intersection alone overlooks biologically matched sibling lines from the same `PatientID`, while subtracting same-drug `ModelID` overlaps from global patient overlaps misclassifies identical models tested on other drugs as "siblings."

`cancer-screen-qc` addresses all four issues in a single deterministic, modular CLI with explicit missing-metadata semantics and ready-to-review community feedback drafts.

---

## 2. Implementation and Audit Architecture

`cancer-screen-qc` exposes a unified `cancer-screen-qc audit` command accepting DepMap (`Model.csv`, `OmicsFusionFiltered.csv`), PRISM Primary/Secondary, repeatable `--gdsc` tables (CSV/XLSX with GDSC1/GDSC2 auto-detection), and `--ctrp` (PharmacoSet `.rds` via `rdata`, CSV, or directory). Every run records input file sizes, SHA-256 digests, canonical fusion catalog SHA-256 (`config/canonical_fusions.yaml`), CLI thresholds, and scale-normalization decisions inside `qc_summary.json` (strict RFC 8259 JSON, rejecting `NaN`/`Infinity`).

### 2.1 Lineage–Fusion Concordance (`audit_lineage_fusion.py`)
Models are audited against `20` curated canonical diagnostic fusion groups with paralog folding (e.g., `SS18--SSX2B -> SS18::SSX2`, `C11orf95--RELA -> ZFTA::RELA`; `3` folded calls in DepMap 24Q4). Alerts apply **disease-first priority** and separate:
- **`lineage_mismatch` (`severity: high`)**: high-specificity/pathognomonic fusions occurring outside their canonical disease/lineage.
- **`unusual_fusion_context` (`severity: medium`)**: moderate-specificity fusions (e.g., `EML4::ALK`) with published rare occurrences in non-canonical lineages, preventing overclaiming of contamination.
- **`expected_fusion_absent` (`mismatch_scope: not_detected_in_filtered_calls`)**: canonical fusions absent from filtered RNA-seq calls, which can reflect fusion-negative biology or filtering/coverage dropouts.

### 2.2 Cross-Dataset Annotation Drift & Patient Clustering (`audit_cross_dataset.py`)
External identifiers are mapped deterministically onto DepMap `ModelID` using prioritized keys (`SangerModelID`, `COSMICID`, `StrippedCellLineName`). Tissue codes are normalized with explicit separation of `annotation_drift`, `unresolved_code`, `ambiguous_mapping`, and `unmapped_model`, alongside enumeration of `patient_duplicate_cluster` entries sharing a DepMap `PatientID`.

### 2.3 Dose-Response Curve Sanity (`audit_curves.py`)
`cancer-screen-qc` uses **outlier-invariant, schema-driven scale normalization** (e.g., normalizing CTRP percent-scale asymptotes without depending on column maxima) and checks six rules: `drop_inverted_slope` (`slope > 0`), `drop_extreme_asymptotes` (`0.0 <= upper <= 2.0`, `-0.5 <= lower <= 2.0`, `lower <= upper`), `min_r2_filter` (`r2 >= 0.3`), `censor_ic50_to_dose_range`, `clip_or_drop_invalid_auc` (`0.0 <= auc <= 1.5` on `normalized_0_1` scale), and `drop_failed_str_profiling`. Critically, **STR status is three-state** (`passed`, `failed`, `not_available`): datasets lacking STR columns are **never** counted as `passed`. Evaluated-curve anomaly rates and total-row warning rates remain strictly bounded within `[0, 1]`.

### 2.4 Patient-Aware, Drug-Scoped Overlap Leakage (`audit_overlap.py`)
Overlap metrics are computed separately at both **same-drug** and **any-drug (global-screen)** scopes, tracking `n_overlap_model_id`, `n_overlap_patient_stratum`, `n_overlap_patient_global`, `n_sibling_only_stratum`, and `n_cross_stratum_sibling_overlap`. This eliminates false sibling inflation while flagging true shared-donor leakage prior to external validation claims.

---

## 3. Real-Data Pan-Cancer Benchmark

We executed `cancer-screen-qc v0.1.0` against DepMap Public 24Q4 (`Model.csv`, `OmicsFusionFiltered.csv`), PRISM Secondary 19Q4, CTRP v2 (Zenodo `3905470` / ORCESTRA), and GDSC1/GDSC2 Release 8.5 (`1,671,464` total curves; `1,647,267` evaluated; `24,197` CTRP v2 records lacking measurement).

### 3.1 Lineage–Fusion Alerts (`2,105` Models; `1,670` With Filtered Fusions)

| Alert Type | Severity | ModelID (Name / RRID) | Registered Lineage / Disease | Fusion (`FFPM`) | Expected Disease | Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `lineage_mismatch` | high | `ACH-001275` (`OSA 1777`, `CVCL_ZV94`) | Bone / Osteosarcoma | `SS18::SSX2` (`8.7436`) | Synovial Sarcoma | `PublicComments` notes historical `SYO1`/OSA 1777 mix-up |
| `lineage_mismatch` | high | `ACH-002047` (`HIRS-BM`, `CVCL_E060`) | Uterus / Endometrial Carcinoma (`UCS`) | `PAX3::FOXO1` (`0.474`) | Rhabdomyosarcoma | Empty comment; requires manual biology/STR review |
| `unusual_fusion_context` | medium | `ACH-001454` (`C10`, `CVCL_5245`) | Bowel / Colorectal Adenocarcinoma | `EML4::ALK` (`1.6628`) | Lung / NSCLC | Published rare non-lung context |
| `unusual_fusion_context` | medium | `ACH-002065` (`HS-PSS`, `CVCL_8717`) | PNS / MPNST | `EML4::ALK` (`0.649`) | Lung / NSCLC | Annotation verification note |
| `unusual_fusion_context` | medium | `ACH-000933` (`SNU-324`, `CVCL_5051`) | Pancreas / PAAD | `EML4::ALK` (`0.3758`) | Lung / NSCLC | Annotation verification note |
| `expected_fusion_absent` | medium | `ACH-001274` (`SW982`, `CVCL_1734`) | Soft Tissue / Synovial Sarcoma | — | Synovial Sarcoma | `not_detected_in_filtered_calls` |

### 3.2 Dose-Response Curve Integrity Across Four Screens

| Dataset | Total Curves | Evaluated | `slope < 0` | `slope == 0` | `slope <= 0` Finite `IC50` | STR-Passed (`slope <= 0`, Finite `IC50`) | `IC50` Out of Range | STR Metadata |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PRISM Secondary 19Q4** | `701,004` | `701,004` | `192,155` | `0` | `3,049` | **`2,993`** (`2,981` `>0`, `12` `==0`) | `9,126`\* | `690,192` passed / `10,812` failed |
| **CTRP v2** | `395,263` | `371,066` | `65` | `20,907` | `1` | `0` (`not_available`) | `57,561` | `395,263` `not_available` |
| **GDSC1 (Rel. 8.5)** | `333,161` | `333,161` | n/a | n/a | n/a | n/a | `203,105` (`60.96%`) | `333,161` `not_available` |
| **GDSC2 (Rel. 8.5)** | `242,036` | `242,036` | n/a | n/a | n/a | n/a | `174,545` (`72.12%`) | `242,036` `not_available` |

\*PRISM Secondary lacks per-row concentration bounds; fallback `0.00061–10.0 µM` was applied (`n_default_dose_range = 701,004`). GDSC1/GDSC2/CTRP v2 use row-measured `min_conc`/`max_conc`.

In PRISM Secondary, `165,195` of `192,155` negative-slope curves also exhibit reversed asymptotes (`lower_limit > upper_limit`), underscoring why checking asymptote ordering alongside slope sign is required to distinguish parameter-sign convention effects from genuinely increasing viability fits. In our companion sarcoma drug-discovery pipeline, masking inverted/low-`R²` fits shifts `METHOTREXATE`'s apparent peak `unbound Cmax / IC50` ratio from `56.5x` down to `1.92x`. In GDSC1/GDSC2, out-of-range `IC50` values are predominantly above `max_conc` (`200,719` / `173,805`) and represent expected extrapolations for weakly active pairs rather than data corruption, reinforcing the need to censor extrapolated `IC50` values to tested bounds.

### 3.3 Cross-Dataset Drift and Same-Drug vs Global-Screen Overlap

Across `2,105` DepMap models, `cancer-screen-qc` recorded `163` patient-duplicate clusters (`359` models; `47` clusters with annotation conflict), `25` annotation drifts (`8` in GDSC1, etc.), `9` unresolved codes, `0` ambiguous mappings, and `47` unmapped models. Illustrating the value of drug-scoped overlap tracking, **`CHIR-99021`** between **CTRP v2** (`n = 752`) and **GDSC2** (`n = 225`) exhibits only **`88` (`11.70%`)** same-drug `ModelID` overlap and **`93` (`12.37%`)** same-drug patient overlap—whereas global any-drug patient overlap reaches **`559` (`74.34%`)** (`n_cross_stratum_sibling_overlap = 466`). Conflating global and same-drug scopes would drastically misstate validation independence.

---

## 4. Discussion and Limitations

`cancer-screen-qc` converts ad hoc dataset sanity checks into a fast, repeatable, zero-warning (`35/35` pytest) audit with verifiable SHA-256 provenance. Importantly, it avoids overclaiming: lineage–fusion flags require manual STR/Cellosaurus/biological review, `expected_fusion_absent` is not labeled contamination, missing STR metadata is never defaulted to `passed`, and `GDSC` extrapolations are distinguished from fitting failures.

**Limitations**: (i) Sanger Cell Model Passports dedicated input is planned for `v0.2`; (ii) PRISM Secondary lacks per-row tested concentrations in the public release analyzed; (iii) raw well-level viability measurements are not re-fitted from scratch; (iv) no external Cellosaurus misidentification RRID list was supplied in this benchmark run (`n_known_misidentified_rrid = 0`).

---

## 5. Software, Output Summary, and Data Availability

| Output File | Content |
| :--- | :--- |
| `qc_summary.json` | Strict RFC 8259 audit summary, SHA-256 input/catalog provenance, CLI options, and scale-normalization audit |
| `qc_lineage_fusion_alerts.csv` | Disease-first lineage–fusion alerts (`lineage_mismatch`, `unusual_fusion_context`, `expected_fusion_absent`) |
| `qc_cross_dataset_drift.csv` | Annotation drifts, unresolved codes, unmapped models, and `PatientID` duplicate clusters |
| `qc_curve_anomalies.csv` | Per-curve QC flags, normalized scales, three-state STR status, and dose-range bounds |
| `qc_cohort_overlap.csv` | Same-drug vs global-screen model/patient/sibling overlap metrics |
| `qc_report.md` & `forum_drafts/` | Automated Markdown report and community feedback drafts (manual review prior to posting) |

- **Repository**: `https://github.com/rizumita/cancer_screen_qc` (`v0.1.1`, MIT License; `CITATION.cff` and `.zenodo.json` included).
- **Community Report Drafts**: `docs/community_reports/depmap_lineage_fusion_report.md` and `docs/community_reports/prism_dose_response_qc_report.md` (manual review prior to posting; see `docs/release_checklist.md`).
- **Packaging**: Isolated `/tmp` wheel installation smoke-tested with bundled `canonical_fusions.yaml`.
- **External Data**: Raw third-party files are **not** redistributed; users obtain them directly from DepMap, PRISM, ORCESTRA (`CTRPv2.rds`), and GDSC subject to provider licenses.

---

## References

1. Tsherniak A. *et al.* Defining a cancer dependency map. *Cell* 170, 564–576 (2017).
2. Corsello S. M. *et al.* Discovering the anticancer potential of non-oncology drugs by systematic viability profiling. *Nat Cancer* 1, 235–248 (2020).
3. Rees M. G. *et al.* Correlating chemical sensitivity and basal gene expression reveals mechanism of action. *Nat Chem Biol* 12, 109–116 (2016).
4. Yang W. *et al.* Genomics of Drug Sensitivity in Cancer (GDSC): a resource for therapeutic biomarker discovery in cancer cells. *Nucleic Acids Res* 41, D955–D961 (2013).
5. Bairoch A. The Cellosaurus, a cell-line knowledge resource. *J Biomol Tech* 29, 25–38 (2018).
