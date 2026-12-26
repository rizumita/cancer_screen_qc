# DepMap Forum Draft: Automated Lineage–Fusion Concordance Audit Notes (DepMap Public 24Q4)

> **Status**: Copy-paste-ready draft for **manual human review before posting**. No external post has been submitted automatically.
> **Research Use Only**: These notes come from an automated quality-control (QC) audit of public preclinical cell-line files and are intended solely to support community verification and reproducibility—not clinical use.

---

**Suggested Forum Category**: DepMap Data / Cell Line Annotation & QC
**Suggested Title**: `[QC Audit] Lineage–fusion concordance notes in DepMap Public 24Q4 (2 high-specificity mismatches + 3 moderate-specificity EML4::ALK context notes)`

Hello DepMap team and community,

While running an open-source pan-cancer QC CLI (`cancer-screen-qc v0.1.0`, MIT License) against **DepMap Public 24Q4** (`Model.csv` and `OmicsFusionFiltered.csv`), we checked `2,105` registered cell-line models (`1,670` with at least one filtered fusion record; `435` without fusion records) against a catalog of `20` canonical diagnostic fusion groups (with paralog folding, e.g., `SS18--SSX2B -> SS18::SSX2` and `C11orf95--RELA -> ZFTA::RELA`; `n_paralog_folded = 3`).

To avoid overclaiming, we separate **high-specificity diagnostic mismatches (`lineage_mismatch`)** from **moderate-specificity context notes (`unusual_fusion_context`)** and from a single **`expected_fusion_absent`** entry:

- **High-severity `lineage_mismatch` (pathognomonic / high-specificity fusions)**: **2** models
- **Medium-severity `unusual_fusion_context` (`EML4::ALK`, moderate specificity)**: **3** models
- **Medium-severity `expected_fusion_absent` (`not_detected_in_filtered_calls`)**: **1** model (contextual note only; see below)

We did **not** pass an external Cellosaurus misidentification RRID list in this run (`n_known_misidentified_rrid = 0`).

### 1. High-Severity Candidates (`lineage_mismatch`, n = 2)

| ModelID | CellLineName | RRID | Registered Lineage / Disease (Subtype / Code) | Detected Fusion (Raw) | FFPM (Junc / Span) | Canonical Expected Lineage / Disease | Existing `PublicComments` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ACH-001275` | `OSA 1777` | `CVCL_ZV94` | `Bone` / `Osteosarcoma` (`Osteosarcoma`, `OS`) | `SS18::SSX2` (`SS18--SSX2`) | `8.7436` (`290` / `247`) | `Soft Tissue` / `Synovial Sarcoma` | `"Misidentified line: Originally though to be SYO1 but STR confirms this line to be OSA 1777."` |
| `ACH-002047` | `HIRS-BM` | `CVCL_E060` | `Uterus` / `Endometrial Carcinoma` (`Uterine Carcinosarcoma/Uterine Malignant Mixed Mullerian Tumor`, `UCS`) | `PAX3::FOXO1` (`PAX3--FOXO1`) | `0.474` (`11` / `18`) | `Soft Tissue` / `Rhabdomyosarcoma` | _(empty)_ |

**Context notes**:
- **`ACH-001275` (`OSA 1777`)**: `PublicComments` already transparently documents the historical `SYO1` / `OSA 1777` identity issue. Because `OncotreeLineage` / `OncotreePrimaryDisease` remain `Bone / Osteosarcoma` while `SS18::SSX2` is strongly expressed (`FFPM = 8.7436`), automated analyses that filter solely on lineage columns may inadvertently include this model in osteosarcoma cohorts. Would the team consider noting whether a structured flag or disease-annotation update is planned?
- **`ACH-002047` (`HIRS-BM`)**: Annotated as uterine carcinosarcoma / MMMT (`UCS`) with no `PublicComments` entry, yet `PAX3::FOXO1` appears with moderate read support (`FFPM = 0.474`, `11` junction / `18` spanning). We are **not** claiming misidentification here—given that carcinosarcoma/MMMT can harbor heterologous mesenchymal differentiation, we would appreciate any verification on whether this reflects true tumor biology, low-level artifact, or sample-identity discordance.

### 2. Medium-Severity Context Notes (`unusual_fusion_context`, n = 3)

All three detections involve `EML4::ALK` (`specificity: moderate`), whose classic expected context in our catalog is `Lung` (`Lung; Lung Adenocarcinoma; Non-Small Cell Lung Cancer`). Because `EML4::ALK` has published rare occurrences outside lung cancer, we share these strictly as **annotation-verification notes**, **not** contamination claims:

| ModelID | CellLineName | RRID | Registered Lineage / Disease (Subtype / Code) | Detected Fusion (Raw) | FFPM (Junc / Span) |
| --- | --- | --- | --- | --- | --- |
| `ACH-001454` | `C10` | `CVCL_5245` | `Bowel` / `Colorectal Adenocarcinoma` (`Colon Adenocarcinoma`, `COAD`) | `EML4::ALK` (`EML4--ALK`) | `1.6628` (`71` / `71`) |
| `ACH-002065` | `HS-PSS` | `CVCL_8717` | `Peripheral Nervous System` / `Nerve Sheath Tumor` (`Malignant Peripheral Nerve Sheath Tumor`, `MPNST`) | `EML4::ALK` (`EML4--ALK`) | `0.649` (`30` / `36`) |
| `ACH-000933` | `SNU-324` | `CVCL_5051` | `Pancreas` / `Pancreatic Adenocarcinoma` (`PAAD`) | `EML4::ALK` (`EML4--ALK`) | `0.3758` (`18` / `27`) |

### 3. Contextual Note on `expected_fusion_absent` (n = 1)

- `ACH-001274` (`SW982`, `CVCL_1734`, `Soft Tissue` / `Synovial Sarcoma`, `SYNS`) had no `SS18::SSX1/2/4` call in `OmicsFusionFiltered.csv` at `FFPM >= 0.0` (`mismatch_scope = not_detected_in_filtered_calls`). Absence in filtered RNA-seq calls can reflect known fusion-negative biology, expression below filtering thresholds, or assay dropout, so this is **not** flagged as a mismatch or contamination.

### Suggested Manual STR / Cellosaurus Verification Checklist

1. **Cellosaurus RRID lookup**: Cross-check `CVCL_ZV94`, `CVCL_E060`, `CVCL_5245`, `CVCL_8717`, and `CVCL_5051` for misidentification notices, synonym mappings, or known cross-contamination reports.
2. **STR & SNP concordance**: Confirm STR profiles and SNP-fingerprint concordance against reference donor tissue or original establishment papers where available (especially for `ACH-001275` and `ACH-002047`).
3. **Raw fusion breakpoint & read support**: Inspect exon breakpoints, canonical reading frame, `JunctionReadCount`, `SpanningFragCount`, and `FFPM` in raw alignment/STAR-Fusion outputs.
4. **Lineage-marker & biological review**: Check lineage-defining gene expression and histology (e.g., heterologous rhabdomyoblastic differentiation in `UCS` for `HIRS-BM`, and established rare non-lung `EML4::ALK` reports for `C10`, `HS-PSS`, and `SNU-324`).
5. **Downstream cohort hygiene**: Confirm whether any annotation updates or structured QC flags should be referenced in future DepMap release notes for users filtering by `OncotreeLineage` / `OncotreePrimaryDisease`.

### Dataset Versions & SHA-256 Provenance

Audit generated on `2026-12-25T10:20:01+00:00` using `cancer-screen-qc v0.1.0` (`min_ffpm = 0.0`).

| Input | Release | File | Size (bytes) | SHA-256 |
| --- | --- | --- | ---: | --- |
| DepMap Model metadata | DepMap Public 24Q4 | `Model.csv` | `645,696` | `b7a0c1385e6cef30132b56aff61f1261d11e3f490490b355c430d32ee0dbdcfa` |
| DepMap filtered fusions | DepMap Public 24Q4 | `OmicsFusionFiltered.csv` | `11,409,659` | `4c697522de4485e0f581655fe8e900db739e12d457c5debc3083ae0db3e630f6` |
| Canonical fusion catalog | `cancer-screen-qc v0.1.0` | `config/canonical_fusions.yaml` | — | `d27e79688775e864fa6c829b13575a37b91c53d53009e61c96b667f3f711508f` |

### Reproduction Command

```bash
uv run cancer-screen-qc audit \
  --depmap-model data/Model.csv \
  --depmap-fusions data/OmicsFusionFiltered.csv \
  --min-ffpm 0.0 \
  --out results/
```

Thank you to the DepMap team for maintaining and sharing these invaluable open resources! Happy to provide any additional breakdown from `qc_lineage_fusion_alerts.csv` if helpful.
