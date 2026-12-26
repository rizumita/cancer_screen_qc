# PRISM / DepMap Community Draft: Cross-Screen Dose-Response Curve QC Notes (`slope <= 0`, STR Status, and Out-of-Range `IC50`)

> **Status**: Copy-paste-ready draft for **manual human review before posting**. No external post has been submitted automatically.
> **Research Use Only**: These notes come from an automated quality-control (QC) audit of public preclinical drug-screening tables and are intended solely to support reproducible filtering and documentation—not clinical decision-making.

---

**Suggested Forum Category**: PRISM / DepMap Drug Sensitivity & Documentation
**Suggested Title**: `[QC Audit] Cross-screen dose-response curve notes: PRISM Secondary (2,993 STR-passed negative-slope finite IC50s), CTRPv2, and GDSC1/2 out-of-range IC50s`

Hello PRISM, DepMap, and pharmacogenomics community,

While running an open-source pan-cancer QC CLI (`cancer-screen-qc v0.1.0`, MIT License) across **PRISM Secondary 19Q4**, **CTRPv2** (PharmacoSet via ORCESTRA), **GDSC1**, and **GDSC2** (Release 8.5), we audited `1,671,464` dose-response records (`1,647,267` evaluated; `24,197` CTRPv2 records missing measurement; `885,886` flagged on at least one rule, `53.78%` of evaluated / `53.0%` of total).

We are sharing these summary counts **separately by dataset**—because fitting libraries differ in Hill-slope sign conventions (`drc` vs `dr4pl`), parameter availability, dose-range columns, and STR metadata—along with suggested clean-data filter rules for downstream users.

### 1. Summary by Dataset (Non-Positive Slopes, STR Status, and Out-of-Range `IC50`)

| Dataset | Total Curves | Evaluated | `slope < 0` | `slope == 0` | `slope <= 0` w/ Finite `IC50` | STR-Passed (`passed_str_profiling == True`) w/ `slope <= 0` & Finite `IC50` | `IC50` Out of Range | `has_4pl_params` | STR Status Counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| **PRISM Secondary 19Q4** | `701,004` | `701,004` | **`192,155`** | `0` | **`3,049`** | **`2,993`** | `9,126` (`3,580` below / `5,546` above)\* | `true` | `passed`: `690,192`; `failed`: `10,812` |
| **CTRPv2** | `395,263` | `371,066` | **`65`** | **`20,907`** | `1` | **`0`** (`not_available`) | `57,561` (`1,685` below / `55,876` above) | `true` | `not_available`: `395,263` |
| **GDSC1 (Release 8.5)** | `333,161` | `333,161` | n/a | n/a | n/a | n/a | **`203,105`** (`2,386` below / `200,719` above) | `false` | `not_available`: `333,161` |
| **GDSC2 (Release 8.5)** | `242,036` | `242,036` | n/a | n/a | n/a | n/a | **`174,545`** (`740` below / `173,805` above) | `false` | `not_available`: `242,036` |

\* PRISM Secondary lacks per-row tested-dose columns in this release, so out-of-range `IC50` counts use fallback bounds `0.00061–10.0 µM` (`n_default_dose_range = 701,004`). GDSC1, GDSC2, and CTRPv2 all use row-measured `min_conc`/`max_conc` bounds.

### 2. PRISM Secondary 19Q4 Deep-Dive (`3,049` → `2,993` → `2,981` / `12` / `56`)

To avoid conflating distinct subsets, here is the exact breakdown of the **`192,155`** negative-slope curves in PRISM Secondary 19Q4:

- **`inverted_asymptote_reversed`**: `165,195` of `192,155` negative-slope fits also have reversed asymptotes (`lower_limit > upper_limit`), highlighting why checking asymptote ordering alongside slope sign is important to separate sign-convention effects from genuinely rising viability fits.
- **`slope <= 0` with finite `IC50`**: **`3,049`** (`ic50 > 0`: `3,036`; `ic50 == 0`: `13`):
  - **`str_status == "passed"` (`passed_str_profiling == True`)**: **`2,993`**
    - `ic50 > 0` & STR-passed: **`2,981`**
    - `ic50 == 0` & STR-passed: **`12`**
  - **`str_status == "failed"` (`passed_str_profiling == False`)**: **`56`**
  - **`str_status` `unknown` / `not_available`**: **`0`**
- Other PRISM Secondary flags: `extreme_asymptote = 245,806`, `low_r2` (`r2 < 0.3`) `= 392,886`, `auc_out_of_range` (`< 0` or `> 1.5`) `= 26,663`, `failed_str = 10,812`, `nonfinite_param = 20` (`n_flagged_curves = 429,704`, `61.3%`).
- **By screen (`inverted_slope` / total)**: `HTS002` (`167,920` / `602,495`), `MTS010` (`17,063` / `64,203`), `MTS006` (`6,776` / `33,472`), `MTS005` (`396` / `834`).

**Why this matters in practice**: In downstream clinical-exposure comparisons (e.g., `unbound Cmax / IC50`), failing to mask finite `IC50` values from negative-slope/low-`R²` fits can substantially inflate apparent potency ratios (for example, in our companion sarcoma analysis, unfiltered vs filtered handling shifts `METHOTREXATE`'s peak PK ratio from `1.92x` to `56.5x`).

**Illustrative PRISM Secondary examples** (from `results/qc_curve_anomalies.csv`):

| Screen | ModelID | Cell Line | Drug | `slope` | `r2` | `auc` | `ic50_uM` | `lower` | `upper` | `str_status` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `HTS002` | `ACH-000153` | `NCIH2052_PLEURA` | `belinostat` | `-0.6005` | `-0.0488` | `0.9558` | `7.82e-05` | `0.0148` | `1` | `passed` |
| `HTS002` | `ACH-000250` | `KMRC20_KIDNEY` | `flufenamic-acid` | `-2.9431` | `-0.0917` | `0.9952` | `0.000454` | `-0.9344` | `1` | `passed` |
| `HTS002` | `ACH-000711` | `JIMT1_BREAST` | `RGFP966` | `-2.8452` | `0.339` | `0.9203` | `0.0013` | `0.3527` | `1` | `passed` |
| `HTS002` | _(blank)_ | _(blank)_ | `AG-14361` | `-1.6639` | `0.0489` | `0.9701` | `0.0001034` | `0.4831` | `1` | `failed` |

### 3. CTRPv2 and GDSC1 / GDSC2 Distinctions

- **CTRPv2** (`lower_limit` normalized from percent to proportion scale; `auc_scale = normalized_0_1`; `r2` column absent):
  - `65` negative-slope curves (`slope < 0`) and `20,907` flat fits (`slope == 0`).
  - Only `1` curve has `slope <= 0` with a finite `IC50` (`CALU3` / `NEOPELTOLIDE`, `slope = 0`, `auc = 0.5`, `ic50_uM = 1e-06`, `str_status = not_available`).
  - **STR honesty**: CTRPv2 carries no STR-profiling column, so all `395,263` rows are reported as **`not_available`** and are **never** counted as `passed`.
- **GDSC1 (`203,105` / `333,161`, `60.96%`) and GDSC2 (`174,545` / `242,036`, `72.12%`)**:
  - Neither fitted table provides 4PL `slope`, `r2`, asymptote, or STR columns (`has_4pl_params = false`).
  - Out-of-range `IC50` values (predominantly `above max_conc`: `200,719` in GDSC1, `173,805` in GDSC2) are expected mathematical extrapolations for inactive or weakly active drug–line pairs—**not** data-corruption bugs. The practical implication is to **censor extrapolated `IC50` values to tested bounds** (or analyze normalized `AUC`) rather than treating extrapolated numbers as exact potencies.

### 4. Recommended Clean-Data Filter Rules

| Rule | Expression | Affected (All Datasets) | Evaluable | Applicable Datasets | Missing-Column Policy |
| --- | --- | ---: | ---: | --- | --- |
| `drop_inverted_slope` | `slope > 0` | `213,127` | `1,072,070` | `PRISM_Secondary`, `CTRPv2` | `skip_when_column_absent` |
| `drop_extreme_asymptotes` | `0.0 <= upper_limit <= 2.0 and -0.5 <= lower_limit <= 2.0 and lower_limit <= upper_limit` | `245,806` | `1,072,070` | `PRISM_Secondary`, `CTRPv2` | `evaluate_present_bounds_only_after_scale_normalization` |
| `min_r2_filter` | `r2 >= 0.3` | `392,886` | `701,004` | `PRISM_Secondary` | `skip_when_column_absent` |
| `censor_ic50_to_dose_range` | `dose_range_min_uM <= ic50_uM <= dose_range_max_uM` | `444,337` | `1,182,266` | `PRISM_Secondary`, `GDSC1`, `GDSC2`, `CTRPv2` | `fallback_to_defaults_0.00061_to_10.0_uM` |
| `clip_or_drop_invalid_auc` | `0.0 <= auc <= 1.5` (`auc_scale == 'normalized_0_1'`) | `26,663` | `1,647,267` | `PRISM_Secondary`, `GDSC1`, `GDSC2`, `CTRPv2` | `skip_on_raw_ctd2_unnormalized_auc` |
| `drop_failed_str_profiling` | `str_status != 'failed'` | `10,812` | `701,004` | `PRISM_Secondary` | `mark_not_available_do_not_treat_as_passed` |

### 5. Constructive Upstream Suggestions

1. Document the Hill-slope sign convention and `lower_limit` / `upper_limit` ordering explicitly in release notes (especially for `PRISM Secondary`, where `165,195` of `192,155` negative-slope fits have reversed asymptotes).
2. Consider masking or flagging finite `ic50` estimates when `slope <= 0` (especially `IC50 > 0` with low `R²`) so downstream analyses do not inadvertently treat non-converged or inverted fits as potent hits.
3. Encourage users of GDSC1/GDSC2 and CTRPv2 to censor extrapolated `IC50` values outside per-row tested concentrations and to track STR-status availability explicitly rather than defaulting missing metadata to `passed`.

### 6. Dataset Versions & SHA-256 Provenance

Audit generated on `2026-12-25T10:20:01+00:00` using `cancer-screen-qc v0.1.0` (`min_r2 = 0.3`, `max_auc = 1.5`, fallback dose range `0.00061–10.0 µM`).

| Dataset | Release | File | Size (bytes) | SHA-256 |
| --- | --- | --- | ---: | --- |
| PRISM Secondary | PRISM Secondary 19Q4 | `secondary-screen-dose-response-curve-parameters.csv` | `264,340,589` | `88d1013506e0cd6f191a51c5f3fdd3fb2be54f8afb4e19a5d1f8538e81fbfec8` |
| CTRPv2 | PharmacoSet (Zenodo `3905470` / ORCESTRA) | `CTRPv2.rds` | `43,118,179` | `8587d711265261ee23498c3d18efe74f149134e38fd27dc2047b4259a54ccb28` |
| GDSC1 | GDSC Release 8.5 | `GDSC1_fitted_dose_response_27Oct23.xlsx` | `29,353,210` | `837b0686500fde75179e490de08f034abd9f882d8b0253d637bafe83e156dafd` |
| GDSC2 | GDSC Release 8.5 | `GDSC2_fitted_dose_response_27Oct23.xlsx` | `21,330,376` | `f950a7027be265f8a7a74220a27fd18cbd368485349bd8c2048e88bb1cd07560` |

### Reproduction Command

```bash
uv run cancer-screen-qc audit \
  --prism-secondary data/secondary-screen-dose-response-curve-parameters.csv \
  --gdsc data/GDSC2_fitted_dose_response_27Oct23.xlsx \
  --gdsc data/GDSC1_fitted_dose_response_27Oct23.xlsx \
  --ctrp data/CTRPv2.rds \
  --min-r2 0.3 --max-auc 1.5 \
  --min-dose-um 0.00061 --max-dose-um 10.0 \
  --out results/
```

Thank you to the PRISM, DepMap, CTD²/ORCESTRA, and GDSC teams for releasing curve-level parameters that make this kind of reproducibility audit possible!
