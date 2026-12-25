"""M-C: Dose-Response Curve Sanity Audit.

Hardening notes:
- **P1-1**: Audits normalized ``lower_limit`` (0..1 proportion scale) and records
  per-dataset ``scale_normalization`` metadata.
- **P1-2**: Prefers row-level measured ``min_conc`` / ``max_conc`` when finite &
  positive, falling back to default thresholds only when missing. Separates
  ``flag_ic50_below_min_conc`` and ``flag_ic50_above_max_conc`` and records
  ``dose_range_min_uM``, ``dose_range_max_uM``, ``dose_range_source``.
- **P1-5**: Evaluates ``flag_auc_out_of_range`` ONLY when ``auc_scale`` is
  ``"normalized_0_1"`` (or absent for known 0..1 datasets); skips on
  ``"raw_ctd2_unnormalized"``. Never treats ``ec50_uM`` as ``ic50_uM``.
- **P1-6 & P2-1/2**: Explicit 4-state ``str_status`` (``passed`` / ``failed`` /
  ``unknown`` / ``not_available``). Counts ``n_inverted_with_finite_ic50_passed_str``
  strictly when ``str_status == "passed"`` (PRISM=2,993, CTRP=0). Separates
  ``slope < 0``, ``slope == 0``, ``IC50 > 0``, ``IC50 == 0``, and reversed asymptotes.
- **P2-12 & P2-17**: Tracks ``eval_status`` (``evaluated`` / ``missing_measurement`` /
  ``insufficient_parameters``) and annotates every recommended filter rule with
  ``applicable_datasets``, ``required_columns``, ``n_evaluable``, and
  ``missing_column_policy``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

_ANOMALY_COLUMNS = [
    "dataset",
    "screen_id",
    "model_id",
    "cell_line_name",
    "drug_name",
    "broad_id",
    "eval_status",
    "slope",
    "r2",
    "upper_limit",
    "lower_limit",
    "auc",
    "auc_scale",
    "ic50_uM",
    "ec50_uM",
    "dose_range_min_uM",
    "dose_range_max_uM",
    "dose_range_source",
    "str_status",
    "passed_str_profiling",
    "flag_inverted_slope",
    "flag_negative_slope",
    "flag_zero_slope",
    "flag_inverted_with_finite_ic50",
    "flag_extreme_asymptote",
    "flag_low_r2",
    "flag_ic50_below_min_conc",
    "flag_ic50_above_max_conc",
    "flag_ic50_out_of_range",
    "flag_auc_out_of_range",
    "flag_failed_str",
    "flag_nonfinite_param",
    "flags",
]


def _to_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col].astype("object").fillna("").astype(str)
    return pd.Series("", index=df.index, dtype="object")


def _compute_str_status(df: pd.DataFrame) -> pd.Series:
    """Return 4-state STR profiling status: passed | failed | unknown | not_available."""
    if "passed_str_profiling" not in df.columns:
        return pd.Series("not_available", index=df.index, dtype="object")

    s = df["passed_str_profiling"]
    out = pd.Series("unknown", index=df.index, dtype="object")
    if pd.api.types.is_bool_dtype(s):
        notna = s.notna()
        out = out.mask(notna & s.fillna(False).astype(bool), "passed")
        out = out.mask(notna & (~s.fillna(True).astype(bool)), "failed")
        return out

    raw = s.astype("object").fillna("").astype(str).str.strip().str.lower()
    out = out.mask(raw.isin({"true", "1", "t", "yes", "pass", "passed"}), "passed")
    out = out.mask(raw.isin({"false", "0", "f", "no", "fail", "failed"}), "failed")
    return out


def _safe_rate(num: int, den: int) -> float:
    if den <= 0:
        return 0.0
    val = float(num) / float(den)
    return 0.0 if (math.isnan(val) or math.isinf(val)) else round(val, 4)


def _audit_single_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    *,
    min_r2: float,
    max_auc: float,
    min_dose_uM: float,
    max_dose_uM: float,
    ic50_candidates: tuple[str, ...],
    ec50_candidates: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    if df is None or df.empty:
        return pd.DataFrame(columns=_ANOMALY_COLUMNS), {}, pd.DataFrame()

    # Numeric extraction (strictly separating IC50 vs EC50)
    slope_col = next((c for c in ("slope", "hill_slope") if c in df.columns), None)
    r2_col = "r2" if "r2" in df.columns else None
    upper_col = "upper_limit" if "upper_limit" in df.columns else None
    lower_col = "lower_limit" if "lower_limit" in df.columns else None
    auc_col = "auc" if "auc" in df.columns else None
    ic50_col = next((c for c in ic50_candidates if c in df.columns), None)
    ec50_col = next((c for c in ec50_candidates if c in df.columns), None)

    has_any_response_col = any(
        c is not None
        for c in (slope_col, r2_col, upper_col, lower_col, auc_col, ic50_col, ec50_col)
    )

    slope = _to_numeric_series(df, slope_col) if slope_col else pd.Series(np.nan, index=df.index, dtype="float64")
    r2 = _to_numeric_series(df, r2_col) if r2_col else pd.Series(np.nan, index=df.index, dtype="float64")
    upper = _to_numeric_series(df, upper_col) if upper_col else pd.Series(np.nan, index=df.index, dtype="float64")
    lower = _to_numeric_series(df, lower_col) if lower_col else pd.Series(np.nan, index=df.index, dtype="float64")
    auc = _to_numeric_series(df, auc_col) if auc_col else pd.Series(np.nan, index=df.index, dtype="float64")
    ic50 = _to_numeric_series(df, ic50_col) if ic50_col else pd.Series(np.nan, index=df.index, dtype="float64")
    ec50 = _to_numeric_series(df, ec50_col) if ec50_col else pd.Series(np.nan, index=df.index, dtype="float64")

    # P1-1: Scale normalization metadata
    ll_scale_vals: list[str] = []
    if "lower_limit_scale" in df.columns:
        ll_scale_vals = sorted(
            {
                v
                for v in df["lower_limit_scale"].astype("object").fillna("").astype(str).str.strip().unique()
                if v
            }
        )
    elif lower_col is not None:
        ll_scale_vals = ["proportion"]

    # P1-5: AUC scale handling (skip range check on raw unnormalized CTD^2 AUC)
    if "auc_scale" in df.columns:
        auc_scale_series = (
            df["auc_scale"].astype("object").fillna("normalized_0_1").astype(str).str.strip()
        )
        auc_scale_series = auc_scale_series.replace("", "normalized_0_1")
    else:
        auc_scale_series = pd.Series("normalized_0_1", index=df.index, dtype="object")
    auc_scale_vals = sorted(auc_scale_series.unique().tolist())
    auc_is_normalized = auc_scale_series == "normalized_0_1"

    # Detect +/-inf BEFORE sanitizing
    nonfinite = (
        np.isinf(slope)
        | np.isinf(r2)
        | np.isinf(upper)
        | np.isinf(lower)
        | np.isinf(auc)
        | np.isinf(ic50)
        | np.isinf(ec50)
    )

    slope = slope.replace([np.inf, -np.inf], np.nan)
    r2 = r2.replace([np.inf, -np.inf], np.nan)
    upper = upper.replace([np.inf, -np.inf], np.nan)
    lower = lower.replace([np.inf, -np.inf], np.nan)
    auc = auc.replace([np.inf, -np.inf], np.nan)
    ic50 = ic50.replace([np.inf, -np.inf], np.nan)
    ec50 = ec50.replace([np.inf, -np.inf], np.nan)

    # P2-12: Explicit evaluation status
    if not has_any_response_col:
        eval_status = pd.Series("insufficient_parameters", index=df.index, dtype="object")
    else:
        any_measured = (
            slope.notna()
            | r2.notna()
            | upper.notna()
            | lower.notna()
            | auc.notna()
            | ic50.notna()
            | ec50.notna()
            | nonfinite
        )
        eval_status = pd.Series(
            np.where(any_measured, "evaluated", "missing_measurement"),
            index=df.index,
            dtype="object",
        )

    # P1-2: Row-level measured dose range (fallback to default thresholds)
    row_min = _to_numeric_series(df, "min_conc").replace([np.inf, -np.inf], np.nan)
    row_max = _to_numeric_series(df, "max_conc").replace([np.inf, -np.inf], np.nan)
    valid_row_min = row_min.notna() & (row_min > 0.0)
    valid_row_max = row_max.notna() & (row_max > 0.0)
    both_valid = valid_row_min & valid_row_max & (row_max > row_min)

    eff_min = pd.Series(
        np.where(both_valid, row_min, np.where(valid_row_min & ~valid_row_max, row_min, min_dose_uM)),
        index=df.index,
        dtype="float64",
    )
    eff_max = pd.Series(
        np.where(both_valid, row_max, np.where(valid_row_max & ~valid_row_min, row_max, max_dose_uM)),
        index=df.index,
        dtype="float64",
    )
    # Guard against accidental inversion if only one side came from row
    eff_bad_order = eff_max <= eff_min
    if eff_bad_order.any():
        eff_min = eff_min.mask(eff_bad_order, min_dose_uM)
        eff_max = eff_max.mask(eff_bad_order, max_dose_uM)
        both_valid = both_valid & (~eff_bad_order)

    dose_range_source = pd.Series(
        np.where(both_valid, "row_measured", "default_threshold"),
        index=df.index,
        dtype="object",
    )

    # P1-6 & P2-1/2: 4-state STR status and separated slope/IC50 sub-categories
    str_status = _compute_str_status(df)
    str_passed_mask = str_status == "passed"
    flag_failed_str = str_status == "failed"

    flag_neg_slope = slope.notna() & (slope < 0.0)
    flag_zero_slope = slope.notna() & (slope == 0.0)
    flag_inverted = flag_neg_slope | flag_zero_slope
    flag_inverted_finite_ic50 = flag_inverted & ic50.notna()
    flag_inv_fin_str_passed = flag_inverted_finite_ic50 & str_passed_mask
    flag_inv_pos_str_passed = flag_inv_fin_str_passed & (ic50 > 0.0)
    flag_inv_zero_str_passed = flag_inv_fin_str_passed & (ic50 == 0.0)
    flag_inv_asym_rev = flag_neg_slope & upper.notna() & lower.notna() & (lower > upper)

    flag_extreme_asym = (
        (upper.notna() & ((upper < 0.0) | (upper > 2.0)))
        | (lower.notna() & ((lower < -0.5) | (lower > 2.0)))
        | (upper.notna() & lower.notna() & (lower > upper))
    )
    flag_low_r2 = r2.notna() & (r2 < min_r2)
    flag_ic50_below = ic50.notna() & (ic50 < eff_min)
    flag_ic50_above = ic50.notna() & (ic50 > eff_max)
    flag_ic50_oor = flag_ic50_below | flag_ic50_above

    # P1-5: Check AUC range ONLY on normalized 0..1 AUC rows
    flag_auc_oor = auc.notna() & auc_is_normalized & ((auc < 0.0) | (auc > max_auc))
    n_auc_skipped_unnorm = int((auc.notna() & (~auc_is_normalized)).sum())

    any_flag = (
        flag_inverted
        | flag_extreme_asym
        | flag_low_r2
        | flag_ic50_oor
        | flag_auc_oor
        | flag_failed_str
        | nonfinite
    )

    screen_series = _pick_col(df, ("screen_id",))
    model_series = _pick_col(df, ("depmap_id", "ModelID", "sanger_model_id"))
    cell_series = _pick_col(df, ("ccle_name", "cell_line_name"))
    drug_series = _pick_col(df, ("name", "drug_name"))
    broad_series = _pick_col(df, ("broad_id",))
    str_raw_series = (
        df["passed_str_profiling"]
        if "passed_str_profiling" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="object")
    )

    n_total = int(len(df))
    n_evaluated = int((eval_status == "evaluated").sum())
    n_missing = int((eval_status == "missing_measurement").sum())
    n_insufficient = int((eval_status == "insufficient_parameters").sum())
    n_flagged = int(any_flag.sum())
    n_flagged_evaluated = int((any_flag & (eval_status == "evaluated")).sum())
    flagged_rate_evaluated = _safe_rate(n_flagged_evaluated, n_evaluated)
    flagged_rate_of_total = _safe_rate(n_flagged, n_total)

    flag_counts = {
        "inverted_slope": int(flag_inverted.sum()),
        "negative_slope": int(flag_neg_slope.sum()),
        "zero_slope": int(flag_zero_slope.sum()),
        "inverted_asymptote_reversed": int(flag_inv_asym_rev.sum()),
        "inverted_with_finite_ic50": int(flag_inverted_finite_ic50.sum()),
        "inverted_with_finite_ic50_passed_str": int(flag_inv_fin_str_passed.sum()),
        "inverted_with_positive_ic50_passed_str": int(flag_inv_pos_str_passed.sum()),
        "inverted_with_zero_ic50_passed_str": int(flag_inv_zero_str_passed.sum()),
        "extreme_asymptote": int(flag_extreme_asym.sum()),
        "low_r2": int(flag_low_r2.sum()),
        "ic50_below_min_conc": int(flag_ic50_below.sum()),
        "ic50_above_max_conc": int(flag_ic50_above.sum()),
        "ic50_out_of_range": int(flag_ic50_oor.sum()),
        "auc_out_of_range": int(flag_auc_oor.sum()),
        "failed_str": int(flag_failed_str.sum()),
        "nonfinite_param": int(nonfinite.sum()),
    }

    present_cols = sorted(
        {
            name
            for name, present in (
                ("slope", slope_col is not None),
                ("r2", r2_col is not None),
                ("upper_limit", upper_col is not None),
                ("lower_limit", lower_col is not None),
                ("auc", auc_col is not None),
                ("ic50", ic50_col is not None),
                ("ec50", ec50_col is not None),
                ("min_conc", "min_conc" in df.columns),
                ("max_conc", "max_conc" in df.columns),
                ("passed_str_profiling", "passed_str_profiling" in df.columns),
            )
            if present
        }
    )

    evaluable_counts = {
        "slope": int(slope.notna().sum()),
        "r2": int(r2.notna().sum()),
        "asymptotes": int((upper.notna() | lower.notna()).sum()),
        "ic50": int(ic50.notna().sum()),
        "auc_normalized": int((auc.notna() & auc_is_normalized).sum()),
        "str_profiling": int(str_status.isin({"passed", "failed"}).sum()),
    }

    ds_stats: dict[str, Any] = {
        "n_total_curves": n_total,
        "n_evaluated": n_evaluated,
        "n_flagged_evaluated": n_flagged_evaluated,
        "n_missing_measurement": n_missing,
        "n_insufficient_parameters": n_insufficient,
        "n_flagged_curves": n_flagged,
        "flagged_rate": flagged_rate_evaluated,
        "flagged_rate_evaluated": flagged_rate_evaluated,
        "flagged_rate_of_total": flagged_rate_of_total,
        "n_valid_auc": int(auc.notna().sum()),
        "n_auc_range_skipped_unnormalized": n_auc_skipped_unnorm,
        "n_finite_ic50": int(ic50.notna().sum()),
        "n_finite_ec50": int(ec50.notna().sum()),
        "n_row_measured_dose_range": int((dose_range_source == "row_measured").sum()),
        "n_default_dose_range": int((dose_range_source == "default_threshold").sum()),
        "flag_counts": flag_counts,
        "str_status_counts": {str(k): int(v) for k, v in str_status.value_counts().items()},
        "has_4pl_params": bool(any(c is not None for c in (slope_col, r2_col, upper_col, lower_col))),
        "present_columns": present_cols,
        "evaluable_counts": evaluable_counts,
        "scale_normalization": {
            "lower_limit_scale": ll_scale_vals,
            "auc_scale": auc_scale_vals,
            "ic50_column_used": ic50_col,
            "ec50_column_used": ec50_col,
        },
    }

    summary_frame = pd.DataFrame(
        {
            "dataset": dataset_name,
            "screen_id": screen_series,
            "drug_name": drug_series,
            "eval_status": eval_status,
            "any_flag": any_flag,
            "flag_inverted_slope": flag_inverted,
            "flag_negative_slope": flag_neg_slope,
            "flag_zero_slope": flag_zero_slope,
            "flag_extreme_asymptote": flag_extreme_asym,
            "flag_low_r2": flag_low_r2,
            "flag_ic50_out_of_range": flag_ic50_oor,
            "flag_auc_out_of_range": flag_auc_oor,
            "flag_failed_str": flag_failed_str,
            "flag_nonfinite_param": nonfinite,
        }
    )

    if n_flagged == 0:
        return pd.DataFrame(columns=_ANOMALY_COLUMNS), ds_stats, summary_frame

    mask = any_flag
    out = pd.DataFrame(
        {
            "dataset": dataset_name,
            "screen_id": screen_series[mask],
            "model_id": model_series[mask],
            "cell_line_name": cell_series[mask],
            "drug_name": drug_series[mask],
            "broad_id": broad_series[mask],
            "eval_status": eval_status[mask],
            "slope": slope[mask],
            "r2": r2[mask],
            "upper_limit": upper[mask],
            "lower_limit": lower[mask],
            "auc": auc[mask],
            "auc_scale": auc_scale_series[mask],
            "ic50_uM": ic50[mask],
            "ec50_uM": ec50[mask],
            "dose_range_min_uM": eff_min[mask],
            "dose_range_max_uM": eff_max[mask],
            "dose_range_source": dose_range_source[mask],
            "str_status": str_status[mask],
            "passed_str_profiling": str_raw_series[mask],
            "flag_inverted_slope": flag_inverted[mask].astype(bool),
            "flag_negative_slope": flag_neg_slope[mask].astype(bool),
            "flag_zero_slope": flag_zero_slope[mask].astype(bool),
            "flag_inverted_with_finite_ic50": flag_inverted_finite_ic50[mask].astype(bool),
            "flag_extreme_asymptote": flag_extreme_asym[mask].astype(bool),
            "flag_low_r2": flag_low_r2[mask].astype(bool),
            "flag_ic50_below_min_conc": flag_ic50_below[mask].astype(bool),
            "flag_ic50_above_max_conc": flag_ic50_above[mask].astype(bool),
            "flag_ic50_out_of_range": flag_ic50_oor[mask].astype(bool),
            "flag_auc_out_of_range": flag_auc_oor[mask].astype(bool),
            "flag_failed_str": flag_failed_str[mask].astype(bool),
            "flag_nonfinite_param": nonfinite[mask].astype(bool),
        }
    )

    label_map = (
        ("flag_negative_slope", "negative_slope"),
        ("flag_zero_slope", "zero_slope"),
        ("flag_inverted_with_finite_ic50", "inverted_with_finite_ic50"),
        ("flag_extreme_asymptote", "extreme_asymptote"),
        ("flag_low_r2", "low_r2"),
        ("flag_ic50_below_min_conc", "ic50_below_min_conc"),
        ("flag_ic50_above_max_conc", "ic50_above_max_conc"),
        ("flag_auc_out_of_range", "auc_out_of_range"),
        ("flag_failed_str", "failed_str"),
        ("flag_nonfinite_param", "nonfinite_param"),
    )
    flag_strings = pd.Series("", index=out.index, dtype="object")
    for col, short_name in label_map:
        hit = out[col]
        flag_strings = np.where(
            hit,
            np.where(flag_strings == "", short_name, flag_strings + ";" + short_name),
            flag_strings,
        )
    out["flags"] = flag_strings
    out = out[_ANOMALY_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out, ds_stats, summary_frame


def run_curve_sanity_audit(
    *,
    prism_secondary_df: pd.DataFrame | None = None,
    gdsc_df: pd.DataFrame | None = None,
    ctrp_df: pd.DataFrame | None = None,
    min_r2: float = 0.3,
    max_auc: float = 1.5,
    min_dose_uM: float = 0.00061,
    max_dose_uM: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit dose-response curve fit sanity across PRISM Secondary, GDSC, and CTRP."""
    frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    dataset_stats: dict[str, dict[str, Any]] = {}

    raw_inputs = (
        ("PRISM_Secondary", prism_secondary_df, ("ic50", "ic50_uM"), ("ec50", "ec50_uM")),
        ("GDSC", gdsc_df, ("ic50_uM", "ic50"), ("ec50_uM", "ec50")),
        ("CTRP", ctrp_df, ("ic50_uM", "ic50"), ("ec50_uM", "ec50")),
    )
    for default_name, df, ic50_cols, ec50_cols in raw_inputs:
        if df is None or df.empty:
            continue
        # Support stacked GDSC1 + GDSC2 in a single DataFrame
        if default_name != "PRISM_Secondary" and "dataset" in df.columns:
            ds_vals = df["dataset"].astype("object").fillna("").astype(str).str.strip()
            unique_ds = [d for d in sorted(ds_vals.unique().tolist()) if d]
            if len(unique_ds) > 1:
                sub_items = [(d, df[ds_vals == d]) for d in unique_ds]
            elif len(unique_ds) == 1:
                sub_items = [(unique_ds[0], df)]
            else:
                sub_items = [(default_name, df)]
        else:
            sub_items = [(default_name, df)]

        for ds_key, sub_df in sub_items:
            anom, ds_st, sframe = _audit_single_dataset(
                sub_df,
                ds_key,
                min_r2=min_r2,
                max_auc=max_auc,
                min_dose_uM=min_dose_uM,
                max_dose_uM=max_dose_uM,
                ic50_candidates=ic50_cols,
                ec50_candidates=ec50_cols,
            )
            dataset_stats[ds_key] = ds_st
            if not anom.empty:
                frames.append(anom)
            if not sframe.empty:
                summary_frames.append(sframe)

    if frames:
        anomalies_df = pd.concat(frames, ignore_index=True)
        anomalies_df = anomalies_df.replace([np.inf, -np.inf], np.nan)
    else:
        anomalies_df = pd.DataFrame(columns=_ANOMALY_COLUMNS)

    total_curves = int(sum(d["n_total_curves"] for d in dataset_stats.values()))
    total_evaluated = int(sum(d["n_evaluated"] for d in dataset_stats.values()))
    total_flagged_evaluated = int(sum(d["n_flagged_evaluated"] for d in dataset_stats.values()))
    total_missing = int(sum(d["n_missing_measurement"] for d in dataset_stats.values()))
    total_insufficient = int(sum(d["n_insufficient_parameters"] for d in dataset_stats.values()))
    total_flagged = int(sum(d["n_flagged_curves"] for d in dataset_stats.values()))
    total_flagged_rate_evaluated = _safe_rate(total_flagged_evaluated, total_evaluated)
    total_flagged_rate_of_total = _safe_rate(total_flagged, total_curves)
    total_auc_skipped_unnorm = int(
        sum(d["n_auc_range_skipped_unnormalized"] for d in dataset_stats.values())
    )

    total_flag_counts: dict[str, int] = {
        "inverted_slope": 0,
        "negative_slope": 0,
        "zero_slope": 0,
        "inverted_asymptote_reversed": 0,
        "inverted_with_finite_ic50": 0,
        "inverted_with_finite_ic50_passed_str": 0,
        "inverted_with_positive_ic50_passed_str": 0,
        "inverted_with_zero_ic50_passed_str": 0,
        "extreme_asymptote": 0,
        "low_r2": 0,
        "ic50_below_min_conc": 0,
        "ic50_above_max_conc": 0,
        "ic50_out_of_range": 0,
        "auc_out_of_range": 0,
        "failed_str": 0,
        "nonfinite_param": 0,
    }
    for d in dataset_stats.values():
        for k, v in d["flag_counts"].items():
            total_flag_counts[k] = total_flag_counts.get(k, 0) + int(v)

    per_screen: list[dict[str, Any]] = []
    top_drugs: list[dict[str, Any]] = []
    top_inverted_drugs: list[dict[str, Any]] = []

    if summary_frames:
        all_s = pd.concat(summary_frames, ignore_index=True)

        scr_grp = (
            all_s[all_s["screen_id"] != ""]
            .groupby(["dataset", "screen_id"], as_index=False)
            .agg(
                n_total=("any_flag", "size"),
                n_flagged=("any_flag", "sum"),
                n_inverted_slope=("flag_inverted_slope", "sum"),
                n_negative_slope=("flag_negative_slope", "sum"),
                n_zero_slope=("flag_zero_slope", "sum"),
                n_extreme_asymptote=("flag_extreme_asymptote", "sum"),
                n_low_r2=("flag_low_r2", "sum"),
                n_ic50_out_of_range=("flag_ic50_out_of_range", "sum"),
                n_auc_out_of_range=("flag_auc_out_of_range", "sum"),
                n_failed_str=("flag_failed_str", "sum"),
            )
        )
        for _, r in scr_grp.sort_values("n_flagged", ascending=False).iterrows():
            per_screen.append(
                {
                    "dataset": str(r["dataset"]),
                    "screen_id": str(r["screen_id"]),
                    "n_total": int(r["n_total"]),
                    "n_flagged": int(r["n_flagged"]),
                    "flagged_rate": _safe_rate(int(r["n_flagged"]), int(r["n_total"])),
                    "n_inverted_slope": int(r["n_inverted_slope"]),
                    "n_negative_slope": int(r["n_negative_slope"]),
                    "n_zero_slope": int(r["n_zero_slope"]),
                    "n_extreme_asymptote": int(r["n_extreme_asymptote"]),
                    "n_low_r2": int(r["n_low_r2"]),
                    "n_ic50_out_of_range": int(r["n_ic50_out_of_range"]),
                    "n_auc_out_of_range": int(r["n_auc_out_of_range"]),
                    "n_failed_str": int(r["n_failed_str"]),
                }
            )

        drug_grp = (
            all_s[all_s["drug_name"] != ""]
            .groupby(["dataset", "drug_name"], as_index=False)
            .agg(
                n_total=("any_flag", "size"),
                n_flagged=("any_flag", "sum"),
                n_inverted_slope=("flag_inverted_slope", "sum"),
                n_ic50_out_of_range=("flag_ic50_out_of_range", "sum"),
                n_auc_out_of_range=("flag_auc_out_of_range", "sum"),
            )
        )
        for _, r in drug_grp.sort_values(
            ["n_flagged", "n_inverted_slope"], ascending=[False, False]
        ).head(25).iterrows():
            top_drugs.append(
                {
                    "dataset": str(r["dataset"]),
                    "drug_name": str(r["drug_name"]),
                    "n_total": int(r["n_total"]),
                    "n_flagged": int(r["n_flagged"]),
                    "flagged_rate": _safe_rate(int(r["n_flagged"]), int(r["n_total"])),
                    "n_inverted_slope": int(r["n_inverted_slope"]),
                    "n_ic50_out_of_range": int(r["n_ic50_out_of_range"]),
                    "n_auc_out_of_range": int(r["n_auc_out_of_range"]),
                }
            )

        inv_grp = drug_grp[drug_grp["n_inverted_slope"] > 0].sort_values(
            ["n_inverted_slope", "n_total"], ascending=[False, False]
        )
        for _, r in inv_grp.head(20).iterrows():
            top_inverted_drugs.append(
                {
                    "dataset": str(r["dataset"]),
                    "drug_name": str(r["drug_name"]),
                    "n_total": int(r["n_total"]),
                    "n_inverted_slope": int(r["n_inverted_slope"]),
                    "inverted_rate": _safe_rate(int(r["n_inverted_slope"]), int(r["n_total"])),
                }
            )

    # P2-17: Dataset-aware recommended filter rules with required_columns & n_evaluable
    def _rule_applicability(eval_key: str) -> tuple[list[str], int]:
        ds_list = [
            ds for ds, st in dataset_stats.items() if st["evaluable_counts"].get(eval_key, 0) > 0
        ]
        n_eval = int(sum(st["evaluable_counts"].get(eval_key, 0) for st in dataset_stats.values()))
        return ds_list, n_eval

    slope_ds, slope_n = _rule_applicability("slope")
    asym_ds, asym_n = _rule_applicability("asymptotes")
    r2_ds, r2_n = _rule_applicability("r2")
    ic50_ds, ic50_n = _rule_applicability("ic50")
    auc_ds, auc_n = _rule_applicability("auc_normalized")
    str_ds, str_n = _rule_applicability("str_profiling")

    recommended_rules: list[dict[str, Any]] = [
        {
            "rule": "drop_inverted_slope",
            "expression": "slope > 0",
            "affected_count": total_flag_counts["inverted_slope"],
            "applicable_datasets": slope_ds,
            "required_columns": ["slope (or hill_slope)"],
            "n_evaluable": slope_n,
            "missing_column_policy": "skip_when_column_absent",
            "rationale": "Inverted or flat 4PL fits (slope <= 0) should be reviewed separately; finite IC50 values from negative-slope fits can overestimate potency/clinical exposure ratios.",
        },
        {
            "rule": "drop_extreme_asymptotes",
            "expression": "0.0 <= upper_limit <= 2.0 and -0.5 <= lower_limit <= 2.0 and lower_limit <= upper_limit",
            "affected_count": total_flag_counts["extreme_asymptote"],
            "applicable_datasets": asym_ds,
            "required_columns": ["upper_limit", "lower_limit (proportion 0..1 scale)"],
            "n_evaluable": asym_n,
            "missing_column_policy": "evaluate_present_bounds_only_after_scale_normalization",
            "rationale": "Physically implausible upper/lower asymptotes (after percentage-to-proportion normalization) indicate non-converged fits or technical artifacts.",
        },
        {
            "rule": "min_r2_filter",
            "expression": f"r2 >= {min_r2}",
            "affected_count": total_flag_counts["low_r2"],
            "applicable_datasets": r2_ds,
            "required_columns": ["r2"],
            "n_evaluable": r2_n,
            "missing_column_policy": "skip_when_column_absent",
            "rationale": "Low goodness-of-fit curves carry unstable IC50/EC50 estimates.",
        },
        {
            "rule": "censor_ic50_to_dose_range",
            "expression": "dose_range_min_uM <= ic50_uM <= dose_range_max_uM",
            "affected_count": total_flag_counts["ic50_out_of_range"],
            "applicable_datasets": ic50_ds,
            "required_columns": ["ic50_uM", "min_conc/max_conc (optional; defaults used if absent)"],
            "n_evaluable": ic50_n,
            "missing_column_policy": f"fallback_to_defaults_{min_dose_uM}_to_{max_dose_uM}_uM",
            "rationale": "Extrapolated IC50 values outside tested concentrations should be censored as bounds rather than treated as exact measurements.",
        },
        {
            "rule": "clip_or_drop_invalid_auc",
            "expression": f"0.0 <= auc <= {max_auc} (where auc_scale == 'normalized_0_1')",
            "affected_count": total_flag_counts["auc_out_of_range"],
            "applicable_datasets": auc_ds,
            "required_columns": ["auc", "auc_scale"],
            "n_evaluable": auc_n,
            "missing_column_policy": "skip_on_raw_ctd2_unnormalized_auc",
            "rationale": "Negative or extreme normalized AUC values indicate baseline normalization errors or hormetic artifacts; unnormalized CTD^2 raw AUCs are excluded from this threshold.",
        },
        {
            "rule": "drop_failed_str_profiling",
            "expression": "str_status != 'failed'",
            "affected_count": total_flag_counts["failed_str"],
            "applicable_datasets": str_ds,
            "required_columns": ["passed_str_profiling"],
            "n_evaluable": str_n,
            "missing_column_policy": "mark_not_available_do_not_treat_as_passed",
            "rationale": "Cell lines that explicitly failed STR profiling risk misattribution; datasets without STR status are tracked as 'not_available'.",
        },
    ]

    scale_normalization = {
        ds: st["scale_normalization"] for ds, st in dataset_stats.items()
    }

    stats: dict[str, Any] = {
        "n_total_curves": total_curves,
        "n_evaluated": total_evaluated,
        "n_flagged_evaluated": total_flagged_evaluated,
        "n_missing_measurement": total_missing,
        "n_insufficient_parameters": total_insufficient,
        "n_flagged_curves": total_flagged,
        "flagged_rate": total_flagged_rate_evaluated,
        "flagged_rate_evaluated": total_flagged_rate_evaluated,
        "flagged_rate_of_total": total_flagged_rate_of_total,
        "n_inverted_slope": int(total_flag_counts["inverted_slope"]),
        "n_inverted_curves": int(total_flag_counts["inverted_slope"]),
        "n_negative_slope": int(total_flag_counts["negative_slope"]),
        "n_zero_slope": int(total_flag_counts["zero_slope"]),
        "n_inverted_with_finite_ic50": int(total_flag_counts["inverted_with_finite_ic50"]),
        "n_inverted_with_finite_ic50_passed_str": int(
            total_flag_counts["inverted_with_finite_ic50_passed_str"]
        ),
        "n_inverted_with_positive_ic50_passed_str": int(
            total_flag_counts["inverted_with_positive_ic50_passed_str"]
        ),
        "n_inverted_with_zero_ic50_passed_str": int(
            total_flag_counts["inverted_with_zero_ic50_passed_str"]
        ),
        "n_auc_range_skipped_unnormalized": total_auc_skipped_unnorm,
        "flag_counts": total_flag_counts,
        "thresholds": {
            "min_r2": float(min_r2),
            "max_auc": float(max_auc),
            "min_dose_uM": float(min_dose_uM),
            "max_dose_uM": float(max_dose_uM),
        },
        "scale_normalization": scale_normalization,
        "datasets": dataset_stats,
        "per_screen": per_screen,
        "top_drugs": top_drugs,
        "top_inverted_drugs": top_inverted_drugs,
        "recommended_filter_rules": recommended_rules,
    }
    return anomalies_df, stats
