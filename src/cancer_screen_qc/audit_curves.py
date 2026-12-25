"""M-C: Dose-Response Curve Sanity Audit.

Detects inverted 4PL curves (``slope <= 0``), extreme asymptotes, low ``R²``,
out-of-range finite ``ic50`` values, out-of-range ``auc`` (``< 0`` or
``> max_auc``), non-finite (``+/-inf``) parameters, and failed STR profiling
across PRISM Secondary, GDSC, and CTRP datasets.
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
    "slope",
    "r2",
    "upper_limit",
    "lower_limit",
    "auc",
    "ic50_uM",
    "ec50_uM",
    "passed_str_profiling",
    "flag_inverted_slope",
    "flag_inverted_with_finite_ic50",
    "flag_extreme_asymptote",
    "flag_low_r2",
    "flag_ic50_out_of_range",
    "flag_auc_out_of_range",
    "flag_failed_str",
    "flag_nonfinite_param",
    "flags",
]

_FLAG_COLS = [
    "flag_inverted_slope",
    "flag_inverted_with_finite_ic50",
    "flag_extreme_asymptote",
    "flag_low_r2",
    "flag_ic50_out_of_range",
    "flag_auc_out_of_range",
    "flag_failed_str",
    "flag_nonfinite_param",
]


def _to_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return pd.Series("", index=df.index, dtype="object")


def _parse_failed_str(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(False, index=series.index, dtype=bool)
    if pd.api.types.is_bool_dtype(series):
        return ~series.fillna(True).astype(bool)
    norm = series.astype(str).str.strip().str.lower()
    return norm.isin({"false", "0", "f", "no", "fail", "failed"})


def _audit_single_dataset(
    df: pd.DataFrame,
    default_dataset: str,
    *,
    min_r2: float,
    max_auc: float,
    min_dose_uM: float,
    max_dose_uM: float,
    ic50_candidates: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    if df is None or df.empty:
        return pd.DataFrame(columns=_ANOMALY_COLUMNS), {}, pd.DataFrame()

    dataset_name = default_dataset
    if "dataset" in df.columns:
        vals = df["dataset"].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if not vals.empty:
            dataset_name = str(vals.mode().iloc[0])

    slope = pd.Series(np.nan, index=df.index, dtype="float64")
    for col in ("slope", "hill_slope"):
        if col in df.columns:
            slope = pd.to_numeric(df[col], errors="coerce").astype("float64")
            break
    r2 = _to_numeric_series(df, "r2")
    upper = _to_numeric_series(df, "upper_limit")
    lower = _to_numeric_series(df, "lower_limit")
    auc = _to_numeric_series(df, "auc")
    ec50 = _to_numeric_series(df, "ec50")
    ic50 = pd.Series(np.nan, index=df.index, dtype="float64")
    for col in ic50_candidates:
        if col in df.columns:
            ic50 = pd.to_numeric(df[col], errors="coerce").astype("float64")
            break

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

    # Sanitize +/-inf to NaN for safe numeric comparisons and outputs
    slope = slope.replace([np.inf, -np.inf], np.nan)
    r2 = r2.replace([np.inf, -np.inf], np.nan)
    upper = upper.replace([np.inf, -np.inf], np.nan)
    lower = lower.replace([np.inf, -np.inf], np.nan)
    auc = auc.replace([np.inf, -np.inf], np.nan)
    ic50 = ic50.replace([np.inf, -np.inf], np.nan)
    ec50 = ec50.replace([np.inf, -np.inf], np.nan)

    flag_inverted = slope.notna() & (slope <= 0.0)
    flag_inverted_finite_ic50 = flag_inverted & ic50.notna()
    flag_extreme_asym = (
        (upper.notna() & ((upper < 0.0) | (upper > 2.0)))
        | (lower.notna() & ((lower < -0.5) | (lower > 2.0)))
        | (upper.notna() & lower.notna() & (lower > upper))
    )
    flag_low_r2 = r2.notna() & (r2 < min_r2)
    flag_ic50_oor = ic50.notna() & ((ic50 < min_dose_uM) | (ic50 > max_dose_uM))
    flag_auc_oor = auc.notna() & ((auc < 0.0) | (auc > max_auc))
    flag_failed_str = (
        _parse_failed_str(df["passed_str_profiling"])
        if "passed_str_profiling" in df.columns
        else pd.Series(False, index=df.index, dtype=bool)
    )
    if "passed_str_profiling" in df.columns:
        str_bool = df["passed_str_profiling"]
        if pd.api.types.is_bool_dtype(str_bool):
            str_passed_mask = str_bool.fillna(False).astype(bool)
        else:
            str_passed_mask = str_bool.astype(str).str.strip().str.lower().isin({"true", "1", "t", "yes"})
        n_inv_fin_str_passed = int((flag_inverted_finite_ic50 & str_passed_mask).sum())
    else:
        n_inv_fin_str_passed = int(flag_inverted_finite_ic50.sum())

    any_flag = (
        flag_inverted
        | flag_extreme_asym
        | flag_low_r2
        | flag_ic50_oor
        | flag_auc_oor
        | flag_failed_str
        | nonfinite
    )

    screen_series = _pick_col(df, ("screen_id",)).fillna("").astype(str)
    model_series = _pick_col(df, ("depmap_id", "ModelID", "sanger_model_id")).fillna("").astype(str)
    cell_series = _pick_col(df, ("ccle_name", "cell_line_name")).fillna("").astype(str)
    drug_series = _pick_col(df, ("name", "drug_name")).fillna("").astype(str)
    broad_series = _pick_col(df, ("broad_id",)).fillna("").astype(str)
    str_series = (
        df["passed_str_profiling"]
        if "passed_str_profiling" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="object")
    )

    n_total = int(len(df))
    n_flagged = int(any_flag.sum())
    flag_counts = {
        "inverted_slope": int(flag_inverted.sum()),
        "inverted_with_finite_ic50": int(flag_inverted_finite_ic50.sum()),
        "inverted_with_finite_ic50_passed_str": n_inv_fin_str_passed,
        "extreme_asymptote": int(flag_extreme_asym.sum()),
        "low_r2": int(flag_low_r2.sum()),
        "ic50_out_of_range": int(flag_ic50_oor.sum()),
        "auc_out_of_range": int(flag_auc_oor.sum()),
        "failed_str": int(flag_failed_str.sum()),
        "nonfinite_param": int(nonfinite.sum()),
    }

    summary_frame = pd.DataFrame(
        {
            "dataset": dataset_name,
            "screen_id": screen_series,
            "drug_name": drug_series,
            "any_flag": any_flag,
            "flag_inverted_slope": flag_inverted,
            "flag_extreme_asymptote": flag_extreme_asym,
            "flag_low_r2": flag_low_r2,
            "flag_ic50_out_of_range": flag_ic50_oor,
            "flag_auc_out_of_range": flag_auc_oor,
            "flag_failed_str": flag_failed_str,
            "flag_nonfinite_param": nonfinite,
        }
    )

    ds_stats: dict[str, Any] = {
        "n_total_curves": n_total,
        "n_flagged_curves": n_flagged,
        "flagged_rate": round(n_flagged / n_total, 4) if n_total > 0 else 0.0,
        "n_valid_auc": int(auc.notna().sum()),
        "n_finite_ic50": int(ic50.notna().sum()),
        "flag_counts": flag_counts,
        "has_4pl_params": bool(
            any(c in df.columns for c in ("slope", "hill_slope", "r2", "upper_limit", "lower_limit"))
        ),
    }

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
            "slope": slope[mask],
            "r2": r2[mask],
            "upper_limit": upper[mask],
            "lower_limit": lower[mask],
            "auc": auc[mask],
            "ic50_uM": ic50[mask],
            "ec50_uM": ec50[mask],
            "passed_str_profiling": str_series[mask],
            "flag_inverted_slope": flag_inverted[mask].astype(bool),
            "flag_inverted_with_finite_ic50": flag_inverted_finite_ic50[mask].astype(bool),
            "flag_extreme_asymptote": flag_extreme_asym[mask].astype(bool),
            "flag_low_r2": flag_low_r2[mask].astype(bool),
            "flag_ic50_out_of_range": flag_ic50_oor[mask].astype(bool),
            "flag_auc_out_of_range": flag_auc_oor[mask].astype(bool),
            "flag_failed_str": flag_failed_str[mask].astype(bool),
            "flag_nonfinite_param": nonfinite[mask].astype(bool),
        }
    )

    label_map = (
        ("flag_inverted_slope", "inverted_slope"),
        ("flag_inverted_with_finite_ic50", "inverted_with_finite_ic50"),
        ("flag_extreme_asymptote", "extreme_asymptote"),
        ("flag_low_r2", "low_r2"),
        ("flag_ic50_out_of_range", "ic50_out_of_range"),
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


def _safe_rate(num: int, den: int) -> float:
    if den <= 0:
        return 0.0
    val = float(num) / float(den)
    return 0.0 if (math.isnan(val) or math.isinf(val)) else round(val, 4)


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
    """Audit dose-response curve fit sanity across PRISM Secondary, GDSC, and CTRP.

    Returns
    -------
    anomalies_df, stats:
        DataFrame of flagged curves (zero ``inf`` values) and JSON-safe stats
        dict including per-dataset/screen/drug summaries and recommended filter rules.
    """
    frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    dataset_stats: dict[str, dict[str, Any]] = {}

    inputs = (
        ("PRISM_Secondary", prism_secondary_df, ("ic50", "ic50_uM")),
        ("GDSC", gdsc_df, ("ic50_uM", "ic50")),
        ("CTRP", ctrp_df, ("ic50_uM", "ic50")),
    )
    for default_name, df, ic50_cols in inputs:
        if df is None or df.empty:
            continue
        anom, ds_st, sframe = _audit_single_dataset(
            df,
            default_name,
            min_r2=min_r2,
            max_auc=max_auc,
            min_dose_uM=min_dose_uM,
            max_dose_uM=max_dose_uM,
            ic50_candidates=ic50_cols,
        )
        # Preserve canonical dataset label if loader populated `dataset`
        ds_key = default_name
        if "dataset" in df.columns:
            vals = df["dataset"].dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            if not vals.empty:
                ds_key = str(vals.mode().iloc[0])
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
    total_flagged = int(sum(d["n_flagged_curves"] for d in dataset_stats.values()))
    total_flag_counts: dict[str, int] = {
        "inverted_slope": 0,
        "inverted_with_finite_ic50": 0,
        "inverted_with_finite_ic50_passed_str": 0,
        "extreme_asymptote": 0,
        "low_r2": 0,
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

        # Per screen summary
        scr_grp = (
            all_s[all_s["screen_id"] != ""]
            .groupby(["dataset", "screen_id"], as_index=False)
            .agg(
                n_total=("any_flag", "size"),
                n_flagged=("any_flag", "sum"),
                n_inverted_slope=("flag_inverted_slope", "sum"),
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
                    "n_extreme_asymptote": int(r["n_extreme_asymptote"]),
                    "n_low_r2": int(r["n_low_r2"]),
                    "n_ic50_out_of_range": int(r["n_ic50_out_of_range"]),
                    "n_auc_out_of_range": int(r["n_auc_out_of_range"]),
                    "n_failed_str": int(r["n_failed_str"]),
                }
            )

        # Per drug summary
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

    recommended_rules: list[dict[str, Any]] = [
        {
            "rule": "drop_inverted_slope",
            "expression": "slope > 0",
            "affected_count": total_flag_counts["inverted_slope"],
            "rationale": "Inverted 4PL fits (slope <= 0) produce spurious finite IC50 values that overestimate potency/clinical exposure ratios.",
        },
        {
            "rule": "drop_extreme_asymptotes",
            "expression": "0.0 <= upper_limit <= 2.0 and -0.5 <= lower_limit <= 2.0 and lower_limit <= upper_limit",
            "affected_count": total_flag_counts["extreme_asymptote"],
            "rationale": "Physically implausible upper/lower asymptotes indicate failed curve convergence or technical artifacts.",
        },
        {
            "rule": "min_r2_filter",
            "expression": f"r2 >= {min_r2}",
            "affected_count": total_flag_counts["low_r2"],
            "rationale": "Low goodness-of-fit curves carry unstable IC50/EC50 estimates.",
        },
        {
            "rule": "censor_ic50_to_dose_range",
            "expression": f"{min_dose_uM} <= ic50_uM <= {max_dose_uM}",
            "affected_count": total_flag_counts["ic50_out_of_range"],
            "rationale": "Extrapolated IC50 values outside tested concentrations should be censored as right/left-censored bounds rather than treated as exact.",
        },
        {
            "rule": "clip_or_drop_invalid_auc",
            "expression": f"0.0 <= auc <= {max_auc}",
            "affected_count": total_flag_counts["auc_out_of_range"],
            "rationale": "Negative or extreme AUC values indicate baseline normalization errors or hormetic artifacts.",
        },
        {
            "rule": "drop_failed_str_profiling",
            "expression": "passed_str_profiling != False",
            "affected_count": total_flag_counts["failed_str"],
            "rationale": "Cell lines that failed STR profiling risk misattribution and cross-contamination bias.",
        },
    ]

    stats: dict[str, Any] = {
        "n_total_curves": total_curves,
        "n_flagged_curves": total_flagged,
        "flagged_rate": _safe_rate(total_flagged, total_curves),
        "n_inverted_slope": int(total_flag_counts["inverted_slope"]),
        "n_inverted_curves": int(total_flag_counts["inverted_slope"]),
        "n_inverted_with_finite_ic50": int(total_flag_counts["inverted_with_finite_ic50"]),
        "n_inverted_with_finite_ic50_passed_str": int(
            total_flag_counts["inverted_with_finite_ic50_passed_str"]
        ),
        "flag_counts": total_flag_counts,
        "thresholds": {
            "min_r2": float(min_r2),
            "max_auc": float(max_auc),
            "min_dose_uM": float(min_dose_uM),
            "max_dose_uM": float(max_dose_uM),
        },
        "datasets": dataset_stats,
        "per_screen": per_screen,
        "top_drugs": top_drugs,
        "top_inverted_drugs": top_inverted_drugs,
        "recommended_filter_rules": recommended_rules,
    }
    return anomalies_df, stats
