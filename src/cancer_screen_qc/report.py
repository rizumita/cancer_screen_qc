"""Reporting and community feedback draft generation for cancer-screen-qc."""

from __future__ import annotations

import importlib.metadata
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RESEARCH_USE_ONLY_DISCLAIMER = (
    "**Research Use Only.** `cancer-screen-qc` is an open-source quality-control "
    "and reproducibility auditing tool for public cancer cell-line and drug-screening "
    "datasets. Outputs are intended solely to flag potential annotation, curve-fitting, "
    "or cohort-overlap issues for manual verification and must not be used for clinical "
    "decision-making."
)

DEFAULT_LINEAGE_COLUMNS = [
    "alert_type",
    "severity",
    "mismatch_scope",
    "model_id",
    "cell_line_name",
    "patient_id",
    "rrid",
    "known_misidentified_rrid",
    "public_comment_flag",
    "fusion_group",
    "canonical_fusion",
    "raw_fusion",
    "paralog_folded",
    "ffpm",
    "junction_read_count",
    "spanning_frag_count",
    "observed_lineage",
    "observed_disease",
    "observed_subtype",
    "observed_code",
    "expected_lineages",
    "expected_diseases",
    "public_comments",
    "detail",
]

DEFAULT_DRIFT_COLUMNS = [
    "alert_type",
    "severity",
    "dataset",
    "model_id",
    "patient_id",
    "cell_line_name",
    "field",
    "depmap_value",
    "external_value",
    "map_method",
    "n_models_in_cluster",
    "cluster_model_ids",
    "cluster_cell_lines",
    "detail",
]

DEFAULT_CURVES_COLUMNS = [
    "dataset",
    "screen_id",
    "model_id",
    "cell_line_name",
    "drug_name",
    "slope",
    "r2",
    "auc",
    "ic50_uM",
    "ec50_uM",
    "lower_limit",
    "upper_limit",
    "str_status",
    "eval_status",
    "dose_range_min_uM",
    "dose_range_max_uM",
    "dose_range_source",
    "flag_inverted_slope",
    "flag_inverted_with_finite_ic50",
    "flag_ic50_below_min_conc",
    "flag_ic50_above_max_conc",
    "anomaly_flags",
]

DEFAULT_OVERLAP_COLUMNS = [
    "scope",
    "target_cohort",
    "reference_cohort",
    "lineage",
    "disease",
    "subtype",
    "drug",
    "n_total",
    "n_reference_total",
    "n_overlap_model_id",
    "n_overlap_patient_stratum",
    "n_overlap_patient_global",
    "n_overlap_patient_aware",
    "n_sibling_only_overlap",
    "overlap_rate_model_id",
    "overlap_rate",
    "n_nonoverlap_models",
    "n_nonoverlap_patients",
    "n_unresolved_patient_ids",
    "n_independent",
    "small_sample_flag",
    "high_leakage",
]


def _get_tool_version() -> str:
    try:
        return importlib.metadata.version("cancer-screen-qc")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0+unknown"


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert values into strict RFC 8259 JSON-compatible primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, set):
        items = [_sanitize_for_json(v) for v in obj]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _sanitize_dataframe_for_csv(
    df: pd.DataFrame | None,
    *,
    default_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Replace +/-inf with NaN and emit header-only DataFrames for skipped modules."""
    if df is None or len(df.columns) == 0:
        return pd.DataFrame(columns=default_columns or [])
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        out[num_cols] = out[num_cols].replace([np.inf, -np.inf], np.nan)
    return out


def _format_cell(val: Any) -> str:
    """Format a scalar cell safely for GitHub-Flavored Markdown tables."""
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "true" if bool(val) else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return ""
        if fval == 0.0:
            return "0"
        if abs(fval) >= 1000 or abs(fval) < 0.001:
            return f"{fval:.4g}"
        return f"{fval:.4f}".rstrip("0").rstrip(".")
    if isinstance(val, (list, tuple, set)):
        return ", ".join(_format_cell(x) for x in val)
    if isinstance(val, dict):
        return "; ".join(f"{k}={_format_cell(v)}" for k, v in val.items())
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    text = text.replace("|", "\\|").strip()
    if len(text) > 120:
        return text[:117] + "..."
    return text


def _md_table(df: pd.DataFrame, columns: list[str] | None = None, max_rows: int = 15) -> str:
    """Render a DataFrame slice as a Markdown table without external dependencies."""
    if df is None or df.empty:
        return "_No records._"
    if columns is not None:
        cols = [c for c in columns if c in df.columns]
        if not cols:
            cols = list(df.columns)
    else:
        cols = list(df.columns)
    view = df[cols].head(max_rows)
    header = "| " + " | ".join(_format_cell(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(_format_cell(row[c]) for c in cols) + " |"
        for _, row in view.iterrows()
    ]
    lines = [header, sep, *rows]
    if len(df) > max_rows:
        lines.append("")
        lines.append(f"_Showing {max_rows} of {len(df):,} rows. See full CSV for all records._")
    return "\n".join(lines)


def _format_scalar(val: Any) -> str:
    if val is None:
        return "`null`"
    if isinstance(val, bool):
        return "`true`" if val else "`false`"
    if isinstance(val, int):
        return f"`{val:,}`"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "`null`"
        if val == 0.0:
            return "`0`"
        if abs(val) >= 1000 or abs(val) < 0.001:
            return f"`{val:.4g}`"
        return f"`{val:.4f}".rstrip("0").rstrip(".") + "`"
    return f"`{val}`"


def _render_dict_as_md(
    data: dict[str, Any],
    *,
    indent: int = 0,
    max_items: int = 20,
    max_depth: int = 4,
    skip_keys: set[str] | None = None,
) -> list[str]:
    """Recursively render nested dicts/lists into clean Markdown bullets or tables."""
    lines: list[str] = []
    prefix = "  " * indent
    skipped = skip_keys or set()
    items = [(k, v) for k, v in data.items() if k not in skipped]
    if not items:
        return lines

    for key, val in items[:max_items]:
        if isinstance(val, dict):
            if not val:
                continue
            if indent >= max_depth:
                lines.append(f"{prefix}- **{key}**: _{len(val)} field(s); see `qc_summary.json`_")
                continue
            lines.append(f"{prefix}- **{key}**:")
            lines.extend(_render_dict_as_md(val, indent=indent + 1, max_items=max_items, max_depth=max_depth))
        elif isinstance(val, list):
            if not val:
                continue
            if all(isinstance(x, dict) for x in val):
                lines.append(f"{prefix}- **{key}** ({len(val)} item(s)):")
                if indent == 0:
                    tbl_df = pd.DataFrame(val)
                    lines.append("")
                    lines.append(_md_table(tbl_df, max_rows=10))
                    lines.append("")
                else:
                    for idx, entry in enumerate(val[:5], start=1):
                        lines.append(f"{prefix}  - Entry {idx}:")
                        lines.extend(
                            _render_dict_as_md(entry, indent=indent + 2, max_items=10, max_depth=max_depth)
                        )
                    if len(val) > 5:
                        lines.append(f"{prefix}  - _… (+{len(val) - 5} more; see `qc_summary.json`)_")
            else:
                preview = ", ".join(f"`{x}`" for x in val[:10])
                if len(val) > 10:
                    preview += f", … (+{len(val) - 10} more)"
                lines.append(f"{prefix}- **{key}**: {preview}")
        else:
            lines.append(f"{prefix}- **{key}**: {_format_scalar(val)}")

    if len(items) > max_items:
        lines.append(f"{prefix}- _… (+{len(items) - max_items} more entries; see `qc_summary.json`)_")
    return lines


def _stats_bullets(stats: dict[str, Any], *, skip_keys: set[str] | None = None) -> str:
    """Render summary stats cleanly without raw Python dict dumps."""
    clean = _sanitize_for_json(stats)
    if not isinstance(clean, dict) or not clean:
        return "- _No summary statistics._"
    lines = _render_dict_as_md(clean, skip_keys=skip_keys)
    return "\n".join(lines) if lines else "- _No summary statistics._"


def _render_filter_rules(filters: Any) -> list[str]:
    """Render recommended_filter_rules cleanly as structured Markdown."""
    if not filters:
        return []
    lines = ["### Recommended Clean-Data Filter Rules", ""]
    clean = _sanitize_for_json(filters)
    if isinstance(clean, dict):
        if all(isinstance(v, dict) for v in clean.values()):
            for rule_name, rule_meta in clean.items():
                lines.append(f"- **{rule_name}**")
                lines.extend(_render_dict_as_md(rule_meta, indent=1, max_items=12))
        else:
            lines.extend(_render_dict_as_md(clean))
    elif isinstance(clean, list):
        if all(isinstance(item, dict) for item in clean):
            lines.append(_md_table(pd.DataFrame(clean), max_rows=20))
        else:
            for item in clean:
                lines.append(f"- {item}")
    else:
        lines.append(f"- {clean}")
    lines.append("")
    return lines


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name (case-sensitive, then case-insensitive)."""
    for name in candidates:
        if name in df.columns:
            return name
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def _select_by_alert_type(df: pd.DataFrame, target_types: set[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=df.columns)
    type_col = _find_col(df, ["alert_type", "flag_type", "status", "category"])
    if type_col is None:
        return pd.DataFrame(columns=df.columns)
    mask = df[type_col].astype("object").fillna("").astype(str).str.lower().isin(target_types)
    out = df.loc[mask].copy()
    ffpm_col = _find_col(out, ["ffpm", "FFPM", "max_ffpm"])
    if ffpm_col is not None:
        out = out.sort_values(ffpm_col, ascending=False, na_position="last")
    return out


def _select_lineage_mismatches(lineage_df: pd.DataFrame) -> pd.DataFrame:
    return _select_by_alert_type(lineage_df, {"lineage_mismatch"})


def _select_unusual_fusion_contexts(lineage_df: pd.DataFrame) -> pd.DataFrame:
    return _select_by_alert_type(lineage_df, {"unusual_fusion_context"})


def _select_inverted_curves(curves_df: pd.DataFrame) -> pd.DataFrame:
    if curves_df.empty:
        return pd.DataFrame(columns=curves_df.columns)
    inv_col = _find_col(
        curves_df,
        [
            "flag_inverted_with_finite_ic50",
            "flag_inverted_slope",
            "is_inverted",
            "inverted",
            "flag_inverted",
        ],
    )
    if inv_col is not None:
        mask = curves_df[inv_col].fillna(False).astype(bool)
        if mask.any():
            return curves_df.loc[mask].copy()
    flag_col = _find_col(curves_df, ["anomaly_flags", "flags", "anomaly_type", "reason"])
    if flag_col is not None:
        mask = (
            curves_df[flag_col]
            .astype("object")
            .fillna("")
            .astype(str)
            .str.contains("invert|slope", case=False, na=False)
        )
        if mask.any():
            return curves_df.loc[mask].copy()
    slope_col = _find_col(curves_df, ["slope", "hill_slope"])
    if slope_col is not None:
        slopes = pd.to_numeric(curves_df[slope_col], errors="coerce")
        mask = slopes <= 0
        if mask.any():
            return curves_df.loc[mask].copy()
    return pd.DataFrame(columns=curves_df.columns)


def _select_high_leakage(overlap_df: pd.DataFrame) -> pd.DataFrame:
    if overlap_df.empty:
        return pd.DataFrame(columns=overlap_df.columns)
    flag_col = _find_col(overlap_df, ["high_leakage", "is_high_leakage", "leakage_flag"])
    if flag_col is not None:
        col = overlap_df[flag_col]
        if col.dtype == bool:
            return overlap_df.loc[col].copy()
        return overlap_df.loc[
            col.astype("object").fillna("").astype(str).str.lower().isin({"true", "1", "yes", "high"})
        ].copy()
    rate_col = _find_col(overlap_df, ["overlap_rate", "patient_aware_overlap_rate"])
    if rate_col is not None:
        rates = pd.to_numeric(overlap_df[rate_col], errors="coerce")
        mask = rates >= 0.8
        n_col = _find_col(overlap_df, ["n_total"])
        if n_col is not None:
            mask &= pd.to_numeric(overlap_df[n_col], errors="coerce") >= 5
        return overlap_df.loc[mask].copy()
    return pd.DataFrame(columns=overlap_df.columns)


def _count_or_fallback(df: pd.DataFrame, stats: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in stats and stats[key] is not None:
            return stats[key]
    return len(df)


def _summarize_inverted_by_dataset(curves_df: pd.DataFrame) -> pd.DataFrame:
    """Build an honest per-dataset breakdown distinguishing slope < 0, slope == 0, IC50 > 0, and STR state."""
    if curves_df.empty:
        return pd.DataFrame()
    ds_col = _find_col(curves_df, ["dataset"])
    slope_col = _find_col(curves_df, ["slope", "hill_slope"])
    ic50_col = _find_col(curves_df, ["ic50_uM", "ic50"])
    str_col = _find_col(curves_df, ["str_status"])
    passed_col = _find_col(curves_df, ["passed_str_profiling"])

    if ds_col is None or slope_col is None:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for ds_name, grp in curves_df.groupby(ds_col, dropna=False):
        slopes = pd.to_numeric(grp[slope_col], errors="coerce")
        neg_slope = slopes < 0
        zero_slope = slopes == 0
        inv_slope = neg_slope | zero_slope
        if not inv_slope.any():
            continue

        if ic50_col is not None:
            ic50 = pd.to_numeric(grp[ic50_col], errors="coerce")
            finite_ic50 = np.isfinite(ic50)
            pos_ic50 = finite_ic50 & (ic50 > 0)
            zero_ic50 = finite_ic50 & (ic50 == 0)
        else:
            finite_ic50 = pd.Series(False, index=grp.index)
            pos_ic50 = pd.Series(False, index=grp.index)
            zero_ic50 = pd.Series(False, index=grp.index)

        if str_col is not None:
            s_norm = grp[str_col].astype("object").fillna("not_available").astype(str).str.lower()
            str_passed = s_norm == "passed"
            str_failed = s_norm == "failed"
            str_other = ~(str_passed | str_failed)
        elif passed_col is not None:
            str_passed = grp[passed_col].fillna(False).astype(bool)
            str_failed = grp[passed_col].notna() & (~grp[passed_col].fillna(True).astype(bool))
            str_other = grp[passed_col].isna()
        else:
            str_passed = pd.Series(False, index=grp.index)
            str_failed = pd.Series(False, index=grp.index)
            str_other = pd.Series(True, index=grp.index)

        inv_fin = inv_slope & finite_ic50
        rows.append(
            {
                "dataset": str(ds_name),
                "slope_lt_0": int(neg_slope.sum()),
                "slope_eq_0": int(zero_slope.sum()),
                "slope_le_0_finite_ic50": int(inv_fin.sum()),
                "finite_ic50_gt_0": int((inv_slope & pos_ic50).sum()),
                "finite_ic50_eq_0": int((inv_slope & zero_ic50).sum()),
                "finite_ic50_str_passed": int((inv_fin & str_passed).sum()),
                "pos_ic50_str_passed": int((inv_slope & pos_ic50 & str_passed).sum()),
                "zero_ic50_str_passed": int((inv_slope & zero_ic50 & str_passed).sum()),
                "finite_ic50_str_failed": int((inv_fin & str_failed).sum()),
                "finite_ic50_str_unavail_or_unknown": int((inv_fin & str_other).sum()),
            }
        )
    return pd.DataFrame(rows)


def _build_report_md(
    *,
    generated_at: str,
    tool_version: str,
    lineage_df: pd.DataFrame,
    lineage_stats: dict[str, Any],
    drift_df: pd.DataFrame,
    drift_stats: dict[str, Any],
    curves_df: pd.DataFrame,
    curves_stats: dict[str, Any],
    overlap_df: pd.DataFrame,
    overlap_stats: dict[str, Any],
    forum_paths: list[Path],
    provenance: dict[str, Any] | None = None,
) -> str:
    mismatches = _select_lineage_mismatches(lineage_df)
    unusual = _select_unusual_fusion_contexts(lineage_df)
    inverted = _select_inverted_curves(curves_df)
    high_leakage = _select_high_leakage(overlap_df)

    lineage_status = lineage_stats.get("status", "ok" if lineage_stats else "skipped")
    drift_status = drift_stats.get("status", "ok" if drift_stats else "skipped")
    curves_status = curves_stats.get("status", "ok" if curves_stats else "skipped")
    overlap_status = overlap_stats.get("status", "ok" if overlap_stats else "skipped")

    n_inverted = _count_or_fallback(
        inverted, curves_stats, ["n_inverted_curves", "n_inverted_slope", "n_inverted", "inverted_curves"]
    )

    summary_rows = pd.DataFrame(
        [
            {
                "Module": "M-A Lineage & Fusion Concordance",
                "Status": lineage_status,
                "Rows": len(lineage_df),
                "Key Finding": (
                    f"{len(mismatches):,} high lineage_mismatch; "
                    f"{len(unusual):,} medium unusual_fusion_context"
                ),
            },
            {
                "Module": "M-B Cross-Dataset Drift & Siblings",
                "Status": drift_status,
                "Rows": len(drift_df),
                "Key Finding": f"{len(drift_df):,} drift/duplicate/mapping record(s)",
            },
            {
                "Module": "M-C Dose-Response Curve Sanity",
                "Status": curves_status,
                "Rows": len(curves_df),
                "Key Finding": f"{n_inverted} non-positive slope (slope <= 0) curve(s)",
            },
            {
                "Module": "M-D Cohort Overlap & Leakage",
                "Status": overlap_status,
                "Rows": len(overlap_df),
                "Key Finding": f"{len(high_leakage):,} high-leakage cohort slice(s) (>=80%, n>=5)",
            },
        ]
    )

    sections: list[str] = [
        "# cancer-screen-qc Audit Report",
        "",
        f"- **Tool Version**: `{tool_version}`",
        f"- **Generated (UTC)**: `{generated_at}`",
        "",
        f"> **Disclaimer**: {RESEARCH_USE_ONLY_DISCLAIMER}",
        "",
        "## Executive Summary",
        "",
        _md_table(summary_rows, max_rows=10),
        "",
    ]

    # Top Warnings
    warnings: list[str] = []
    if len(mismatches) > 0:
        model_col = _find_col(mismatches, ["model_id", "ModelID"])
        name_col = _find_col(mismatches, ["cell_line_name", "CellLineName"])
        fusion_col = _find_col(
            mismatches, ["canonical_fusion", "raw_fusion", "fusion_name", "fusion", "FusionName"]
        )
        preview_items = []
        for _, row in mismatches.head(5).iterrows():
            parts = [str(row[c]) for c in (model_col, name_col, fusion_col) if c and pd.notna(row[c])]
            if parts:
                preview_items.append(" / ".join(parts))
        extra = f" (e.g., {', '.join(preview_items)})" if preview_items else ""
        warnings.append(
            f"- **High-severity lineage/fusion mismatches (`lineage_mismatch`)**: "
            f"{len(mismatches):,} record(s){extra}."
        )
    if len(unusual) > 0:
        warnings.append(
            f"- **Medium-severity unusual fusion contexts (`unusual_fusion_context`)**: "
            f"{len(unusual):,} record(s) involving moderate-specificity fusions (review manually; not automatically misidentified)."
        )
    n_inv_finite_str = curves_stats.get("n_inverted_with_finite_ic50_passed_str")
    if isinstance(n_inverted, (int, float)) and n_inverted > 0:
        detail_suffix = (
            f" ({int(n_inv_finite_str):,} with finite `ic50` and explicit `str_status=passed`)"
            if isinstance(n_inv_finite_str, (int, float))
            else ""
        )
        warnings.append(
            f"- **Non-positive slope curves (`slope <= 0`)**: {int(n_inverted):,} curve(s) flagged{detail_suffix}; "
            "do not treat finite `ic50` estimates from non-positive/flat fits as valid potency values."
        )
    if len(high_leakage) > 0:
        warnings.append(
            f"- **High cohort overlap / leakage (>=80%, n>=5)**: {len(high_leakage):,} slice(s) should not be "
            "presented as independent validation cohorts."
        )
    if len(drift_df) > 0:
        warnings.append(
            f"- **Cross-dataset drift / PatientID siblings / mapping notices**: {len(drift_df):,} record(s) require "
            "review before statistical testing."
        )

    sections.extend(["## Top Warnings", ""])
    sections.extend(warnings if warnings else ["- No major automated QC warnings triggered."])
    sections.append("")

    # M-A
    sections.extend(
        [
            "## M-A: Lineage & Fusion Concordance Audit",
            "",
            _stats_bullets(lineage_stats),
            "",
            "### High-Severity Lineage/Fusion Mismatches",
            "",
            _md_table(mismatches, max_rows=15),
            "",
        ]
    )
    if not unusual.empty:
        sections.extend(
            [
                "### Medium-Severity Unusual Fusion Contexts",
                "",
                _md_table(unusual, max_rows=15),
                "",
            ]
        )
    if mismatches.empty and unusual.empty and not lineage_df.empty:
        sections.extend(
            [
                "### Other Lineage/Fusion Alerts",
                "",
                _md_table(lineage_df, max_rows=15),
                "",
            ]
        )

    # M-B
    sections.extend(
        [
            "## M-B: Cross-Dataset Annotation Drift & PatientID Sibling Audit",
            "",
            _stats_bullets(drift_stats),
            "",
            "### Sample Drift & Duplicate Records",
            "",
            _md_table(drift_df, max_rows=15),
            "",
        ]
    )

    # M-C
    sections.extend(
        [
            "## M-C: Dose-Response Curve Sanity Audit",
            "",
            _stats_bullets(curves_stats, skip_keys={"recommended_filters", "recommended_filter_rules"}),
            "",
        ]
    )
    inv_breakdown = _summarize_inverted_by_dataset(curves_df)
    if not inv_breakdown.empty:
        sections.extend(
            [
                "### Non-Positive Slope Breakdown by Dataset",
                "",
                _md_table(inv_breakdown, max_rows=15),
                "",
            ]
        )
    filters = curves_stats.get("recommended_filters") or curves_stats.get("recommended_filter_rules")
    sections.extend(_render_filter_rules(filters))
    sections.extend(
        [
            "### Top Curve Anomaly Records",
            "",
            _md_table(inverted if not inverted.empty else curves_df, max_rows=15),
            "",
        ]
    )

    # M-D
    sections.extend(
        [
            "## M-D: Cohort Overlap & Data Leakage Audit",
            "",
            _stats_bullets(overlap_stats),
            "",
            "### Cohort Overlap Breakdown",
            "",
            _md_table(high_leakage if not high_leakage.empty else overlap_df, max_rows=20),
            "",
        ]
    )

    # Provenance summary
    if provenance:
        sections.extend(
            [
                "## Provenance Summary",
                "",
                _stats_bullets(provenance),
                "",
            ]
        )

    # Output Inventory
    sections.extend(
        [
            "## Generated Artifacts",
            "",
            "- `qc_lineage_fusion_alerts.csv`",
            "- `qc_cross_dataset_drift.csv`",
            "- `qc_curve_anomalies.csv`",
            "- `qc_cohort_overlap.csv`",
            "- `qc_summary.json`",
            "- `qc_report.md`",
        ]
    )
    for fp in forum_paths:
        sections.append(f"- `forum_drafts/{fp.name}`")
    sections.extend(
        [
            "",
            "---",
            "_Generated by `cancer-screen-qc` (MIT License). Verify all flagged entries against "
            "the primary source releases before citing or submitting upstream reports._",
            "",
        ]
    )
    return "\n".join(sections)


def _write_forum_drafts(
    out_dir: Path,
    *,
    generated_at: str,
    lineage_df: pd.DataFrame,
    lineage_stats: dict[str, Any],
    curves_df: pd.DataFrame,
    curves_stats: dict[str, Any],
) -> dict[str, Path]:
    """Write optional Markdown community-feedback drafts, cleaning stale drafts first."""
    drafts_dir = out_dir / "forum_drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    # P3-9: Remove stale drafts from prior runs in the same output directory.
    for old_draft in drafts_dir.glob("*.md"):
        old_draft.unlink()

    written: dict[str, Path] = {}

    mismatches = _select_lineage_mismatches(lineage_df)
    unusual = _select_unusual_fusion_contexts(lineage_df)
    if not mismatches.empty or not unusual.empty:
        lineage_draft_path = drafts_dir / "depmap_lineage_fusion_mismatch_draft.md"
        preferred_cols = [
            c
            for c in [
                "model_id",
                "ModelID",
                "cell_line_name",
                "CellLineName",
                "rrid",
                "RRID",
                "observed_lineage",
                "observed_disease",
                "observed_subtype",
                "canonical_fusion",
                "raw_fusion",
                "ffpm",
                "expected_lineages",
                "expected_diseases",
                "mismatch_scope",
                "known_misidentified_rrid",
                "alert_type",
                "severity",
            ]
            if c in lineage_df.columns
        ]
        parts = [
            "# Draft Community QC Feedback: Potential Lineage–Fusion Discordances",
            "",
            f"_Draft generated by `cancer-screen-qc` on `{generated_at}` (review manually before posting)._",
            "",
            f"> {RESEARCH_USE_ONLY_DISCLAIMER}",
            "",
            "## Summary",
            "",
            f"Automated concordance screening between registered cell-line annotations (`Model.csv`) "
            f"and filtered RNA-seq fusion calls (`OmicsFusionFiltered.csv`) identified:",
            "",
            f"- **High-severity `lineage_mismatch`** (high-specificity/pathognomonic fusions): **{len(mismatches):,}** candidate(s).",
            f"- **Medium-severity `unusual_fusion_context`** (moderate-specificity fusions reported in rare non-canonical lineages): **{len(unusual):,}** candidate(s).",
            "",
            "We separate these two tiers so high-specificity diagnostic discordances are prioritized "
            "without overclaiming misidentification for moderate-specificity fusions (e.g., `EML4::ALK`).",
            "",
        ]
        if not mismatches.empty:
            parts.extend(
                [
                    "## High-Severity Candidates (`lineage_mismatch`)",
                    "",
                    _md_table(mismatches, columns=preferred_cols or None, max_rows=20),
                    "",
                ]
            )
        if not unusual.empty:
            parts.extend(
                [
                    "## Medium-Severity Context Notes (`unusual_fusion_context`)",
                    "",
                    "These detections involve fusions that have published rare occurrences outside their "
                    "classic primary tissue; treat as annotation-verification notes rather than confirmed "
                    "contamination.",
                    "",
                    _md_table(unusual, columns=preferred_cols or None, max_rows=20),
                    "",
                ]
            )
        parts.extend(
            [
                "## Suggested Verification Checklist",
                "",
                "1. Cross-check each model's `RRID` against Cellosaurus misidentification / contamination notices.",
                "2. Inspect raw fusion read support (`JunctionReadCount`, `SpanningFragCount`, `FFPM`) and lineage marker expression.",
                "3. Verify STR profiling and SNP concordance against reference donor samples where available.",
                "4. Note that `expected_fusion_absent` reflects `not_detected_in_filtered_calls` and may arise from missing RNA-seq coverage or filtering thresholds.",
                "",
                "## Method Notes",
                "",
                _stats_bullets(lineage_stats),
                "",
                "_Please confirm exact dataset release versions and remove speculative wording before submission._",
                "",
            ]
        )
        lineage_draft_path.write_text("\n".join(parts), encoding="utf-8")
        written["forum_draft_lineage_mismatch"] = lineage_draft_path

    inverted = _select_inverted_curves(curves_df)
    inv_breakdown = _summarize_inverted_by_dataset(curves_df)
    n_inverted = _count_or_fallback(
        inverted, curves_stats, ["n_inverted_curves", "n_inverted_slope", "n_inverted", "inverted_curves"]
    )
    has_inverted = (not inverted.empty) or (isinstance(n_inverted, (int, float)) and n_inverted > 0)
    if has_inverted:
        curve_draft_path = drafts_dir / "dose_response_inverted_curves_draft.md"
        preferred_curve_cols = [
            c
            for c in [
                "dataset",
                "screen_id",
                "model_id",
                "cell_line_name",
                "drug_name",
                "slope",
                "r2",
                "auc",
                "ic50_uM",
                "ic50",
                "lower_limit",
                "upper_limit",
                "str_status",
                "flag_inverted_slope",
                "flag_inverted_with_finite_ic50",
            ]
            if c in inverted.columns
        ]
        filters = curves_stats.get("recommended_filters") or curves_stats.get("recommended_filter_rules")
        filter_block = _render_filter_rules(filters)

        parts = [
            "# Draft Community QC Feedback: Non-Positive Slope Dose-Response Curves (`slope <= 0`)",
            "",
            f"_Draft generated by `cancer-screen-qc` on `{generated_at}` (review manually before posting)._",
            "",
            f"> {RESEARCH_USE_ONLY_DISCLAIMER}",
            "",
            "## Summary",
            "",
            f"Automated curve-fitting quality control flagged **{n_inverted}** curve(s) with "
            "non-positive Hill slope (`slope <= 0`). Because Hill-slope sign conventions differ across "
            "fitting libraries (e.g., `drc` vs `dr4pl`) and `slope == 0` represents a flat fit rather "
            "than an inverted fit, we report `slope < 0` vs `slope == 0`, `IC50 > 0` vs `IC50 == 0`, "
            "and explicit `str_status` (`passed` vs `failed`/`unknown`/`not_available`) separately by dataset.",
            "",
        ]
        if not inv_breakdown.empty:
            parts.extend(
                [
                    "## Breakdown by Dataset (PRISM vs CTRP vs Others)",
                    "",
                    _md_table(inv_breakdown, max_rows=20),
                    "",
                    "- **PRISM nuance**: Verify whether `lower_limit > upper_limit` accompanies `slope < 0` "
                    "to distinguish parameter-sign convention effects from truly increasing viability curves.",
                    "- **STR honesty**: Datasets lacking STR profiling columns (e.g., CTRP) are reported under "
                    "`finite_ic50_str_unavail_or_unknown` and are **never** counted as `passed`.",
                    "",
                ]
            )
        # Include concise per-dataset examples (up to 10 each) so both PRISM and CTRP are represented.
        parts.extend(["## Example Flagged Curves", ""])
        ds_col = _find_col(inverted, ["dataset"])
        if ds_col is not None and inverted[ds_col].nunique(dropna=False) > 1:
            for ds_name, grp in inverted.groupby(ds_col, dropna=False):
                parts.extend([f"### {ds_name}", "", _md_table(grp, columns=preferred_curve_cols or None, max_rows=10), ""])
        else:
            parts.extend([_md_table(inverted, columns=preferred_curve_cols or None, max_rows=20), ""])

        parts.extend(filter_block)
        parts.extend(
            [
                "## Audit Statistics",
                "",
                _stats_bullets(curves_stats, skip_keys={"recommended_filters", "recommended_filter_rules"}),
                "",
                "## Suggested Documentation / Upstream Action",
                "",
                "1. Document the Hill-slope sign convention and asymptomatic parameter ordering clearly in release notes.",
                "2. Mask finite `ic50` values when `slope <= 0` (especially `IC50 > 0` fits with low `R²`) or `r2` falls below release thresholds.",
                "",
                "_Please confirm exact dataset release versions and parameter definitions before posting._",
                "",
            ]
        )
        curve_draft_path.write_text("\n".join(parts), encoding="utf-8")
        written["forum_draft_curve_anomalies"] = curve_draft_path

    return written


def write_qc_outputs(
    out_dir: Path,
    *,
    lineage_df: pd.DataFrame,
    lineage_stats: dict[str, Any],
    drift_df: pd.DataFrame,
    drift_stats: dict[str, Any],
    curves_df: pd.DataFrame,
    curves_stats: dict[str, Any],
    overlap_df: pd.DataFrame,
    overlap_stats: dict[str, Any],
    emit_forum_drafts: bool = False,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write all QC CSV tables, JSON summary, Markdown report, and optional forum drafts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    prov = dict(provenance) if provenance is not None else {}
    tool_version = str(prov.get("tool_version") or _get_tool_version())

    lineage_clean = _sanitize_dataframe_for_csv(lineage_df, default_columns=DEFAULT_LINEAGE_COLUMNS)
    drift_clean = _sanitize_dataframe_for_csv(drift_df, default_columns=DEFAULT_DRIFT_COLUMNS)
    curves_clean = _sanitize_dataframe_for_csv(curves_df, default_columns=DEFAULT_CURVES_COLUMNS)
    overlap_clean = _sanitize_dataframe_for_csv(overlap_df, default_columns=DEFAULT_OVERLAP_COLUMNS)

    paths: dict[str, Path] = {
        "lineage_csv": out_path / "qc_lineage_fusion_alerts.csv",
        "drift_csv": out_path / "qc_cross_dataset_drift.csv",
        "curves_csv": out_path / "qc_curve_anomalies.csv",
        "overlap_csv": out_path / "qc_cohort_overlap.csv",
        "summary_json": out_path / "qc_summary.json",
        "report_md": out_path / "qc_report.md",
    }

    lineage_clean.to_csv(paths["lineage_csv"], index=False)
    drift_clean.to_csv(paths["drift_csv"], index=False)
    curves_clean.to_csv(paths["curves_csv"], index=False)
    overlap_clean.to_csv(paths["overlap_csv"], index=False)

    forum_written: dict[str, Path] = {}
    if emit_forum_drafts:
        forum_written = _write_forum_drafts(
            out_path,
            generated_at=generated_at,
            lineage_df=lineage_clean,
            lineage_stats=lineage_stats,
            curves_df=curves_clean,
            curves_stats=curves_stats,
        )
        paths.update(forum_written)

    # Ensure scale_normalization and mapping_coverage are surfaced at top level too.
    scale_norm = prov.get("scale_normalization") or curves_stats.get("scale_normalization")
    mapping_cov = prov.get("mapping_coverage") or drift_stats.get("mapping_coverage")

    summary_payload = _sanitize_for_json(
        {
            "tool": "cancer-screen-qc",
            "tool_version": tool_version,
            "generated_at_utc": generated_at,
            "disclaimer": RESEARCH_USE_ONLY_DISCLAIMER,
            "input_files": prov.get("input_files", {}),
            "catalog_path": prov.get("catalog_path"),
            "catalog_sha256": prov.get("catalog_sha256"),
            "cli_options": prov.get("cli_options", {}),
            "scale_normalization": scale_norm if scale_norm is not None else {},
            "mapping_coverage": mapping_cov if mapping_cov is not None else {},
            "prism_primary_summary": prov.get("prism_primary_summary"),
            "modules": {
                "lineage_fusion": {
                    "row_count": len(lineage_clean),
                    "stats": lineage_stats,
                },
                "cross_dataset_drift": {
                    "row_count": len(drift_clean),
                    "stats": drift_stats,
                },
                "curve_sanity": {
                    "row_count": len(curves_clean),
                    "stats": curves_stats,
                },
                "cohort_overlap": {
                    "row_count": len(overlap_clean),
                    "stats": overlap_stats,
                },
            },
            "outputs": {k: str(v.relative_to(out_path)) for k, v in paths.items()},
        }
    )
    paths["summary_json"].write_text(
        json.dumps(summary_payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    prov_for_md = {
        k: v
        for k, v in {
            "tool_version": tool_version,
            "catalog_path": prov.get("catalog_path"),
            "catalog_sha256": prov.get("catalog_sha256"),
            "input_files": prov.get("input_files"),
            "cli_options": prov.get("cli_options"),
            "scale_normalization": scale_norm,
            "mapping_coverage": mapping_cov,
            "prism_primary_summary": prov.get("prism_primary_summary"),
        }.items()
        if v is not None and v != {}
    }

    report_md = _build_report_md(
        generated_at=generated_at,
        tool_version=tool_version,
        lineage_df=lineage_clean,
        lineage_stats=lineage_stats,
        drift_df=drift_clean,
        drift_stats=drift_stats,
        curves_df=curves_clean,
        curves_stats=curves_stats,
        overlap_df=overlap_clean,
        overlap_stats=overlap_stats,
        forum_paths=list(forum_written.values()),
        provenance=prov_for_md,
    )
    paths["report_md"].write_text(report_md, encoding="utf-8")

    return paths
