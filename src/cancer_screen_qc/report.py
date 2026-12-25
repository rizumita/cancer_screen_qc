"""Reporting and community feedback draft generation for cancer-screen-qc."""

from __future__ import annotations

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


def _sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN so CSV outputs never contain inf tokens."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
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


def _stats_bullets(stats: dict[str, Any], *, skip_keys: set[str] | None = None) -> str:
    """Render flat or lightly nested summary stats as Markdown bullets."""
    clean = _sanitize_for_json(stats)
    if not isinstance(clean, dict) or not clean:
        return "- _No summary statistics._"
    skipped = skip_keys or set()
    lines: list[str] = []
    for key, val in clean.items():
        if key in skipped:
            continue
        if isinstance(val, dict):
            if not val:
                continue
            compact = ", ".join(f"`{k}`: `{v}`" for k, v in list(val.items())[:12])
            if len(val) > 12:
                compact += f", … (+{len(val) - 12} more)"
            lines.append(f"- **{key}**: {compact}")
        elif isinstance(val, list):
            if not val:
                continue
            preview = ", ".join(str(x) for x in val[:10])
            if len(val) > 10:
                preview += f", … (+{len(val) - 10} more)"
            lines.append(f"- **{key}**: {preview}")
        else:
            lines.append(f"- **{key}**: `{val}`")
    return "\n".join(lines) if lines else "- _No summary statistics._"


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


def _select_lineage_mismatches(lineage_df: pd.DataFrame) -> pd.DataFrame:
    if lineage_df.empty:
        return lineage_df
    type_col = _find_col(lineage_df, ["alert_type", "flag_type", "status", "category"])
    if type_col is None:
        return pd.DataFrame(columns=lineage_df.columns)
    mask = lineage_df[type_col].astype(str).str.lower() == "lineage_mismatch"
    out = lineage_df.loc[mask].copy()
    ffpm_col = _find_col(out, ["ffpm", "FFPM", "max_ffpm"])
    if ffpm_col is not None:
        out = out.sort_values(ffpm_col, ascending=False, na_position="last")
    return out


def _select_inverted_curves(curves_df: pd.DataFrame) -> pd.DataFrame:
    if curves_df.empty:
        return curves_df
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
        mask = curves_df[flag_col].astype(str).str.contains("invert|slope", case=False, na=False)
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
        return overlap_df
    flag_col = _find_col(overlap_df, ["high_leakage", "is_high_leakage", "leakage_flag"])
    if flag_col is not None:
        col = overlap_df[flag_col]
        if col.dtype == bool:
            return overlap_df.loc[col].copy()
        return overlap_df.loc[col.astype(str).str.lower().isin({"true", "1", "yes", "high"})].copy()
    rate_col = _find_col(overlap_df, ["overlap_rate", "patient_aware_overlap_rate"])
    if rate_col is not None:
        rates = pd.to_numeric(overlap_df[rate_col], errors="coerce")
        return overlap_df.loc[rates >= 0.8].copy()
    return pd.DataFrame(columns=overlap_df.columns)


def _count_or_fallback(df: pd.DataFrame, stats: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in stats and stats[key] is not None:
            return stats[key]
    return len(df)


def _build_report_md(
    *,
    generated_at: str,
    lineage_df: pd.DataFrame,
    lineage_stats: dict[str, Any],
    drift_df: pd.DataFrame,
    drift_stats: dict[str, Any],
    curves_df: pd.DataFrame,
    curves_stats: dict[str, Any],
    overlap_df: pd.DataFrame,
    overlap_stats: dict[str, Any],
    forum_paths: list[Path],
) -> str:
    mismatches = _select_lineage_mismatches(lineage_df)
    inverted = _select_inverted_curves(curves_df)
    high_leakage = _select_high_leakage(overlap_df)

    lineage_status = lineage_stats.get("status", "ok" if lineage_stats else "skipped")
    drift_status = drift_stats.get("status", "ok" if drift_stats else "skipped")
    curves_status = curves_stats.get("status", "ok" if curves_stats else "skipped")
    overlap_status = overlap_stats.get("status", "ok" if overlap_stats else "skipped")

    n_inverted = _count_or_fallback(
        inverted, curves_stats, ["n_inverted_curves", "n_inverted", "inverted_curves"]
    )

    summary_rows = pd.DataFrame(
        [
            {
                "Module": "M-A Lineage & Fusion Concordance",
                "Status": lineage_status,
                "Rows": len(lineage_df),
                "Key Finding": f"{len(mismatches):,} lineage_mismatch alert(s)",
            },
            {
                "Module": "M-B Cross-Dataset Drift & Siblings",
                "Status": drift_status,
                "Rows": len(drift_df),
                "Key Finding": f"{len(drift_df):,} drift/duplicate record(s)",
            },
            {
                "Module": "M-C Dose-Response Curve Sanity",
                "Status": curves_status,
                "Rows": len(curves_df),
                "Key Finding": f"{n_inverted} inverted (slope <= 0) curve(s)",
            },
            {
                "Module": "M-D Cohort Overlap & Leakage",
                "Status": overlap_status,
                "Rows": len(overlap_df),
                "Key Finding": f"{len(high_leakage):,} high-leakage cohort slice(s) (>=80%)",
            },
        ]
    )

    sections: list[str] = [
        "# cancer-screen-qc Audit Report",
        "",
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
        warnings.append(f"- **Lineage/fusion mismatches detected**: {len(mismatches):,} record(s){extra}.")
    n_inv_finite_str = curves_stats.get("n_inverted_with_finite_ic50_passed_str")
    if isinstance(n_inverted, (int, float)) and n_inverted > 0:
        detail_suffix = (
            f" ({int(n_inv_finite_str):,} with finite `ic50` and `passed_str_profiling=True`)"
            if isinstance(n_inv_finite_str, (int, float))
            else ""
        )
        warnings.append(
            f"- **Inverted dose-response curves (`slope <= 0`)**: {int(n_inverted):,} curve(s) flagged{detail_suffix}; "
            "do not treat finite `ic50` estimates from inverted fits as valid potency values."
        )
    if len(high_leakage) > 0:
        warnings.append(
            f"- **High cohort overlap / leakage (>=80%)**: {len(high_leakage):,} slice(s) should not be "
            "presented as independent validation cohorts."
        )
    if len(drift_df) > 0:
        warnings.append(
            f"- **Cross-dataset drift / PatientID siblings**: {len(drift_df):,} record(s) require "
            "label reconciliation or patient-level deduplication before statistical testing."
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
            "### Top Lineage/Fusion Alerts",
            "",
            _md_table(
                mismatches if not mismatches.empty else lineage_df,
                max_rows=15,
            ),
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
    filters = curves_stats.get("recommended_filters") or curves_stats.get("recommended_filter_rules")
    if filters:
        sections.extend(["### Recommended Clean-Data Filter Rules", ""])
        if isinstance(filters, dict):
            for k, v in filters.items():
                sections.append(f"- **{k}**: `{v}`")
        elif isinstance(filters, list):
            for item in filters:
                sections.append(f"- {item}")
        else:
            sections.append(f"- {filters}")
        sections.append("")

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
    """Write optional Markdown community-feedback drafts for upstream QC forums."""
    drafts_dir = out_dir / "forum_drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    mismatches = _select_lineage_mismatches(lineage_df)
    if not mismatches.empty:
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
                "OncotreeLineage",
                "OncotreeSubtype",
                "canonical_fusion",
                "raw_fusion",
                "fusion_name",
                "FusionName",
                "ffpm",
                "FFPM",
                "expected_lineages",
                "expected_diseases",
                "known_misidentified_rrid",
                "alert_type",
                "severity",
            ]
            if c in mismatches.columns
        ]
        body = "\n".join(
            [
                "# Draft Community QC Feedback: Potential Lineage–Fusion Mismatches",
                "",
                f"_Draft generated by `cancer-screen-qc` on `{generated_at}` (review manually before posting)._",
                "",
                f"> {RESEARCH_USE_ONLY_DISCLAIMER}",
                "",
                "## Summary",
                "",
                f"Automated concordance screening between registered cell-line annotations (`Model.csv`) "
                f"and filtered RNA-seq fusion calls (`OmicsFusionFiltered.csv`) identified "
                f"**{len(mismatches):,}** potential `lineage_mismatch` candidate(s).",
                "",
                "We are sharing these candidates so the curation team can verify whether the affected "
                "models reflect misidentification, cross-contamination, atypical fusion-positive cases, "
                "or annotation lag.",
                "",
                "## Top Flagged Candidates",
                "",
                _md_table(mismatches, columns=preferred_cols or None, max_rows=20),
                "",
                "## Suggested Verification Checklist",
                "",
                "1. Cross-check each model's `RRID` against Cellosaurus misidentification / contamination notices.",
                "2. Inspect raw fusion read support (`JunctionReadCount`, `SpanningFragCount`, `FFPM`) and expression of lineage marker genes.",
                "3. Verify STR profiling and SNP concordance against reference donor samples where available.",
                "",
                "## Method Notes",
                "",
                _stats_bullets(lineage_stats),
                "",
                "_Please remove any speculative wording and confirm exact dataset release versions before submission._",
                "",
            ]
        )
        lineage_draft_path.write_text(body, encoding="utf-8")
        written["forum_draft_lineage_mismatch"] = lineage_draft_path

    inverted = _select_inverted_curves(curves_df)
    n_inverted = _count_or_fallback(
        inverted, curves_stats, ["n_inverted_curves", "n_inverted", "inverted_curves"]
    )
    has_inverted = (not inverted.empty) or (isinstance(n_inverted, (int, float)) and n_inverted > 0)
    if has_inverted:
        curve_draft_path = drafts_dir / "dose_response_inverted_curves_draft.md"
        preferred_curve_cols = [
            c
            for c in [
                "dataset",
                "screen",
                "screen_id",
                "model_id",
                "ModelID",
                "cell_line_name",
                "drug_name",
                "name",
                "broad_id",
                "slope",
                "r2",
                "auc",
                "ic50_uM",
                "ic50",
                "passed_str_profiling",
                "flag_inverted_slope",
                "flag_inverted_with_finite_ic50",
                "anomaly_flags",
                "is_inverted",
            ]
            if c in inverted.columns
        ]
        filters = curves_stats.get("recommended_filters") or curves_stats.get("recommended_filter_rules")
        filter_block: list[str] = []
        if filters:
            filter_block.extend(["## Recommended Downstream Filtering", ""])
            if isinstance(filters, dict):
                for k, v in filters.items():
                    filter_block.append(f"- **{k}**: `{v}`")
            elif isinstance(filters, list):
                for item in filters:
                    filter_block.append(f"- {item}")
            else:
                filter_block.append(f"- {filters}")
            filter_block.append("")

        body = "\n".join(
            [
                "# Draft Community QC Feedback: Inverted Dose-Response Curves (`slope <= 0`)",
                "",
                f"_Draft generated by `cancer-screen-qc` on `{generated_at}` (review manually before posting)._",
                "",
                f"> {RESEARCH_USE_ONLY_DISCLAIMER}",
                "",
                "## Summary",
                "",
                f"Automated curve-fitting quality control flagged **{n_inverted}** inverted "
                "dose-response curve(s) with non-positive Hill slope (`slope <= 0`). When finite `ic50` "
                "values from inverted 4PL fits are used directly without slope/R² gating, potency "
                "estimates can be substantially inflated.",
                "",
                "## Example Flagged Curves",
                "",
                _md_table(inverted, columns=preferred_curve_cols or None, max_rows=20),
                "",
                *filter_block,
                "## Audit Statistics",
                "",
                _stats_bullets(curves_stats, skip_keys={"recommended_filters", "recommended_filter_rules"}),
                "",
                "## Suggested Documentation / Upstream Action",
                "",
                "1. Consider adding explicit QC warning flags or guidance highlighting `slope <= 0` entries in release notes.",
                "2. Recommend masking finite `ic50` values when `slope <= 0` or `r2` falls below the release threshold.",
                "",
                "_Please confirm exact dataset release versions and parameter definitions before posting._",
                "",
            ]
        )
        curve_draft_path.write_text(body, encoding="utf-8")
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
) -> dict[str, Path]:
    """Write all QC CSV tables, JSON summary, Markdown report, and optional forum drafts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    lineage_clean = _sanitize_dataframe_for_csv(lineage_df)
    drift_clean = _sanitize_dataframe_for_csv(drift_df)
    curves_clean = _sanitize_dataframe_for_csv(curves_df)
    overlap_clean = _sanitize_dataframe_for_csv(overlap_df)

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

    summary_payload = _sanitize_for_json(
        {
            "tool": "cancer-screen-qc",
            "generated_at_utc": generated_at,
            "disclaimer": RESEARCH_USE_ONLY_DISCLAIMER,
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

    report_md = _build_report_md(
        generated_at=generated_at,
        lineage_df=lineage_clean,
        lineage_stats=lineage_stats,
        drift_df=drift_clean,
        drift_stats=drift_stats,
        curves_df=curves_clean,
        curves_stats=curves_stats,
        overlap_df=overlap_clean,
        overlap_stats=overlap_stats,
        forum_paths=list(forum_written.values()),
    )
    paths["report_md"].write_text(report_md, encoding="utf-8")

    return paths
