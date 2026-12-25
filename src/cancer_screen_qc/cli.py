"""Command-line interface for cancer-screen-qc."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

import cancer_screen_qc.loaders as loaders
from cancer_screen_qc.audit_cross_dataset import run_cross_dataset_audit
from cancer_screen_qc.audit_curves import run_curve_sanity_audit
from cancer_screen_qc.audit_lineage_fusion import run_lineage_fusion_audit
from cancer_screen_qc.audit_overlap import run_cohort_overlap_audit
from cancer_screen_qc.report import write_qc_outputs


def _get_tool_version() -> str:
    try:
        return importlib.metadata.version("cancer-screen-qc")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0+unknown"


def _default_catalog_path() -> Path:
    """Resolve canonical_fusions.yaml via package resources or repo fallback."""
    if hasattr(loaders, "get_default_catalog_path"):
        return Path(loaders.get_default_catalog_path())
    pkg_repo_candidate = Path(__file__).resolve().parents[2] / "config" / "canonical_fusions.yaml"
    if pkg_repo_candidate.exists():
        return pkg_repo_candidate
    cwd_candidate = Path.cwd() / "config" / "canonical_fusions.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    return pkg_repo_candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_metadata(path: Path) -> dict[str, Any]:
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file())
        return {
            "path": str(path),
            "is_directory": True,
            "file_count": len(files),
            "sha256": None,
            "size_bytes": None,
        }
    return {
        "path": str(path),
        "is_directory": False,
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _load_misidentified_rrids(path: Path) -> set[str]:
    """Load RRIDs from a newline-delimited text file or CSV/TSV containing an RRID column."""
    if path.suffix.lower() in {".csv", ".tsv", ".txt"}:
        text = path.read_text(encoding="utf-8")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        if "," in first_line or "\t" in first_line:
            sep = "\t" if path.suffix.lower() == ".tsv" or "\t" in first_line else ","
            df = pd.read_csv(path, sep=sep)
            for col in df.columns:
                if col.strip().lower() == "rrid":
                    return {
                        str(v).strip().upper()
                        for v in df[col].dropna()
                        if str(v).strip()
                    }
        return {
            line.strip().split()[0].upper()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
    raise ValueError(f"Unsupported Cellosaurus misidentification file format: {path}")


def _validate_thresholds(args: argparse.Namespace) -> None:
    """Validate numeric CLI thresholds (finite, non-negative, ordered dose bounds)."""
    numeric_checks = [
        ("--min-ffpm", args.min_ffpm),
        ("--min-r2", args.min_r2),
        ("--max-auc", args.max_auc),
        ("--min-dose-um", args.min_dose_um),
        ("--max-dose-um", args.max_dose_um),
    ]
    for flag, value in numeric_checks:
        if not math.isfinite(value):
            raise ValueError(f"Invalid {flag}={value}: threshold must be a finite number.")
    if args.min_ffpm < 0.0:
        raise ValueError(f"Invalid --min-ffpm={args.min_ffpm}: must be >= 0.0.")
    if not (-1.0 <= args.min_r2 <= 1.0):
        raise ValueError(f"Invalid --min-r2={args.min_r2}: must be between -1.0 and 1.0.")
    if args.max_auc <= 0.0:
        raise ValueError(f"Invalid --max-auc={args.max_auc}: must be > 0.0.")
    if args.min_dose_um <= 0.0:
        raise ValueError(f"Invalid --min-dose-um={args.min_dose_um}: must be > 0.0.")
    if args.max_dose_um <= args.min_dose_um:
        raise ValueError(
            f"Invalid dose bounds: --max-dose-um ({args.max_dose_um}) must be greater than "
            f"--min-dose-um ({args.min_dose_um})."
        )


def _parse_target_drugs(raw_items: list[str] | None) -> list[str] | None:
    """Parse repeatable --target-drugs entries, splitting ONLY on ';' to preserve commas (e.g. 1S,3R-RSL-3)."""
    if not raw_items:
        return None
    drugs: list[str] = []
    for item in raw_items:
        for token in item.split(";"):
            cleaned = token.strip()
            if cleaned:
                drugs.append(cleaned)
    return drugs or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cancer-screen-qc",
        description=(
            "Pan-cancer quality control audit CLI for DepMap, PRISM, GDSC, and CTRP "
            "cell-line and drug-screening datasets. Research Use Only."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run lineage/fusion, cross-dataset drift, curve sanity, and cohort overlap audits.",
    )
    audit_parser.add_argument("--depmap-model", type=Path, default=None, help="Path to DepMap Model.csv.")
    audit_parser.add_argument(
        "--depmap-fusions", type=Path, default=None, help="Path to DepMap OmicsFusionFiltered.csv."
    )
    audit_parser.add_argument(
        "--prism-primary", type=Path, default=None, help="Path to PRISM Primary matrix CSV."
    )
    audit_parser.add_argument(
        "--prism-secondary",
        type=Path,
        default=None,
        help="Path to PRISM Secondary dose-response curve parameters CSV.",
    )
    audit_parser.add_argument(
        "--gdsc",
        type=Path,
        action="append",
        default=None,
        help="Path to GDSC fitted dose-response (.xlsx or .csv). Repeatable (e.g. GDSC2 and GDSC1).",
    )
    audit_parser.add_argument(
        "--gdsc-label",
        type=str,
        action="append",
        default=None,
        help=(
            "Optional dataset label(s) matching --gdsc inputs. Defaults to auto-detecting "
            "from the DATASET column (e.g. GDSC1/GDSC2)."
        ),
    )
    audit_parser.add_argument(
        "--ctrp",
        "--ctrp-dir",
        dest="ctrp",
        type=Path,
        default=None,
        help="Path to CTRP v2 (.rds, .txt/.csv, or CTD² directory).",
    )
    audit_parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Path to canonical fusion YAML catalog (default: bundled canonical_fusions.yaml).",
    )
    audit_parser.add_argument(
        "--cellosaurus-misid",
        type=Path,
        default=None,
        help="Optional Cellosaurus known-misidentified RRID list (text/CSV/TSV).",
    )
    audit_parser.add_argument(
        "--min-ffpm",
        type=float,
        default=0.0,
        help="Minimum FFPM threshold for fusion calls (default: 0.0).",
    )
    audit_parser.add_argument(
        "--min-r2",
        type=float,
        default=0.3,
        help="Minimum R² threshold for curve sanity audit (default: 0.3).",
    )
    audit_parser.add_argument(
        "--max-auc",
        type=float,
        default=1.5,
        help="Maximum valid AUC threshold for normalized [0,1] curve sanity audit (default: 1.5).",
    )
    audit_parser.add_argument(
        "--min-dose-um",
        type=float,
        default=0.00061,
        help="Fallback minimum tested dose in uM when row-level min_conc is missing (default: 0.00061).",
    )
    audit_parser.add_argument(
        "--max-dose-um",
        type=float,
        default=10.0,
        help="Fallback maximum tested dose in uM when row-level max_conc is missing (default: 10.0).",
    )
    audit_parser.add_argument(
        "--target-drugs",
        type=str,
        action="append",
        default=None,
        help=(
            "Target drug names for focused cohort overlap breakdown. Repeatable or "
            "semicolon-separated (';') so names like '1S,3R-RSL-3' stay intact."
        ),
    )
    audit_parser.add_argument(
        "--emit-forum-drafts",
        action="store_true",
        help="Emit optional Markdown drafts in <out>/forum_drafts/ for upstream QC reporting.",
    )
    audit_parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for QC reports and CSV/JSON tables (default: results).",
    )
    return parser


def _validate_existing(label: str, path: Path | None) -> None:
    if path is not None and not path.exists():
        raise FileNotFoundError(f"Input file for {label} not found: {path}")


def _run_audit(args: argparse.Namespace) -> int:
    _validate_thresholds(args)

    gdsc_paths: list[Path] = list(args.gdsc) if args.gdsc else []
    gdsc_labels_raw: list[str] = list(args.gdsc_label) if args.gdsc_label else []
    if gdsc_labels_raw and len(gdsc_labels_raw) != len(gdsc_paths):
        raise ValueError(
            f"Number of --gdsc-label arguments ({len(gdsc_labels_raw)}) must match "
            f"number of --gdsc arguments ({len(gdsc_paths)})."
        )

    single_input_specs = [
        ("--depmap-model", args.depmap_model),
        ("--depmap-fusions", args.depmap_fusions),
        ("--prism-primary", args.prism_primary),
        ("--prism-secondary", args.prism_secondary),
        ("--ctrp", args.ctrp),
    ]
    if all(p is None for _, p in single_input_specs) and not gdsc_paths:
        print(
            "Error: At least one dataset input must be provided "
            "(e.g., --depmap-model, --depmap-fusions, --prism-primary, "
            "--prism-secondary, --gdsc, or --ctrp).",
            file=sys.stderr,
        )
        return 2

    for label, path in single_input_specs:
        _validate_existing(label, path)
    for gdsc_path in gdsc_paths:
        _validate_existing("--gdsc", gdsc_path)
    _validate_existing("--cellosaurus-misid", args.cellosaurus_misid)

    catalog_path = args.catalog if args.catalog is not None else _default_catalog_path()
    if args.depmap_fusions is not None and not catalog_path.exists():
        raise FileNotFoundError(
            f"Canonical fusion catalog not found: {catalog_path}. "
            "Provide a valid path via --catalog."
        )

    # Record input provenance hashes
    input_files_meta: dict[str, Any] = {}
    for flag, path in single_input_specs:
        if path is not None:
            input_files_meta[flag.lstrip("-").replace("-", "_")] = _file_metadata(path)
    if gdsc_paths:
        input_files_meta["gdsc"] = [_file_metadata(p) for p in gdsc_paths]
    if args.cellosaurus_misid is not None:
        input_files_meta["cellosaurus_misid"] = _file_metadata(args.cellosaurus_misid)

    catalog_sha256: str | None = _sha256_file(catalog_path) if catalog_path.exists() else None

    # Load provided inputs
    model_df: pd.DataFrame | None = None
    if args.depmap_model is not None:
        model_df = loaders.load_depmap_model(args.depmap_model)

    fusion_df: pd.DataFrame | None = None
    if args.depmap_fusions is not None:
        fusion_df = loaders.load_depmap_fusions(args.depmap_fusions)

    model_ids: set[str] | None = None
    if model_df is not None and "ModelID" in model_df.columns:
        model_ids = set(model_df["ModelID"].dropna().astype(str))

    prism_primary_ids: set[str] | None = None
    prism_primary_summary_raw: dict[str, Any] | None = None
    prism_primary_summary: dict[str, Any] | None = None
    if args.prism_primary is not None:
        if hasattr(loaders, "load_prism_primary_summary"):
            prism_primary_summary_raw = loaders.load_prism_primary_summary(
                args.prism_primary, model_ids=model_ids
            )
            prism_primary_ids = set(
                prism_primary_summary_raw.get(
                    "matched_ids", prism_primary_summary_raw.get("measured_ids", set())
                )
            )
            prism_primary_summary = {
                "n_measured_total": prism_primary_summary_raw.get(
                    "n_measured_total", len(prism_primary_summary_raw.get("measured_ids", set()))
                ),
                "n_matched_to_model": prism_primary_summary_raw.get(
                    "n_matched_to_model", len(prism_primary_ids)
                ),
                "unmatched_ids": sorted(prism_primary_summary_raw.get("unmatched_ids", set())),
                "n_unmatched": len(prism_primary_summary_raw.get("unmatched_ids", set())),
                "orientation": prism_primary_summary_raw.get("orientation"),
            }
        else:
            prism_primary_ids = loaders.load_prism_primary_ids(args.prism_primary, model_ids=model_ids)
            prism_primary_summary = {
                "n_measured_total": len(prism_primary_ids),
                "n_matched_to_model": len(prism_primary_ids),
                "unmatched_ids": [],
                "n_unmatched": 0,
            }

    prism_secondary_df: pd.DataFrame | None = None
    if args.prism_secondary is not None:
        prism_secondary_df = loaders.load_prism_secondary(args.prism_secondary)

    gdsc_df: pd.DataFrame | None = None
    if gdsc_paths:
        gdsc_parts: list[pd.DataFrame] = []
        for idx, gpath in enumerate(gdsc_paths):
            glabel = gdsc_labels_raw[idx] if gdsc_labels_raw else None
            gdsc_parts.append(loaders.load_gdsc_table(gpath, dataset_label=glabel))
        gdsc_df = pd.concat(gdsc_parts, ignore_index=True) if len(gdsc_parts) > 1 else gdsc_parts[0]

    ctrp_df: pd.DataFrame | None = None
    if args.ctrp is not None:
        ctrp_df = loaders.load_ctrp_table(args.ctrp)

    misid_rrids: set[str] | None = None
    if args.cellosaurus_misid is not None:
        misid_rrids = _load_misidentified_rrids(args.cellosaurus_misid)

    target_drugs = _parse_target_drugs(args.target_drugs)

    # M-A: Lineage & Fusion Concordance Audit
    if model_df is not None and fusion_df is not None:
        lineage_df, lineage_stats = run_lineage_fusion_audit(
            model_df,
            fusion_df,
            catalog_path,
            min_ffpm=args.min_ffpm,
            cellosaurus_misid_rrids=misid_rrids,
        )
        lineage_stats = {"status": "ok", **lineage_stats}
    else:
        reason = (
            "Requires both --depmap-model and --depmap-fusions"
            if (model_df is not None or fusion_df is not None)
            else "Skipped (no DepMap model/fusion input provided)"
        )
        if fusion_df is not None and model_df is None:
            print(f"Warning: M-A skipped: {reason}.", file=sys.stderr)
        lineage_df = pd.DataFrame()
        lineage_stats = {"status": "skipped", "reason": reason}

    # M-B: Cross-Dataset Annotation Drift & PatientID Siblings
    if model_df is not None:
        drift_df, drift_stats = run_cross_dataset_audit(
            model_df,
            gdsc_df=gdsc_df,
            ctrp_df=ctrp_df,
        )
        drift_stats = {"status": "ok", **drift_stats}
    else:
        drift_df = pd.DataFrame()
        drift_stats = {"status": "skipped", "reason": "Requires --depmap-model"}

    # M-C: Dose-Response Curve Sanity Audit
    if any(x is not None for x in (prism_secondary_df, gdsc_df, ctrp_df)):
        curves_df, curves_stats = run_curve_sanity_audit(
            prism_secondary_df=prism_secondary_df,
            gdsc_df=gdsc_df,
            ctrp_df=ctrp_df,
            min_r2=args.min_r2,
            max_auc=args.max_auc,
            min_dose_uM=args.min_dose_um,
            max_dose_uM=args.max_dose_um,
        )
        curves_stats = {"status": "ok", **curves_stats}
    else:
        curves_df = pd.DataFrame()
        curves_stats = {
            "status": "skipped",
            "reason": "Requires at least one of --prism-secondary, --gdsc, or --ctrp",
        }

    # M-D: Cohort Overlap & Data Leakage Audit
    n_distinct_screens = sum(
        [
            1 if prism_primary_ids is not None else 0,
            1 if prism_secondary_df is not None else 0,
            int(gdsc_df["dataset"].nunique()) if (gdsc_df is not None and "dataset" in gdsc_df.columns and not gdsc_df.empty) else (1 if gdsc_df is not None else 0),
            1 if ctrp_df is not None else 0,
        ]
    )
    if model_df is None or n_distinct_screens == 0:
        overlap_df = pd.DataFrame()
        overlap_stats: dict[str, Any] = {
            "status": "skipped",
            "reason": "Requires --depmap-model and at least two screen cohorts",
            "n_screens_provided": n_distinct_screens,
        }
    elif n_distinct_screens < 2:
        overlap_df = pd.DataFrame()
        overlap_stats = {
            "status": "skipped_single_screen",
            "reason": "At least two distinct screen cohorts are required for overlap comparison",
            "n_screens_provided": n_distinct_screens,
        }
    else:
        overlap_df, overlap_stats = run_cohort_overlap_audit(
            model_df,
            prism_primary_ids=prism_primary_ids,
            prism_primary_summary=prism_primary_summary_raw,
            prism_secondary_df=prism_secondary_df,
            gdsc_df=gdsc_df,
            ctrp_df=ctrp_df,
            target_drugs=target_drugs,
        )
        overlap_stats = {"status": "ok", "n_screens_provided": n_distinct_screens, **overlap_stats}

    # Build provenance dictionary for qc_summary.json
    scale_normalization: dict[str, Any] = {}
    if isinstance(curves_stats.get("scale_normalization"), dict):
        scale_normalization.update(curves_stats["scale_normalization"])
    if ctrp_df is not None and "lower_limit_scale" in ctrp_df.columns and "ctrp" not in scale_normalization.get("datasets", {}):
        ll_vals = sorted(ctrp_df["lower_limit_scale"].dropna().astype(str).unique().tolist())
        auc_vals = (
            sorted(ctrp_df["auc_scale"].dropna().astype(str).unique().tolist())
            if "auc_scale" in ctrp_df.columns
            else []
        )
        scale_normalization.setdefault(
            "CTRPv2",
            {"lower_limit_scale": ll_vals, "auc_scale": auc_vals},
        )

    mapping_coverage: dict[str, Any] = {}
    if isinstance(drift_stats.get("mapping_coverage"), dict):
        mapping_coverage.update(drift_stats["mapping_coverage"])
    elif isinstance(drift_stats.get("mapping_summary"), dict):
        mapping_coverage.update(drift_stats["mapping_summary"])

    cli_options = {
        "min_ffpm": args.min_ffpm,
        "min_r2": args.min_r2,
        "max_auc": args.max_auc,
        "min_dose_um": args.min_dose_um,
        "max_dose_um": args.max_dose_um,
        "target_drugs": target_drugs,
        "gdsc_label": gdsc_labels_raw or None,
        "emit_forum_drafts": bool(args.emit_forum_drafts),
    }

    provenance = {
        "tool_version": _get_tool_version(),
        "input_files": input_files_meta,
        "catalog_path": str(catalog_path),
        "catalog_sha256": catalog_sha256,
        "cli_options": cli_options,
        "scale_normalization": scale_normalization,
        "mapping_coverage": mapping_coverage,
        "prism_primary_summary": prism_primary_summary,
    }

    written = write_qc_outputs(
        args.out,
        lineage_df=lineage_df,
        lineage_stats=lineage_stats,
        drift_df=drift_df,
        drift_stats=drift_stats,
        curves_df=curves_df,
        curves_stats=curves_stats,
        overlap_df=overlap_df,
        overlap_stats=overlap_stats,
        emit_forum_drafts=args.emit_forum_drafts,
        provenance=provenance,
    )

    print(
        f"cancer-screen-qc audit complete -> {args.out}\n"
        f"  M-A lineage/fusion rows : {len(lineage_df)} ({lineage_stats.get('status')})\n"
        f"  M-B cross-dataset rows  : {len(drift_df)} ({drift_stats.get('status')})\n"
        f"  M-C curve anomaly rows  : {len(curves_df)} ({curves_stats.get('status')})\n"
        f"  M-D cohort overlap rows : {len(overlap_df)} ({overlap_stats.get('status')})\n"
        f"  Files written           : {len(written)}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cancer-screen-qc."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            return _run_audit(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
