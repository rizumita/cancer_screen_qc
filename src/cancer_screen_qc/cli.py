"""Command-line interface for cancer-screen-qc."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from cancer_screen_qc.audit_cross_dataset import run_cross_dataset_audit
from cancer_screen_qc.audit_curves import run_curve_sanity_audit
from cancer_screen_qc.audit_lineage_fusion import run_lineage_fusion_audit
from cancer_screen_qc.audit_overlap import run_cohort_overlap_audit
from cancer_screen_qc.loaders import (
    load_ctrp_table,
    load_depmap_fusions,
    load_depmap_model,
    load_gdsc_table,
    load_prism_primary_ids,
    load_prism_secondary,
)
from cancer_screen_qc.report import write_qc_outputs


def _default_catalog_path() -> Path:
    """Locate config/canonical_fusions.yaml relative to the package or repo root."""
    pkg_repo_candidate = Path(__file__).resolve().parents[2] / "config" / "canonical_fusions.yaml"
    if pkg_repo_candidate.exists():
        return pkg_repo_candidate
    cwd_candidate = Path.cwd() / "config" / "canonical_fusions.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    return pkg_repo_candidate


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
        "--gdsc", type=Path, default=None, help="Path to GDSC fitted dose-response (.xlsx or .csv)."
    )
    audit_parser.add_argument(
        "--gdsc-label", type=str, default="GDSC2", help="Dataset label for GDSC input (default: GDSC2)."
    )
    audit_parser.add_argument(
        "--ctrp", type=Path, default=None, help="Path to CTRP v2 (.rds, .txt/.csv, or directory)."
    )
    audit_parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Path to canonical fusion YAML catalog (default: config/canonical_fusions.yaml).",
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
        help="Maximum valid AUC threshold for curve sanity audit (default: 1.5).",
    )
    audit_parser.add_argument(
        "--min-dose-um",
        type=float,
        default=0.00061,
        help="Minimum tested dose in uM for IC50 out-of-range check (default: 0.00061).",
    )
    audit_parser.add_argument(
        "--max-dose-um",
        type=float,
        default=10.0,
        help="Maximum tested dose in uM for IC50 out-of-range check (default: 10.0).",
    )
    audit_parser.add_argument(
        "--target-drugs",
        type=str,
        default=None,
        help="Optional comma-separated drug names for focused cohort overlap breakdown.",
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
    input_specs = [
        ("--depmap-model", args.depmap_model),
        ("--depmap-fusions", args.depmap_fusions),
        ("--prism-primary", args.prism_primary),
        ("--prism-secondary", args.prism_secondary),
        ("--gdsc", args.gdsc),
        ("--ctrp", args.ctrp),
    ]
    if all(p is None for _, p in input_specs):
        print(
            "Error: At least one dataset input must be provided "
            "(e.g., --depmap-model, --depmap-fusions, --prism-primary, "
            "--prism-secondary, --gdsc, or --ctrp).",
            file=sys.stderr,
        )
        return 2

    for label, path in input_specs:
        _validate_existing(label, path)
    _validate_existing("--cellosaurus-misid", args.cellosaurus_misid)

    catalog_path = args.catalog if args.catalog is not None else _default_catalog_path()
    if args.depmap_fusions is not None and not catalog_path.exists():
        raise FileNotFoundError(
            f"Canonical fusion catalog not found: {catalog_path}. "
            "Provide a valid path via --catalog."
        )

    # Load provided inputs
    model_df: pd.DataFrame | None = None
    if args.depmap_model is not None:
        model_df = load_depmap_model(args.depmap_model)

    fusion_df: pd.DataFrame | None = None
    if args.depmap_fusions is not None:
        fusion_df = load_depmap_fusions(args.depmap_fusions)

    model_ids: set[str] | None = None
    if model_df is not None and "ModelID" in model_df.columns:
        model_ids = set(model_df["ModelID"].dropna().astype(str))

    prism_primary_ids: set[str] | None = None
    if args.prism_primary is not None:
        prism_primary_ids = load_prism_primary_ids(args.prism_primary, model_ids=model_ids)

    prism_secondary_df: pd.DataFrame | None = None
    if args.prism_secondary is not None:
        prism_secondary_df = load_prism_secondary(args.prism_secondary)

    gdsc_df: pd.DataFrame | None = None
    if args.gdsc is not None:
        gdsc_df = load_gdsc_table(args.gdsc, dataset_label=args.gdsc_label)

    ctrp_df: pd.DataFrame | None = None
    if args.ctrp is not None:
        ctrp_df = load_ctrp_table(args.ctrp)

    misid_rrids: set[str] | None = None
    if args.cellosaurus_misid is not None:
        misid_rrids = _load_misidentified_rrids(args.cellosaurus_misid)

    target_drugs: list[str] | None = None
    if args.target_drugs:
        target_drugs = [d.strip() for d in args.target_drugs.split(",") if d.strip()]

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
        lineage_stats: dict[str, Any] = {"status": "skipped", "reason": reason}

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
    has_any_screen = any(
        x is not None for x in (prism_primary_ids, prism_secondary_df, gdsc_df, ctrp_df)
    )
    if model_df is not None and has_any_screen:
        overlap_df, overlap_stats = run_cohort_overlap_audit(
            model_df,
            prism_primary_ids=prism_primary_ids,
            prism_secondary_df=prism_secondary_df,
            gdsc_df=gdsc_df,
            ctrp_df=ctrp_df,
            target_drugs=target_drugs,
        )
        overlap_stats = {"status": "ok", **overlap_stats}
    else:
        overlap_df = pd.DataFrame()
        overlap_stats = {
            "status": "skipped",
            "reason": "Requires --depmap-model and at least one screen input",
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
