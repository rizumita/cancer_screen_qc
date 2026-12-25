"""End-to-end tests for the cancer-screen-qc CLI and report generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cancer_screen_qc.cli import main
from cancer_screen_qc.report import write_qc_outputs


def _reject_json_constant(token: str) -> None:
    raise AssertionError(f"Non-standard JSON constant found: {token}")


def _write_synthetic_inputs(tmp_path: Path) -> dict[str, Path]:
    model_path = tmp_path / "Model.csv"
    pd.DataFrame(
        [
            {
                "ModelID": "ACH-001275",
                "PatientID": "PT-001",
                "CellLineName": "OSA 1777",
                "StrippedCellLineName": "OSA1777",
                "RRID": "CVCL_ZV94",
                "SangerModelID": "SIDM00001",
                "COSMICID": "1001",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Osteosarcoma",
                "OncotreeSubtype": "Osteosarcoma",
                "PrimaryOrMetastasis": "Primary",
            },
            {
                "ModelID": "ACH-001454",
                "PatientID": "PT-005",
                "CellLineName": "C10",
                "StrippedCellLineName": "C10",
                "RRID": "CVCL_1099",
                "SangerModelID": "SIDM00006",
                "COSMICID": "1006",
                "OncotreeLineage": "Bowel",
                "OncotreePrimaryDisease": "Colorectal Adenocarcinoma",
                "OncotreeSubtype": "Colorectal Adenocarcinoma",
                "PrimaryOrMetastasis": "Primary",
            },
            {
                "ModelID": "ACH-000001",
                "PatientID": "PT-002",
                "CellLineName": "TC71",
                "StrippedCellLineName": "TC71",
                "RRID": "CVCL_2213",
                "SangerModelID": "SIDM00002",
                "COSMICID": "1002",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "PrimaryOrMetastasis": "Primary",
            },
            {
                "ModelID": "ACH-000002",
                "PatientID": "PT-002",
                "CellLineName": "TC71-SIB",
                "StrippedCellLineName": "TC71SIB",
                "RRID": "CVCL_9999",
                "SangerModelID": "SIDM00003",
                "COSMICID": "1003",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "PrimaryOrMetastasis": "Metastatic",
            },
            {
                "ModelID": "ACH-000003",
                "PatientID": "PT-003",
                "CellLineName": "A673",
                "StrippedCellLineName": "A673",
                "RRID": "CVCL_0080",
                "SangerModelID": "SIDM00004",
                "COSMICID": "1004",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "PrimaryOrMetastasis": "Primary",
            },
            {
                "ModelID": "ACH-000004",
                "PatientID": "PT-004",
                "CellLineName": "SK-N-MC",
                "StrippedCellLineName": "SKNMC",
                "RRID": "CVCL_0530",
                "SangerModelID": "SIDM00005",
                "COSMICID": "1005",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "PrimaryOrMetastasis": "Metastatic",
            },
        ]
    ).to_csv(model_path, index=False)

    fusions_path = tmp_path / "OmicsFusionFiltered.csv"
    pd.DataFrame(
        [
            {
                "ModelID": "ACH-001275",
                "FusionName": "SS18--SSX2",
                "JunctionReadCount": 42,
                "SpanningFragCount": 18,
                "FFPM": 8.7436,
            },
            {
                "ModelID": "ACH-001454",
                "FusionName": "EML4--ALK",
                "JunctionReadCount": 15,
                "SpanningFragCount": 8,
                "FFPM": 1.6628,
            },
            {
                "ModelID": "ACH-000001",
                "FusionName": "EWSR1--FLI1",
                "JunctionReadCount": 30,
                "SpanningFragCount": 12,
                "FFPM": 5.2,
            },
        ]
    ).to_csv(fusions_path, index=False)

    prism_primary_path = tmp_path / "prism_primary.csv"
    pd.DataFrame(
        {
            "broad_id": ["BRD-K0001", "BRD-K0002"],
            "ACH-000001": [-1.2, -0.4],
            "ACH-000003": [-0.8, float("nan")],
            "ACH-999999": [-0.5, -0.2],
            "ACH-001275": [float("nan"), float("nan")],
        }
    ).to_csv(prism_primary_path, index=False)

    prism_secondary_path = tmp_path / "prism_secondary.csv"
    pd.DataFrame(
        [
            {
                "depmap_id": "ACH-000001",
                "ccle_name": "TC71_BONE",
                "name": "METHOTREXATE",
                "broad_id": "BRD-K0001",
                "auc": 0.45,
                "ic50": 0.05,
                "slope": -1.2,
                "r2": 0.15,
                "lower_limit": 0.1,
                "upper_limit": 1.1,
                "passed_str_profiling": True,
                "screen_id": "HTS002",
            },
            {
                "depmap_id": "ACH-000003",
                "ccle_name": "A673_BONE",
                "name": "1S,3R-RSL-3",
                "broad_id": "BRD-K0003",
                "auc": 1.75,
                "ic50": 25.0,
                "slope": 1.1,
                "r2": 0.85,
                "lower_limit": 0.05,
                "upper_limit": 1.0,
                "passed_str_profiling": False,
                "screen_id": "HTS002",
            },
            {
                "depmap_id": "ACH-000001",
                "ccle_name": "TC71_BONE",
                "name": "ETOPOSIDE",
                "broad_id": "BRD-K0002",
                "auc": 0.62,
                "ic50": 0.0,
                "slope": -0.8,
                "r2": 0.4,
                "lower_limit": 0.0,
                "upper_limit": 1.0,
                "passed_str_profiling": True,
                "screen_id": "HTS002",
            },
        ]
    ).to_csv(prism_secondary_path, index=False)

    gdsc2_path = tmp_path / "gdsc2.csv"
    pd.DataFrame(
        [
            {
                "DATASET": "GDSC2",
                "SANGER_MODEL_ID": "SIDM00002",
                "COSMIC_ID": 1002,
                "CELL_LINE_NAME": "TC71",
                "DRUG_NAME": "Methotrexate",
                "AUC": 0.55,
                "LN_IC50": math.log(0.2),
                "MIN_CONC": 0.01,
                "MAX_CONC": 10.0,
                "TCGA_DESC": "MB",
            },
            {
                "DATASET": "GDSC2",
                "SANGER_MODEL_ID": "SIDM00005",
                "COSMIC_ID": 1005,
                "CELL_LINE_NAME": "SK-N-MC",
                "DRUG_NAME": "1S,3R-RSL-3",
                "AUC": 0.68,
                "LN_IC50": math.log(0.8),
                "MIN_CONC": 0.01,
                "MAX_CONC": 5.0,
                "TCGA_DESC": "EWS",
            },
        ]
    ).to_csv(gdsc2_path, index=False)

    gdsc1_path = tmp_path / "gdsc1.csv"
    pd.DataFrame(
        [
            {
                "DATASET": "GDSC1",
                "SANGER_MODEL_ID": "SIDM00006",
                "COSMIC_ID": 1006,
                "CELL_LINE_NAME": "C10",
                "DRUG_NAME": "Methotrexate",
                "AUC": 0.72,
                "LN_IC50": math.log(1.5),
                "MIN_CONC": 0.005,
                "MAX_CONC": 2.0,
                "TCGA_DESC": "COREAD",
            }
        ]
    ).to_csv(gdsc1_path, index=False)

    ctrp_path = tmp_path / "ctrp.csv"
    pd.DataFrame(
        [
            {
                "ccl_name": "TC71",
                "cpd_name": "methotrexate",
                "area_under_curve": 0.52,
                "apparent_ec50_umol": 0.3,
                "hill_slope": 0.0,
            },
            {
                "ccl_name": "TC71-SIB",
                "cpd_name": "1S,3R-RSL-3",
                "area_under_curve": 8.5,
                "apparent_ec50_umol": 0.4,
            },
        ]
    ).to_csv(ctrp_path, index=False)

    return {
        "model": model_path,
        "fusions": fusions_path,
        "prism_primary": prism_primary_path,
        "prism_secondary": prism_secondary_path,
        "gdsc2": gdsc2_path,
        "gdsc1": gdsc1_path,
        "ctrp": ctrp_path,
    }


def _assert_clean_csv(path: Path) -> None:
    assert path.exists() and path.stat().st_size > 0, f"CSV missing or 0-byte: {path}"
    df = pd.read_csv(path)
    assert len(df.columns) > 0, f"CSV has no headers: {path}"
    text = path.read_text(encoding="utf-8")
    tokens = {tok.strip().lower() for line in text.splitlines()[1:] for tok in line.split(",")}
    assert "inf" not in tokens, f"Found inf in {path}"
    assert "-inf" not in tokens, f"Found -inf in {path}"
    assert "+inf" not in tokens, f"Found +inf in {path}"
    assert "infinity" not in tokens, f"Found infinity in {path}"


def test_cli_full_e2e_hardened_with_provenance_and_repeatable_gdsc(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_full"
    stale_dir = out_dir / "forum_drafts"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_draft = stale_dir / "stale_old_draft.md"
    stale_draft.write_text("# stale\n", encoding="utf-8")

    rc = main(
        [
            "audit",
            "--depmap-model",
            str(inputs["model"]),
            "--depmap-fusions",
            str(inputs["fusions"]),
            "--prism-primary",
            str(inputs["prism_primary"]),
            "--prism-secondary",
            str(inputs["prism_secondary"]),
            "--gdsc",
            str(inputs["gdsc2"]),
            "--gdsc",
            str(inputs["gdsc1"]),
            "--ctrp-dir",
            str(inputs["ctrp"]),
            "--target-drugs",
            "1S,3R-RSL-3;METHOTREXATE",
            "--min-ffpm",
            "0.0",
            "--emit-forum-drafts",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    expected_files = [
        "qc_lineage_fusion_alerts.csv",
        "qc_cross_dataset_drift.csv",
        "qc_curve_anomalies.csv",
        "qc_cohort_overlap.csv",
        "qc_report.md",
        "qc_summary.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing/empty output: {fname}"
    for fname in expected_files[:4]:
        _assert_clean_csv(out_dir / fname)

    # Strict RFC 8259 JSON + full provenance (P2-16)
    summary = json.loads(
        (out_dir / "qc_summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["tool"] == "cancer-screen-qc"
    assert summary["tool_version"]
    assert summary["catalog_sha256"] and len(summary["catalog_sha256"]) == 64
    assert summary["cli_options"]["target_drugs"] == ["1S,3R-RSL-3", "METHOTREXATE"]
    assert summary["input_files"]["depmap_model"]["sha256"]
    assert summary["input_files"]["depmap_model"]["size_bytes"] > 0
    assert len(summary["input_files"]["gdsc"]) == 2
    assert summary["prism_primary_summary"]["n_measured_total"] == 3
    assert summary["prism_primary_summary"]["n_matched_to_model"] == 2
    assert "ACH-999999" in summary["prism_primary_summary"]["unmatched_ids"]

    for mod_key in ("lineage_fusion", "cross_dataset_drift", "curve_sanity", "cohort_overlap"):
        assert summary["modules"][mod_key]["stats"]["status"] == "ok"

    # Both GDSC2 and GDSC1 auto-detected distinctly (P2-7)
    overlap_df = pd.read_csv(out_dir / "qc_cohort_overlap.csv")
    cohorts = set(overlap_df["target_cohort"].dropna().astype(str)) | set(
        overlap_df["reference_cohort"].dropna().astype(str)
    )
    assert "GDSC2" in cohorts
    assert "GDSC1" in cohorts

    # Report check: Research Use Only, no raw Python dict dumps (P3-12)
    report_text = (out_dir / "qc_report.md").read_text(encoding="utf-8")
    assert "Research Use Only" in report_text
    assert "ACH-001275" in report_text
    assert "{'" not in report_text, "Raw Python dict dump found in qc_report.md"

    # Stale draft removed (P3-9) & fresh drafts emitted
    assert not stale_draft.exists(), "Stale forum draft was not cleaned up"
    draft_files = sorted((out_dir / "forum_drafts").glob("*.md"))
    assert len(draft_files) >= 2
    lineage_draft = (out_dir / "forum_drafts" / "depmap_lineage_fusion_mismatch_draft.md").read_text(
        encoding="utf-8"
    )
    assert "High-Severity Candidates" in lineage_draft
    assert "ACH-001275" in lineage_draft
    assert "unusual_fusion_context" in lineage_draft

    curve_draft = (out_dir / "forum_drafts" / "dose_response_inverted_curves_draft.md").read_text(
        encoding="utf-8"
    )
    assert "slope < 0" in curve_draft
    assert "slope == 0" in curve_draft
    assert "str_status" in curve_draft


def test_cli_partial_inputs_prism_only_emits_header_only_csvs(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_partial"

    rc = main(
        [
            "audit",
            "--prism-secondary",
            str(inputs["prism_secondary"]),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    for fname in (
        "qc_lineage_fusion_alerts.csv",
        "qc_cross_dataset_drift.csv",
        "qc_curve_anomalies.csv",
        "qc_cohort_overlap.csv",
    ):
        _assert_clean_csv(out_dir / fname)

    summary = json.loads(
        (out_dir / "qc_summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["modules"]["lineage_fusion"]["stats"]["status"] == "skipped"
    assert summary["modules"]["cross_dataset_drift"]["stats"]["status"] == "skipped"
    assert summary["modules"]["curve_sanity"]["stats"]["status"] == "ok"
    assert summary["modules"]["cohort_overlap"]["stats"]["status"] == "skipped"
    assert not (out_dir / "forum_drafts").exists()


def test_cli_single_screen_marks_overlap_skipped_single_screen(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_single_screen"
    rc = main(
        [
            "audit",
            "--depmap-model",
            str(inputs["model"]),
            "--prism-secondary",
            str(inputs["prism_secondary"]),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads(
        (out_dir / "qc_summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["modules"]["cohort_overlap"]["stats"]["status"] == "skipped_single_screen"


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--min-ffpm", "-0.1"],
        ["--min-r2", "1.5"],
        ["--max-auc", "0.0"],
        ["--min-dose-um", "-1.0"],
        ["--min-dose-um", "10.0", "--max-dose-um", "5.0"],
        ["--min-dose-um", "nan"],
    ],
)
def test_cli_rejects_invalid_thresholds(tmp_path: Path, bad_flags: list[str]) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    rc = main(
        [
            "audit",
            "--prism-secondary",
            str(inputs["prism_secondary"]),
            *bad_flags,
            "--out",
            str(tmp_path / "out_bad"),
        ]
    )
    assert rc != 0


def test_cli_gdsc_label_count_mismatch_returns_error(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    rc = main(
        [
            "audit",
            "--gdsc",
            str(inputs["gdsc2"]),
            "--gdsc",
            str(inputs["gdsc1"]),
            "--gdsc-label",
            "GDSC2",
            "--out",
            str(tmp_path / "out_label_err"),
        ]
    )
    assert rc != 0


def test_cli_missing_catalog_returns_error(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    rc = main(
        [
            "audit",
            "--depmap-model",
            str(inputs["model"]),
            "--depmap-fusions",
            str(inputs["fusions"]),
            "--catalog",
            str(tmp_path / "does_not_exist.yaml"),
            "--out",
            str(tmp_path / "out_err"),
        ]
    )
    assert rc != 0


def test_cli_no_inputs_returns_error(tmp_path: Path) -> None:
    rc = main(["audit", "--out", str(tmp_path / "out_empty")])
    assert rc != 0


def test_write_qc_outputs_sanitizes_nan_and_inf_and_cleans_headers(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_sanitize"
    bad_df = pd.DataFrame(
        [
            {
                "model_id": "ACH-001275",
                "alert_type": "lineage_mismatch",
                "ffpm": float("inf"),
                "score": float("-inf"),
                "note": "synthetic",
            }
        ]
    )
    bad_stats = {
        "status": "ok",
        "nan_metric": float("nan"),
        "inf_metric": np.inf,
        "neg_inf_metric": -np.inf,
        "nested": {"ok": np.int64(3), "bad": np.float64("inf")},
    }
    paths = write_qc_outputs(
        out_dir,
        lineage_df=bad_df,
        lineage_stats=bad_stats,
        drift_df=pd.DataFrame(),
        drift_stats={"status": "skipped"},
        curves_df=pd.DataFrame(),
        curves_stats={"status": "skipped"},
        overlap_df=pd.DataFrame(),
        overlap_stats={"status": "skipped"},
        emit_forum_drafts=False,
    )
    _assert_clean_csv(paths["lineage_csv"])
    _assert_clean_csv(paths["drift_csv"])
    _assert_clean_csv(paths["curves_csv"])
    _assert_clean_csv(paths["overlap_csv"])
    summary = json.loads(
        paths["summary_json"].read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    ls = summary["modules"]["lineage_fusion"]["stats"]
    assert ls["nan_metric"] is None
    assert ls["inf_metric"] is None
    assert ls["neg_inf_metric"] is None
    assert ls["nested"]["ok"] == 3
    assert ls["nested"]["bad"] is None
