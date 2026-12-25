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
                "name": "METHOTREXATE",
                "broad_id": "BRD-K0001",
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
                "ic50": 0.5,
                "slope": 1.3,
                "r2": 0.92,
                "lower_limit": 0.0,
                "upper_limit": 1.0,
                "passed_str_profiling": True,
                "screen_id": "HTS002",
            },
        ]
    ).to_csv(prism_secondary_path, index=False)

    gdsc_path = tmp_path / "gdsc.csv"
    pd.DataFrame(
        [
            {
                "SANGER_MODEL_ID": "SIDM00002",
                "COSMIC_ID": 1002,
                "CELL_LINE_NAME": "TC71",
                "DRUG_NAME": "Methotrexate",
                "AUC": 0.55,
                "LN_IC50": math.log(0.2),
                "TCGA_DESC": "MB",
            },
            {
                "SANGER_MODEL_ID": "SIDM00005",
                "COSMIC_ID": 1005,
                "CELL_LINE_NAME": "SK-N-MC",
                "DRUG_NAME": "Methotrexate",
                "AUC": 0.68,
                "LN_IC50": math.log(0.8),
                "TCGA_DESC": "EWS",
            },
        ]
    ).to_csv(gdsc_path, index=False)

    ctrp_path = tmp_path / "ctrp.csv"
    pd.DataFrame(
        [
            {
                "ccl_name": "TC71",
                "cpd_name": "methotrexate",
                "area_under_curve": 0.52,
                "apparent_ec50_umol": 0.3,
            },
            {
                "ccl_name": "TC71-SIB",
                "cpd_name": "methotrexate",
                "area_under_curve": 0.49,
                "apparent_ec50_umol": 0.4,
            },
        ]
    ).to_csv(ctrp_path, index=False)

    return {
        "model": model_path,
        "fusions": fusions_path,
        "prism_primary": prism_primary_path,
        "prism_secondary": prism_secondary_path,
        "gdsc": gdsc_path,
        "ctrp": ctrp_path,
    }


def _assert_clean_csv(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    tokens = {tok.strip().lower() for line in text.splitlines()[1:] for tok in line.split(",")}
    assert "inf" not in tokens, f"Found inf in {path}"
    assert "-inf" not in tokens, f"Found -inf in {path}"
    assert "+inf" not in tokens, f"Found +inf in {path}"
    assert "infinity" not in tokens, f"Found infinity in {path}"


def test_cli_full_e2e_with_forum_drafts(tmp_path: Path) -> None:
    inputs = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_full"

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
            str(inputs["gdsc"]),
            "--ctrp",
            str(inputs["ctrp"]),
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
        assert fpath.exists(), f"Missing output file: {fname}"
        assert fpath.stat().st_size > 0, f"Empty output file: {fname}"

    for fname in expected_files[:4]:
        _assert_clean_csv(out_dir / fname)

    summary_raw = (out_dir / "qc_summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_raw, parse_constant=_reject_json_constant)
    assert summary["tool"] == "cancer-screen-qc"
    for mod_key in ("lineage_fusion", "cross_dataset_drift", "curve_sanity", "cohort_overlap"):
        assert summary["modules"][mod_key]["stats"]["status"] == "ok"

    report_text = (out_dir / "qc_report.md").read_text(encoding="utf-8")
    assert "Research Use Only" in report_text
    assert "ACH-001275" in report_text

    drafts_dir = out_dir / "forum_drafts"
    assert drafts_dir.is_dir()
    draft_files = sorted(drafts_dir.glob("*.md"))
    assert len(draft_files) >= 2, f"Expected forum drafts for lineage + curves, got {draft_files}"
    combined_drafts = "\n".join(p.read_text(encoding="utf-8") for p in draft_files)
    assert "ACH-001275" in combined_drafts
    assert "slope <= 0" in combined_drafts


def test_cli_partial_inputs_prism_only(tmp_path: Path) -> None:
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

    summary = json.loads(
        (out_dir / "qc_summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["modules"]["lineage_fusion"]["stats"]["status"] == "skipped"
    assert summary["modules"]["cross_dataset_drift"]["stats"]["status"] == "skipped"
    assert summary["modules"]["curve_sanity"]["stats"]["status"] == "ok"
    assert summary["modules"]["cohort_overlap"]["stats"]["status"] == "skipped"
    assert summary["modules"]["curve_sanity"]["row_count"] >= 1
    assert not (out_dir / "forum_drafts").exists()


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


def test_write_qc_outputs_sanitizes_nan_and_inf(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_sanitize"
    bad_df = pd.DataFrame(
        [
            {
                "ModelID": "ACH-001275",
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
