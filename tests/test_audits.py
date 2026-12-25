"""Comprehensive synthetic & regression unit tests for hardened M-A, M-B, M-C, M-D."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cancer_screen_qc.audit_cross_dataset import run_cross_dataset_audit
from cancer_screen_qc.audit_curves import run_curve_sanity_audit
from cancer_screen_qc.audit_lineage_fusion import run_lineage_fusion_audit
from cancer_screen_qc.audit_overlap import run_cohort_overlap_audit


def _write_test_catalog(path: Path) -> Path:
    catalog = {
        "paralog_map": {
            "SSX2B": "SSX2",
            "SSX4B": "SSX4",
        },
        "fusion_groups": [
            {
                "id": "synovial_sarcoma_ss18_ssx",
                "fusions": ["SS18::SSX1", "SS18::SSX2", "SS18::SSX4"],
                "expected_lineages": ["Soft Tissue"],
                "expected_diseases": ["Synovial Sarcoma"],
                "check_expected_absent": True,
                "specificity": "high",
            },
            {
                "id": "ewing_sarcoma_ets",
                "left_genes": ["EWSR1", "FUS"],
                "right_genes": ["FLI1", "ERG", "FEV"],
                "expected_lineages": ["Bone", "Soft Tissue"],
                "expected_diseases": ["Ewing Sarcoma", "Primitive Neuroectodermal"],
                "excluded_lineages": ["CNS/Brain"],
                "check_expected_absent": True,
                "specificity": "high",
            },
            {
                "id": "cml_bcr_abl1",
                "fusions": ["BCR::ABL1"],
                "expected_lineages": ["Myeloid"],
                "expected_diseases": ["Chronic Myeloid Leukemia", "B-Lymphoblastic"],
                # check_expected_absent intentionally omitted -> must default to False (P3-10)
                "specificity": "high",
            },
            {
                "id": "lung_eml4_alk",
                "fusions": ["EML4::ALK"],
                "expected_lineages": ["Lung"],
                "expected_diseases": ["Non-Small Cell Lung Cancer", "Lung Adenocarcinoma"],
                "check_expected_absent": False,
                "specificity": "moderate",
            },
        ],
    }
    path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    return path


def _sample_model_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ModelID": "ACH-001275",
                "PatientID": "PT-WqcWC9",
                "CellLineName": "OSA 1777",
                "StrippedCellLineName": "OSA1777",
                "DepmapModelType": "OS",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Osteosarcoma",
                "OncotreeSubtype": "Osteosarcoma",
                "OncotreeCode": "OS",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_ZV94",
                "SangerModelID": "SIDM00001",
                "COSMICID": "1001",
                "PublicComments": "Misidentified line: Originally thought to be SYO1.",
            },
            {
                "ModelID": "ACH-000100",
                "PatientID": "PT-SYNS1",
                "CellLineName": "HS-SY-II",
                "StrippedCellLineName": "HSSYII",
                "DepmapModelType": "SYNS",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Synovial Sarcoma",
                "OncotreeSubtype": "Synovial Sarcoma",
                "OncotreeCode": "SYNS",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_8719",
                "SangerModelID": "SIDM00002",
                "COSMICID": "1002",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000101",
                "PatientID": "PT-SYNS2",
                "CellLineName": "FAKE-SYNS",
                "StrippedCellLineName": "FAKESYNS",
                "DepmapModelType": "SYNS",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Synovial Sarcoma",
                "OncotreeSubtype": "Synovial Sarcoma",
                "OncotreeCode": "SYNS",
                "PrimaryOrMetastasis": "Metastatic",
                "RRID": "CVCL_9999",
                "SangerModelID": "SIDM00003",
                "COSMICID": "1003",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000150",
                "PatientID": "PT-LIPO1",
                "CellLineName": "LIPO-1",
                "StrippedCellLineName": "LIPO1",
                "DepmapModelType": "LPS",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Liposarcoma",
                "OncotreeSubtype": "Well-Differentiated Liposarcoma",
                "OncotreeCode": "WDLS",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_1234",
                "SangerModelID": "SIDM00015",
                "COSMICID": "1015",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000180",
                "PatientID": "PT-PNET",
                "CellLineName": "CHLA-57",
                "StrippedCellLineName": "CHLA57",
                "DepmapModelType": "CNS",
                "OncotreeLineage": "CNS/Brain",
                "OncotreePrimaryDisease": "Embryonal Tumor",
                "OncotreeSubtype": "Primitive Neuroectodermal Tumor",
                "OncotreeCode": "PNET",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_M123",
                "SangerModelID": "",
                "COSMICID": "",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000200",
                "PatientID": "PT-EWS1",
                "CellLineName": "A-673",
                "StrippedCellLineName": "A673",
                "DepmapModelType": "ES",
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "OncotreeCode": "ES",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_0080",
                "SangerModelID": "SIDM00004",
                "COSMICID": "1004",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000201",
                "PatientID": "PT-EWS1",  # Sibling of ACH-000200
                "CellLineName": "A-673-SIB",
                "StrippedCellLineName": "A673SIB",
                "DepmapModelType": "ES",
                "OncotreeLineage": "Soft Tissue",  # Different lineage for cross-stratum test!
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Extraskeletal Ewing Sarcoma",
                "OncotreeCode": "ES",
                "PrimaryOrMetastasis": "Metastatic",
                "RRID": "CVCL_0081",
                "SangerModelID": "SIDM00005",
                "COSMICID": "1005",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000300",
                "PatientID": "PT-COAD1",
                "CellLineName": "C10",
                "StrippedCellLineName": "C10",
                "DepmapModelType": "COAD",
                "OncotreeLineage": "Bowel",
                "OncotreePrimaryDisease": "Colorectal Adenocarcinoma",
                "OncotreeSubtype": "Colon Adenocarcinoma",
                "OncotreeCode": "COAD",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_1543",
                "SangerModelID": "SIDM00006",
                "COSMICID": "1006",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000350",
                "PatientID": "PT-CML1",
                "CellLineName": "K-562",
                "StrippedCellLineName": "K562",
                "DepmapModelType": "CML",
                "OncotreeLineage": "Myeloid",
                "OncotreePrimaryDisease": "Myeloproliferative Neoplasms",
                "OncotreeSubtype": "Chronic Myeloid Leukemia, BCR-ABL1+",
                "OncotreeCode": "CML",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_0004",
                "SangerModelID": "SIDM00007",
                "COSMICID": "1007",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000500",
                "PatientID": "",  # Unresolved PatientID for P2-14
                "CellLineName": "CONTAM-X",
                "StrippedCellLineName": "CONTAMX",
                "DepmapModelType": "BRCA",
                "OncotreeLineage": "Breast",
                "OncotreePrimaryDisease": "Invasive Breast Carcinoma",
                "OncotreeSubtype": "IDC",
                "OncotreeCode": "IDC",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_DEAD",
                "SangerModelID": "",
                "COSMICID": "",
                "PublicComments": "",
            },
        ]
    )


def _assert_no_inf(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        assert not np.isinf(num_df.to_numpy()).any(), "Unexpected inf value in DataFrame"


# ---------------------------------------------------------------------------
# M-A: Lineage & Fusion Concordance Audit
# ---------------------------------------------------------------------------


def test_lineage_fusion_p1_p2_p3_regressions(tmp_path: Path) -> None:
    cat = _write_test_catalog(tmp_path / "canonical_fusions.yaml")
    model_df = _sample_model_df()
    fusion_df = pd.DataFrame(
        [
            # Cross-lineage high-specificity mismatch: ACH-001275 (Bone/Osteosarcoma + SS18::SSX2)
            {
                "ModelID": "ACH-001275",
                "FusionName": "SS18--SSX2",
                "FFPM": 8.7436,
                "JunctionReadCount": 290,
                "SpanningFragCount": 247,
            },
            # P1-4: Same-lineage disease mismatch: Soft Tissue / Liposarcoma + SS18::SSX2
            {
                "ModelID": "ACH-000150",
                "FusionName": "SS18--SSX2",
                "FFPM": 8.0,
            },
            # Concordant via paralog folding SSX2B -> SSX2
            {
                "ModelID": "ACH-000100",
                "FusionName": "SS18--SSX2B",
                "FFPM": 3.5,
            },
            # Profiled Synovial Sarcoma lacking SS18::SSX -> expected_fusion_absent
            {
                "ModelID": "ACH-000101",
                "FusionName": "GAPDH--ACTB",
                "FFPM": 0.5,
            },
            # P2-4: CNS/Brain PNET profiled -> must NOT trigger expected_fusion_absent
            {
                "ModelID": "ACH-000180",
                "FusionName": "GAPDH--ACTB",
                "FFPM": 0.5,
            },
            # P2-3: Moderate-specificity EML4::ALK in Bowel -> unusual_fusion_context (medium)
            {
                "ModelID": "ACH-000300",
                "FusionName": "EML4--ALK",
                "FFPM": 1.66,
            },
            # Concordant Ewing fusion
            {
                "ModelID": "ACH-000200",
                "FusionName": "EWSR1--FLI1",
                "FFPM": 4.2,
            },
        ]
    )

    alerts_df, stats = run_lineage_fusion_audit(
        model_df,
        fusion_df,
        cat,
        min_ffpm=0.2,
        cellosaurus_misid_rrids={"CVCL_ZV94", "CVCL_DEAD"},
    )
    _assert_no_inf(alerts_df)

    # High-specificity mismatches: ACH-001275 (cross-lineage) + ACH-000150 (same-lineage)
    mm = alerts_df[alerts_df["alert_type"] == "lineage_mismatch"].set_index("model_id")
    assert set(mm.index) == {"ACH-001275", "ACH-000150"}
    assert mm.loc["ACH-001275", "mismatch_scope"] == "cross_lineage_mismatch"
    assert mm.loc["ACH-001275", "severity"] == "high"
    assert bool(mm.loc["ACH-001275", "known_misidentified_rrid"]) is True
    assert mm.loc["ACH-000150", "mismatch_scope"] == "same_lineage_disease_mismatch"
    assert mm.loc["ACH-000150", "severity"] == "high"

    # P2-3: Moderate specificity -> unusual_fusion_context (medium)
    ufc = alerts_df[alerts_df["alert_type"] == "unusual_fusion_context"]
    assert len(ufc) == 1
    assert ufc.iloc[0]["model_id"] == "ACH-000300"
    assert ufc.iloc[0]["severity"] == "medium"

    # P2-4 & P2-5: CNS/Brain PNET excluded; wording clarified
    absent = alerts_df[alerts_df["alert_type"] == "expected_fusion_absent"]
    assert list(absent["model_id"]) == ["ACH-000101"]
    assert absent.iloc[0]["detection_status"] == "not_detected_in_filtered_calls"
    assert "not_detected_in_filtered_calls" in absent.iloc[0]["detail"]
    assert "ACH-000180" not in set(absent["model_id"])

    # Known misid without other alert
    misid_only = alerts_df[alerts_df["alert_type"] == "known_misidentified_rrid"]
    assert list(misid_only["model_id"]) == ["ACH-000500"]

    assert stats["n_lineage_mismatch"] == 2
    assert stats["n_unusual_fusion_context"] == 1
    assert stats["n_expected_fusion_absent"] == 1
    assert stats["n_models_without_fusion_records"] == len(model_df) - len(set(fusion_df["ModelID"]))


def test_lineage_fusion_malformed_catalog_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump({"fusion_groups": [{"id": "broken", "expected_lineages": ["Bone"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no valid fusion pairs"):
        run_lineage_fusion_audit(_sample_model_df(), pd.DataFrame(), bad)


def test_lineage_fusion_left_right_fallback(tmp_path: Path) -> None:
    cat = _write_test_catalog(tmp_path / "canonical_fusions.yaml")
    fusion_df = pd.DataFrame(
        [
            {
                "ModelID": "ACH-001275",
                "LeftGene": "SS18 (ENSG00000141380.13)",
                "RightGene": "SSX4B (ENSG00000234567.1)",
                "FFPM": 2.1,
            }
        ]
    )
    alerts_df, stats = run_lineage_fusion_audit(_sample_model_df(), fusion_df, cat)
    mm = alerts_df[alerts_df["alert_type"] == "lineage_mismatch"]
    assert len(mm) == 1
    assert mm.iloc[0]["canonical_fusion"] == "SS18::SSX4"
    assert bool(mm.iloc[0]["paralog_folded"]) is True
    assert stats["n_paralog_folded"] == 1


# ---------------------------------------------------------------------------
# M-B: Cross-Dataset Annotation Drift & Duplicate Model Audit
# ---------------------------------------------------------------------------


def test_cross_dataset_tcga_codes_unresolved_ambiguous_and_sample_type() -> None:
    model_df = _sample_model_df()
    gdsc_df = pd.DataFrame(
        [
            # P1-3: COREAD matches Colorectal Adenocarcinoma (NO drift!)
            {
                "ModelID": "ACH-000300",
                "map_method": "SangerModelID",
                "sanger_model_id": "SIDM00006",
                "cell_line_name": "C10",
                "source_disease": "COREAD",
                "source_sample_type": "Primary",
                "dataset": "GDSC2",
            },
            # P1-3: LCML matches Chronic Myeloid Leukemia (NO drift!)
            {
                "ModelID": "ACH-000350",
                "map_method": "SangerModelID",
                "sanger_model_id": "SIDM00007",
                "cell_line_name": "K-562",
                "source_disease": "LCML",
                "source_sample_type": "Primary",
                "dataset": "GDSC2",
            },
            # Real conflict (Osteosarcoma vs LUAD) + P2-8 sample type conflict
            {
                "ModelID": "ACH-001275",
                "map_method": "SangerModelID",
                "sanger_model_id": "SIDM00001",
                "cell_line_name": "OSA1777",
                "source_disease": "LUAD",
                "source_sample_type": "Metastatic",
                "dataset": "GDSC2",
            },
            # Unknown opaque code -> unresolved_code (low), NOT high annotation_drift!
            {
                "ModelID": "ACH-000100",
                "map_method": "SangerModelID",
                "sanger_model_id": "SIDM00002",
                "cell_line_name": "HS-SY-II",
                "source_disease": "XYZ99",
                "dataset": "GDSC1",
            },
            # P2-6: Ambiguous mapping surfaced as ambiguous_mapping
            {
                "ModelID": "",
                "map_method": "ambiguous_StrippedCellLineName",
                "ambiguous_candidates": "ACH-000001;ACH-000002",
                "sanger_model_id": "SIDM_AMB",
                "cell_line_name": "MS1",
                "source_disease": "SCLC",
                "dataset": "GDSC2",
            },
        ]
    )

    drift_df, stats = run_cross_dataset_audit(model_df, gdsc_df=gdsc_df)
    _assert_no_inf(drift_df)

    # COREAD and LCML must NOT appear in annotation_drift or unresolved_code
    assert "ACH-000300" not in set(
        drift_df[drift_df["alert_type"].isin({"annotation_drift", "unresolved_code"})]["model_id"]
    )
    assert "ACH-000350" not in set(
        drift_df[drift_df["alert_type"].isin({"annotation_drift", "unresolved_code"})]["model_id"]
    )

    # Real conflicts on ACH-001275 (tissue + sample type)
    drifts = drift_df[drift_df["alert_type"] == "annotation_drift"]
    assert set(zip(drifts["model_id"], drifts["field"])) == {
        ("ACH-001275", "source_disease"),
        ("ACH-001275", "source_sample_type"),
    }

    # Unknown code -> unresolved_code (low)
    unres = drift_df[drift_df["alert_type"] == "unresolved_code"]
    assert len(unres) == 1
    assert unres.iloc[0]["external_value"] == "XYZ99"
    assert unres.iloc[0]["severity"] == "low"

    # Ambiguous mapping surfaced cleanly
    ambig = drift_df[drift_df["alert_type"] == "ambiguous_mapping"]
    assert len(ambig) == 1
    assert ambig.iloc[0]["cluster_model_ids"] == "ACH-000001;ACH-000002"

    # Separate coverage entries for GDSC1 and GDSC2
    assert "GDSC1" in stats["mapping_coverage"]
    assert "GDSC2" in stats["mapping_coverage"]
    assert stats["n_patient_clusters"] == 1


# ---------------------------------------------------------------------------
# M-C: Dose-Response Curve Sanity Audit
# ---------------------------------------------------------------------------


def test_curve_sanity_p1_p2_regressions() -> None:
    prism_df = pd.DataFrame(
        [
            # Clean curve
            {
                "broad_id": "BRD-1",
                "depmap_id": "ACH-000100",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 0.1,
                "slope": 1.2,
                "r2": 0.92,
                "auc": 0.65,
                "ic50": 0.6,
                "name": "doxorubicin",
                "passed_str_profiling": True,
            },
            # Negative slope + positive finite IC50 + passed STR
            {
                "broad_id": "BRD-2",
                "depmap_id": "ACH-000879",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 1.5,
                "slope": -0.02,
                "r2": 0.5,
                "auc": 1.2,
                "ic50": 0.5,
                "name": "methotrexate",
                "passed_str_profiling": True,
            },
            # Negative slope + zero finite IC50 + passed STR
            {
                "broad_id": "BRD-3",
                "depmap_id": "ACH-000880",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 1.2,
                "slope": -0.5,
                "r2": 0.4,
                "auc": 1.1,
                "ic50": 0.0,
                "name": "methotrexate",
                "passed_str_profiling": True,
            },
        ]
    )
    # P1-2: GDSC row-wise min_conc/max_conc
    gdsc_df = pd.DataFrame(
        [
            # IC50=50 is > default 10.0, YET inside row-level [0.1, 100.0] -> CLEAN!
            {
                "sanger_model_id": "SIDM00001",
                "cell_line_name": "OSA1777",
                "drug_name": "high_dose_drug",
                "auc": 0.5,
                "ic50_uM": 50.0,
                "min_conc": 0.1,
                "max_conc": 100.0,
                "dataset": "GDSC2",
            },
            # IC50=0.05 is inside default [0.00061, 10], YET below row-level min_conc=0.1 -> FLAGGED!
            {
                "sanger_model_id": "SIDM00002",
                "cell_line_name": "HSSYII",
                "drug_name": "low_bound_drug",
                "auc": 0.5,
                "ic50_uM": 0.05,
                "min_conc": 0.1,
                "max_conc": 10.0,
                "dataset": "GDSC2",
            },
            # P2-12: All numeric measurements NaN -> missing_measurement (NOT counted as evaluated)
            {
                "sanger_model_id": "SIDM00003",
                "cell_line_name": "EMPTY",
                "drug_name": "empty_drug",
                "auc": np.nan,
                "ic50_uM": np.nan,
                "dataset": "GDSC2",
            },
        ]
    )
    # P1-1, P1-5, P1-6, P2-1: CTRP with normalized E_inf=0.5 (from 50%), raw CTD^2 AUC=8.5, EC50 only, zero slope, no STR col
    ctrp_df = pd.DataFrame(
        [
            {
                "cell_line_name": "CALU3",
                "drug_name": "neopeltolide",
                "auc": 8.5,
                "auc_scale": "raw_ctd2_unnormalized",
                "ic50_uM": np.nan,
                "ec50_uM": 0.5,
                "hill_slope": 0.0,
                "lower_limit": 0.5,  # normalized from E_inf=50%
                "lower_limit_scale": "percent_to_proportion",
                "dataset": "CTRPv2",
            }
        ]
    )

    anom_df, stats = run_curve_sanity_audit(
        prism_secondary_df=prism_df,
        gdsc_df=gdsc_df,
        ctrp_df=ctrp_df,
        min_r2=0.3,
        max_auc=1.5,
        min_dose_uM=0.00061,
        max_dose_uM=10.0,
    )
    _assert_no_inf(anom_df)

    # PRISM: 2 inverted, both STR passed, 1 positive IC50, 1 zero IC50
    ps = stats["datasets"]["PRISM_Secondary"]["flag_counts"]
    assert ps["negative_slope"] == 2
    assert ps["zero_slope"] == 0
    assert ps["inverted_with_finite_ic50_passed_str"] == 2
    assert ps["inverted_with_positive_ic50_passed_str"] == 1
    assert ps["inverted_with_zero_ic50_passed_str"] == 1

    # GDSC2: row-wise range keeps high_dose_drug clean, flags low_bound_drug below min_conc
    gd = anom_df[anom_df["dataset"] == "GDSC2"]
    assert len(gd) == 1
    assert gd.iloc[0]["drug_name"] == "low_bound_drug"
    assert bool(gd.iloc[0]["flag_ic50_below_min_conc"]) is True
    assert gd.iloc[0]["dose_range_source"] == "row_measured"
    assert stats["datasets"]["GDSC2"]["n_missing_measurement"] == 1

    # CTRP: E_inf=0.5 NOT extreme asymptote; raw AUC=8.5 skipped; zero slope separate; STR not_available != passed!
    ct = anom_df[anom_df["dataset"] == "CTRPv2"].iloc[0]
    assert bool(ct["flag_extreme_asymptote"]) is False
    assert bool(ct["flag_auc_out_of_range"]) is False
    assert bool(ct["flag_zero_slope"]) is True
    assert bool(ct["flag_negative_slope"]) is False
    assert ct["str_status"] == "not_available"
    assert stats["datasets"]["CTRPv2"]["flag_counts"]["inverted_with_finite_ic50_passed_str"] == 0
    assert stats["datasets"]["CTRPv2"]["n_auc_range_skipped_unnormalized"] == 1
    assert stats["datasets"]["CTRPv2"]["scale_normalization"]["lower_limit_scale"] == [
        "percent_to_proportion"
    ]

    # P2-17: Recommended rules have dataset-aware metadata
    for rule in stats["recommended_filter_rules"]:
        assert "applicable_datasets" in rule
        assert "required_columns" in rule
        assert "n_evaluable" in rule
        assert "missing_column_policy" in rule


# ---------------------------------------------------------------------------
# M-D: Cohort Overlap & Data Leakage Audit
# ---------------------------------------------------------------------------


def test_cohort_overlap_p2_regressions() -> None:
    model_df = _sample_model_df()
    # Cross-stratum sibling: ACH-000200 (Bone / Ewing) in Primary, ACH-000201 (Soft Tissue / Ewing) in Secondary
    prism_primary_summary = {
        "measured_ids": {"ACH-000200", "ACH-000100", "ACH-999999"},  # 1 unmatched ID
        "n_measured_total": 3,
    }
    prism_secondary_df = pd.DataFrame(
        [
            {"depmap_id": "ACH-000201", "name": "olaparib", "auc": 0.5},
            {"depmap_id": "ACH-000100", "name": "olaparib", "auc": 0.6},
            {"depmap_id": "ACH-000500", "name": "olaparib", "auc": 0.7},  # unresolved PatientID
            {"depmap_id": "ACH-000300", "name": "olaparib", "auc": np.nan},  # excluded
        ]
    )
    # Missing `auc` column -> must be skipped with status="missing_auc_column" (P2-12)
    bad_gdsc_df = pd.DataFrame(
        [{"sanger_model_id": "SIDM00001", "cell_line_name": "OSA1777", "drug_name": "olaparib"}]
    )

    overlap_df, stats = run_cohort_overlap_audit(
        model_df,
        prism_primary_summary=prism_primary_summary,
        prism_secondary_df=prism_secondary_df,
        gdsc_df=bad_gdsc_df,
        target_drugs=["olaparib"],
    )
    _assert_no_inf(overlap_df)

    # P2-11: Primary tracks measured_any_finite (3) vs matched_to_model (2)
    p_meta = stats["cohort_sizes"]["PRISM_Primary"]
    assert p_meta["n_models_measured_any_finite"] == 3
    assert p_meta["n_models_matched_to_model"] == 2
    assert p_meta["n_unmapped_external_models"] == 1

    # P2-12: Missing `auc` column skipped cleanly
    assert stats["skipped_cohorts"]["GDSC"] == "missing_auc_column"

    # P2-9: Cross-stratum sibling detected on disease row!
    st_ews = overlap_df[
        (overlap_df["scope"] == "disease")
        & (overlap_df["target_cohort"] == "PRISM_Secondary")
        & (overlap_df["reference_cohort"] == "PRISM_Primary")
        & (overlap_df["lineage"] == "Soft Tissue")
        & (overlap_df["disease"] == "Ewing Sarcoma")
    ].iloc[0]
    assert int(st_ews["n_overlap_patient_stratum"]) == 0
    assert int(st_ews["n_overlap_patient_global"]) == 1
    assert int(st_ews["n_cross_stratum_sibling_overlap"]) == 1
    # P2-13: n_total=1 < 5 -> small_sample_flag=True, high_leakage=False
    assert bool(st_ews["small_sample_flag"]) is True
    assert bool(st_ews["high_leakage"]) is False

    # P2-10: subtype scope exists
    assert "subtype" in set(overlap_df["scope"])

    # P2-14: pan-cancer row reports non-overlap models/patients & unresolved PatientIDs
    pc = overlap_df[
        (overlap_df["scope"] == "pan_cancer")
        & (overlap_df["target_cohort"] == "PRISM_Secondary")
        & (overlap_df["reference_cohort"] == "PRISM_Primary")
    ].iloc[0]
    assert int(pc["n_total"]) == 3
    assert int(pc["n_nonoverlap_models"]) == 1
    assert int(pc["n_unresolved_patient_ids"]) == 1
    assert int(pc["n_nonoverlap_patients"]) == 0
    assert bool(pc["small_sample_flag"]) is True


def test_cohort_overlap_drug_scope_no_false_sibling_inflation() -> None:
    """P2-1: Multi-drug screen with zero shared PatientID siblings must report 0 sibling-only overlap."""
    model_df = pd.DataFrame(
        [
            {
                "ModelID": f"ACH-10000{i}",
                "PatientID": f"PT-UNIQ-{i}",
                "OncotreeLineage": "Lung",
                "OncotreePrimaryDisease": "NSCLC",
                "OncotreeSubtype": "LUAD",
            }
            for i in range(6)
        ]
    )
    # Target drug CHIR-99021 tested on 5 distinct patients (0..4)
    gdsc1_df = pd.DataFrame(
        [
            {"ModelID": f"ACH-10000{i}", "drug_name": "CHIR-99021", "auc": 0.5, "dataset": "GDSC1"}
            for i in range(5)
        ]
    )
    # Reference GDSC2 tests CHIR-99021 on only ACH-100000 (1/5 = 20% same-drug),
    # while testing OTHER_DRUG on all 5 patients (5/5 = 100% any-drug screen).
    gdsc2_df = pd.DataFrame(
        [{"ModelID": "ACH-100000", "drug_name": "CHIR-99021", "auc": 0.5, "dataset": "GDSC2"}]
        + [
            {"ModelID": f"ACH-10000{i}", "drug_name": "OTHER_DRUG", "auc": 0.6, "dataset": "GDSC2"}
            for i in range(5)
        ]
    )
    combined = pd.concat([gdsc1_df, gdsc2_df], ignore_index=True)

    overlap_df, _ = run_cohort_overlap_audit(model_df, gdsc_df=combined)
    _assert_no_inf(overlap_df)

    row = overlap_df[
        (overlap_df["scope"] == "drug")
        & (overlap_df["target_cohort"] == "GDSC1")
        & (overlap_df["reference_cohort"] == "GDSC2")
        & (overlap_df["drug"] == "CHIR-99021")
    ].iloc[0]
    assert int(row["n_total"]) == 5
    assert int(row["n_overlap_model_id"]) == 1
    assert int(row["n_overlap_model_id_global"]) == 5
    assert int(row["n_sibling_only_stratum"]) == 0
    assert int(row["n_sibling_only_global"]) == 0
    assert int(row["n_sibling_only_overlap"]) == 0
    assert math.isclose(float(row["overlap_rate_stratum"]), 0.2)
    assert math.isclose(float(row["overlap_rate_global"]), 1.0)
    assert math.isclose(float(row["overlap_rate"]), 0.2)
    assert bool(row["high_leakage_same_drug"]) is False
    assert bool(row["high_leakage"]) is False
    assert bool(row["high_leakage_any_drug_screen"]) is True


def test_outlier_invariant_loader_to_curve_audit(tmp_path: Path) -> None:
    """P2-2: Outlier values in flat CTRP CSV must not flip auc_scale or lower_limit_scale."""
    from cancer_screen_qc.loaders import load_ctrp_table

    p_single = tmp_path / "ctrp_single.csv"
    pd.DataFrame(
        [
            {"ccl_name": "L1", "cpd_name": "D1", "auc": 1.7, "lower_limit": 0.5, "ic50_uM": 1.0}
        ]
    ).to_csv(p_single, index=False)

    p_outlier = tmp_path / "ctrp_outlier.csv"
    pd.DataFrame(
        [
            {"ccl_name": "L1", "cpd_name": "D1", "auc": 1.7, "lower_limit": 0.5, "ic50_uM": 1.0},
            {"ccl_name": "L2", "cpd_name": "D1", "auc": 3.0, "lower_limit": 3.0, "ic50_uM": 1.0},
        ]
    ).to_csv(p_outlier, index=False)

    df_single = load_ctrp_table(p_single)
    anom_s, stats_s = run_curve_sanity_audit(ctrp_df=df_single)
    assert len(anom_s) == 1
    assert bool(anom_s.iloc[0]["flag_auc_out_of_range"]) is True
    assert bool(anom_s.iloc[0]["flag_extreme_asymptote"]) is False
    assert stats_s["datasets"]["CTRPv2"]["scale_normalization"]["auc_scale"] == ["normalized_0_1"]

    df_outlier = load_ctrp_table(p_outlier)
    anom_o, stats_o = run_curve_sanity_audit(ctrp_df=df_outlier)
    assert len(anom_o) == 2
    assert int(anom_o["flag_auc_out_of_range"].sum()) == 2
    assert int(anom_o["flag_extreme_asymptote"].sum()) == 1
    l2 = anom_o[anom_o["cell_line_name"] == "L2"].iloc[0]
    assert math.isclose(float(l2["lower_limit"]), 3.0)
    assert stats_o["datasets"]["CTRPv2"]["scale_normalization"]["lower_limit_scale"] == [
        "proportion"
    ]


def test_curve_sanity_bounded_flagged_rate_with_unmeasured_str_fail() -> None:
    """P2-3: flagged_rate_evaluated and flagged_rate must stay strictly in [0.0, 1.0]."""
    prism_df = pd.DataFrame(
        [
            {
                "broad_id": "BRD-1",
                "depmap_id": "ACH-000100",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 0.1,
                "slope": 1.0,
                "r2": 0.9,
                "auc": 0.5,
                "ic50": 1.0,
                "name": "drug_a",
                "passed_str_profiling": False,  # evaluated + flagged
            },
            {
                "broad_id": "BRD-2",
                "depmap_id": "ACH-000101",
                "screen_id": "HTS002",
                "upper_limit": np.nan,
                "lower_limit": np.nan,
                "slope": np.nan,
                "r2": np.nan,
                "auc": np.nan,
                "ic50": np.nan,
                "name": "drug_b",
                "passed_str_profiling": False,  # missing_measurement + flagged
            },
        ]
    )
    anom_df, stats = run_curve_sanity_audit(prism_secondary_df=prism_df)
    assert len(anom_df) == 2
    ps = stats["datasets"]["PRISM_Secondary"]
    assert ps["n_total_curves"] == 2
    assert ps["n_evaluated"] == 1
    assert ps["n_flagged_curves"] == 2
    assert ps["n_flagged_evaluated"] == 1
    assert math.isclose(ps["flagged_rate_evaluated"], 1.0)
    assert math.isclose(ps["flagged_rate"], 1.0)
    assert math.isclose(ps["flagged_rate_of_total"], 1.0)
    assert 0.0 <= stats["flagged_rate"] <= 1.0
    assert 0.0 <= stats["flagged_rate_evaluated"] <= 1.0
    assert 0.0 <= stats["flagged_rate_of_total"] <= 1.0
