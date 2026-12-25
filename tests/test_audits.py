"""Comprehensive synthetic unit tests for M-A, M-B, M-C, and M-D audit modules."""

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
                "name": "synovial_sarcoma_ss18_ssx",
                "left_genes": ["SS18"],
                "right_genes": ["SSX1", "SSX2", "SSX4"],
                "expected_lineages": ["Soft Tissue"],
                "expected_diseases": ["Synovial Sarcoma"],
                "expected_codes": ["SYNS"],
            },
            {
                "name": "ewing_sarcoma_ets",
                "left_genes": ["EWSR1", "FUS"],
                "right_genes": ["FLI1", "ERG", "FEV"],
                "expected_lineages": ["Bone", "Soft Tissue"],
                "expected_diseases": ["Ewing Sarcoma"],
                "expected_codes": ["ES"],
            },
            {
                "name": "cml_bcr_abl1",
                "fusions": ["BCR::ABL1"],
                "expected_lineages": ["Myeloid"],
                "expected_diseases": ["Chronic Myeloid Leukemia", "B-Lymphoblastic"],
                "expected_codes": ["CML"],
            },
            {
                "name": "lung_eml4_alk",
                "fusions": ["EML4::ALK"],
                "expected_lineages": ["Lung"],
                "expected_diseases": [],
                "check_expected_absent": False,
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
                "OncotreeLineage": "Bone",
                "OncotreePrimaryDisease": "Ewing Sarcoma",
                "OncotreeSubtype": "Ewing Sarcoma",
                "OncotreeCode": "ES",
                "PrimaryOrMetastasis": "Metastatic",
                "RRID": "CVCL_0081",
                "SangerModelID": "SIDM00005",
                "COSMICID": "1005",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000300",
                "PatientID": "PT-LUNG1",
                "CellLineName": "NCI-H2228",
                "StrippedCellLineName": "NCIH2228",
                "DepmapModelType": "LUAD",
                "OncotreeLineage": "Lung",
                "OncotreePrimaryDisease": "Non-Small Cell Lung Cancer",
                "OncotreeSubtype": "Lung Adenocarcinoma",
                "OncotreeCode": "LUAD",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_1543",
                "SangerModelID": "SIDM00006",
                "COSMICID": "1006",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000400",
                "PatientID": "PT-UNPROF",
                "CellLineName": "UNPROF-SYNS",
                "StrippedCellLineName": "UNPROFSYNS",
                "DepmapModelType": "SYNS",
                "OncotreeLineage": "Soft Tissue",
                "OncotreePrimaryDisease": "Synovial Sarcoma",
                "OncotreeSubtype": "Synovial Sarcoma",
                "OncotreeCode": "SYNS",
                "PrimaryOrMetastasis": "Primary",
                "RRID": "CVCL_8888",
                "SangerModelID": "",
                "COSMICID": "",
                "PublicComments": "",
            },
            {
                "ModelID": "ACH-000500",
                "PatientID": "PT-MISID-ONLY",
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


def test_lineage_fusion_detects_mismatch_paralog_absent_and_misid(tmp_path: Path) -> None:
    cat = _write_test_catalog(tmp_path / "canonical_fusions.yaml")
    model_df = _sample_model_df()
    fusion_df = pd.DataFrame(
        [
            # Classic mismatch: ACH-001275 Osteosarcoma with SS18--SSX2
            {
                "ModelID": "ACH-001275",
                "FusionName": "SS18--SSX2",
                "LeftGene": "SS18 (ENSG00000141380.13)",
                "RightGene": "SSX2 (ENSG00000241476.8)",
                "FFPM": 8.7436,
                "JunctionReadCount": 290,
                "SpanningFragCount": 247,
            },
            # Concordant via paralog folding SSX2B -> SSX2
            {
                "ModelID": "ACH-000100",
                "FusionName": "SS18--SSX2B",
                "LeftGene": "SS18",
                "RightGene": "SSX2B",
                "FFPM": 3.5,
                "JunctionReadCount": 50,
                "SpanningFragCount": 20,
            },
            # Profiled Synovial Sarcoma lacking SS18::SSX -> expected_fusion_absent
            {
                "ModelID": "ACH-000101",
                "FusionName": "GAPDH--ACTB",
                "LeftGene": "GAPDH",
                "RightGene": "ACTB",
                "FFPM": 0.5,
                "JunctionReadCount": 5,
                "SpanningFragCount": 2,
            },
            # Low FFPM fusion ignored when min_ffpm=0.2
            {
                "ModelID": "ACH-000300",
                "FusionName": "BCR--ABL1",
                "LeftGene": "BCR",
                "RightGene": "ABL1",
                "FFPM": 0.05,
                "JunctionReadCount": 1,
                "SpanningFragCount": 1,
            },
            # Concordant Ewing fusion
            {
                "ModelID": "ACH-000200",
                "FusionName": "EWSR1--FLI1",
                "LeftGene": "EWSR1",
                "RightGene": "FLI1",
                "FFPM": 4.2,
                "JunctionReadCount": 80,
                "SpanningFragCount": 40,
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

    # ACH-001275 mismatch detected and flagged with known_misidentified_rrid=True
    mm = alerts_df[alerts_df["alert_type"] == "lineage_mismatch"]
    assert len(mm) == 1
    row = mm.iloc[0]
    assert row["model_id"] == "ACH-001275"
    assert row["canonical_fusion"] == "SS18::SSX2"
    assert row["observed_disease"] == "Osteosarcoma"
    assert bool(row["known_misidentified_rrid"]) is True
    assert bool(row["public_comment_flag"]) is True
    assert math.isclose(row["ffpm"], 8.7436, rel_tol=1e-4)

    # Paralog folding worked so ACH-000100 is concordant (not flagged absent)
    absent = alerts_df[alerts_df["alert_type"] == "expected_fusion_absent"]
    assert list(absent["model_id"]) == ["ACH-000101"]
    # Unprofiled ACH-000400 is NOT flagged as absent
    assert "ACH-000400" not in set(absent["model_id"])

    # ACH-000500 has known misidentified RRID without fusion mismatch
    misid_only = alerts_df[alerts_df["alert_type"] == "known_misidentified_rrid"]
    assert list(misid_only["model_id"]) == ["ACH-000500"]

    assert stats["n_lineage_mismatch"] == 1
    assert stats["n_expected_fusion_absent"] == 1
    assert stats["n_known_misidentified_rrid"] == 2
    assert stats["n_paralog_folded"] >= 1


def test_lineage_fusion_works_with_left_right_gene_fallback(tmp_path: Path) -> None:
    cat = _write_test_catalog(tmp_path / "canonical_fusions.yaml")
    model_df = _sample_model_df()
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
    alerts_df, stats = run_lineage_fusion_audit(model_df, fusion_df, cat)
    mm = alerts_df[alerts_df["alert_type"] == "lineage_mismatch"]
    assert len(mm) == 1
    assert mm.iloc[0]["canonical_fusion"] == "SS18::SSX4"
    assert bool(mm.iloc[0]["paralog_folded"]) is True
    assert stats["n_paralog_folded"] == 1


# ---------------------------------------------------------------------------
# M-B: Cross-Dataset Annotation Drift & Duplicate Model Audit
# ---------------------------------------------------------------------------


def test_cross_dataset_drift_and_patient_clusters() -> None:
    model_df = _sample_model_df()
    gdsc_df = pd.DataFrame(
        [
            # Tissue conflict: DepMap says Bone/Osteosarcoma, GDSC says Lung
            {
                "sanger_model_id": "SIDM00001",
                "cosmic_id": "1001",
                "cell_line_name": "OSA1777",
                "tissue": "Lung",
                "primary_or_metastasis": "Metastatic",
                "drug_name": "cisplatin",
                "auc": 0.5,
                "ic50_uM": 1.2,
                "dataset": "GDSC2",
            },
            # Concordant synonym: DepMap LUAD / Lung vs GDSC NSCLC
            {
                "sanger_model_id": "SIDM00006",
                "cosmic_id": "1006",
                "cell_line_name": "NCI-H2228",
                "tissue": "NSCLC",
                "primary_or_metastasis": "Primary",
                "drug_name": "cisplatin",
                "auc": 0.6,
                "ic50_uM": 2.0,
                "dataset": "GDSC2",
            },
            # Unmapped cell line
            {
                "sanger_model_id": "SIDM99999",
                "cosmic_id": "99999",
                "cell_line_name": "NO-MATCH-LINE",
                "tissue": "Breast",
                "drug_name": "cisplatin",
                "auc": 0.4,
                "ic50_uM": 0.5,
                "dataset": "GDSC2",
            },
        ]
    )
    ctrp_df = pd.DataFrame(
        [
            # Mapped by name; concordant bone/ewing
            {
                "cell_line_name": "A-673",
                "ccle_primary_site": "bone",
                "drug_name": "olaparib",
                "auc": 0.7,
                "ic50_uM": 1.5,
                "dataset": "CTRPv2",
            },
            # Mapped by name; conflicting tissue
            {
                "cell_line_name": "HS-SY-II",
                "ccle_primary_site": "colon",
                "drug_name": "olaparib",
                "auc": 0.8,
                "ic50_uM": 3.0,
                "dataset": "CTRPv2",
            },
        ]
    )

    drift_df, stats = run_cross_dataset_audit(
        model_df, gdsc_df=gdsc_df, ctrp_df=ctrp_df
    )
    _assert_no_inf(drift_df)

    # PatientID cluster: PT-EWS1 (ACH-000200 & ACH-000201)
    clusters = drift_df[drift_df["alert_type"] == "patient_duplicate_cluster"]
    assert len(clusters) == 1
    assert clusters.iloc[0]["patient_id"] == "PT-EWS1"
    assert clusters.iloc[0]["n_models_in_cluster"] == 2

    # Drift detected for GDSC2 ACH-001275 (tissue + primary_or_metastasis) and CTRPv2 ACH-000100
    drifts = drift_df[drift_df["alert_type"] == "annotation_drift"]
    drift_pairs = set(zip(drifts["dataset"], drifts["model_id"], drifts["field"]))
    assert ("GDSC2", "ACH-001275", "tissue") in drift_pairs
    assert ("GDSC2", "ACH-001275", "primary_or_metastasis") in drift_pairs
    assert ("CTRPv2", "ACH-000100", "ccle_primary_site") in drift_pairs
    # Synonym match LUAD vs NSCLC must NOT be flagged
    assert not any(m == "ACH-000300" for _, m, _ in drift_pairs)

    # Unmapped model recorded
    unmapped = drift_df[drift_df["alert_type"] == "unmapped_model"]
    assert len(unmapped) == 1
    assert unmapped.iloc[0]["cell_line_name"] == "NO-MATCH-LINE"

    assert stats["n_patient_clusters"] == 1
    assert stats["mapping_coverage"]["GDSC2"]["n_mapped_models"] == 2
    assert stats["mapping_coverage"]["GDSC2"]["n_unmapped_models"] == 1
    assert stats["mapping_coverage"]["CTRPv2"]["n_mapped_models"] == 2


# ---------------------------------------------------------------------------
# M-C: Dose-Response Curve Sanity Audit
# ---------------------------------------------------------------------------


def test_curve_sanity_flags_and_no_inf() -> None:
    prism_df = pd.DataFrame(
        [
            # Clean curve
            {
                "broad_id": "BRD-1",
                "depmap_id": "ACH-000100",
                "ccle_name": "HSSYII_SOFT_TISSUE",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 0.1,
                "slope": 1.2,
                "r2": 0.92,
                "auc": 0.65,
                "ec50": 0.5,
                "ic50": 0.6,
                "name": "doxorubicin",
                "passed_str_profiling": True,
            },
            # Inverted slope + extreme asymptote + low R2 + AUC > 1.5
            {
                "broad_id": "BRD-2",
                "depmap_id": "ACH-000879",
                "ccle_name": "MFE296_ENDOMETRIUM",
                "screen_id": "HTS002",
                "upper_limit": 1.0,
                "lower_limit": 2.12,
                "slope": -0.02,
                "r2": -0.03,
                "auc": 1.68,
                "ec50": 8e6,
                "ic50": 50.0,
                "name": "methotrexate",
                "passed_str_profiling": "TRUE",
            },
            # Failed STR + negative AUC + inf IC50
            {
                "broad_id": "BRD-3",
                "depmap_id": "ACH-000999",
                "ccle_name": "BAD_LINE",
                "screen_id": "MTS006",
                "upper_limit": 1.0,
                "lower_limit": 0.0,
                "slope": 0.8,
                "r2": 0.7,
                "auc": -0.1,
                "ec50": 1.0,
                "ic50": float("inf"),
                "name": "cisplatin",
                "passed_str_profiling": "FALSE",
            },
        ]
    )
    gdsc_df = pd.DataFrame(
        [
            {
                "sanger_model_id": "SIDM00001",
                "cell_line_name": "OSA1777",
                "drug_name": "cisplatin",
                "auc": 0.5,
                "ic50_uM": 0.00001,  # below min_dose_uM
                "dataset": "GDSC2",
            }
        ]
    )

    anom_df, stats = run_curve_sanity_audit(
        prism_secondary_df=prism_df,
        gdsc_df=gdsc_df,
        min_r2=0.3,
        max_auc=1.5,
        min_dose_uM=0.00061,
        max_dose_uM=10.0,
    )
    _assert_no_inf(anom_df)

    # 2 flagged in PRISM + 1 flagged in GDSC2 = 3 total
    assert len(anom_df) == 3
    assert stats["n_total_curves"] == 4
    assert stats["n_flagged_curves"] == 3
    assert stats["n_inverted_slope"] == 1
    assert stats["n_inverted_with_finite_ic50"] == 1
    assert stats["n_inverted_with_finite_ic50_passed_str"] == 1

    mtx = anom_df[anom_df["drug_name"] == "methotrexate"].iloc[0]
    assert bool(mtx["flag_inverted_slope"]) is True
    assert bool(mtx["flag_inverted_with_finite_ic50"]) is True
    assert bool(mtx["flag_extreme_asymptote"]) is True
    assert bool(mtx["flag_low_r2"]) is True
    assert bool(mtx["flag_ic50_out_of_range"]) is True
    assert bool(mtx["flag_auc_out_of_range"]) is True

    bad = anom_df[anom_df["broad_id"] == "BRD-3"].iloc[0]
    assert bool(bad["flag_failed_str"]) is True
    assert bool(bad["flag_auc_out_of_range"]) is True
    assert bool(bad["flag_nonfinite_param"]) is True
    assert math.isnan(bad["ic50_uM"])

    assert len(stats["recommended_filter_rules"]) >= 5
    assert len(stats["per_screen"]) == 2
    assert stats["top_inverted_drugs"][0]["drug_name"] == "methotrexate"


# ---------------------------------------------------------------------------
# M-D: Cohort Overlap & Data Leakage Audit
# ---------------------------------------------------------------------------


def test_cohort_overlap_effective_auc_and_patient_aware() -> None:
    model_df = _sample_model_df()
    prism_primary_ids = {"ACH-000200", "ACH-000100"}
    prism_secondary_df = pd.DataFrame(
        [
            # ACH-000201 is a biological sibling of ACH-000200 (same PatientID PT-EWS1)
            {"depmap_id": "ACH-000201", "name": "olaparib", "auc": 0.5},
            {"depmap_id": "ACH-000100", "name": "olaparib", "auc": 0.6},
            # NaN and inf AUC must be EXCLUDED from effective overlap counts
            {"depmap_id": "ACH-000300", "name": "olaparib", "auc": np.nan},
            {"depmap_id": "ACH-000500", "name": "olaparib", "auc": np.inf},
        ]
    )
    gdsc_df = pd.DataFrame(
        [
            {"sanger_model_id": "SIDM00004", "cell_line_name": "A-673", "drug_name": "Olaparib", "auc": 0.55, "dataset": "GDSC2"},
            {"sanger_model_id": "SIDM00001", "cell_line_name": "OSA1777", "drug_name": "Olaparib", "auc": 0.45, "dataset": "GDSC2"},
            {"sanger_model_id": "SIDM00006", "cell_line_name": "NCI-H2228", "drug_name": "Cisplatin", "auc": 0.70, "dataset": "GDSC2"},
        ]
    )

    overlap_df, stats = run_cohort_overlap_audit(
        model_df,
        prism_primary_ids=prism_primary_ids,
        prism_secondary_df=prism_secondary_df,
        gdsc_df=gdsc_df,
        target_drugs=["olaparib"],
    )
    _assert_no_inf(overlap_df)

    # Effective PRISM Secondary count excludes NaN (ACH-000300) and inf (ACH-000500)
    assert stats["cohort_sizes"]["PRISM_Secondary"]["n_models_effective_auc"] == 2

    # Ewing Sarcoma in PRISM_Secondary vs PRISM_Primary:
    # ModelID overlap = 0 (ACH-000201 != ACH-000200),
    # Patient-aware overlap = 1/1 = 100% (sibling PT-EWS1!) -> high_leakage=True
    ews = overlap_df[
        (overlap_df["scope"] == "disease")
        & (overlap_df["target_cohort"] == "PRISM_Secondary")
        & (overlap_df["reference_cohort"] == "PRISM_Primary")
        & (overlap_df["disease"] == "Ewing Sarcoma")
    ].iloc[0]
    assert int(ews["n_total"]) == 1
    assert int(ews["n_overlap_model_id"]) == 0
    assert int(ews["n_overlap_patient_aware"]) == 1
    assert int(ews["n_sibling_only_overlap"]) == 1
    assert math.isclose(float(ews["overlap_rate"]), 1.0)
    assert int(ews["n_independent"]) == 0
    assert bool(ews["high_leakage"]) is True

    # Drug-level restricted to target_drugs=["olaparib"]
    drug_rows = overlap_df[overlap_df["scope"] == "drug"]
    assert set(drug_rows["drug"]) == {"OLAPARIB"}
    assert "CISPLATIN" not in set(drug_rows["drug"])

    assert stats["n_sibling_only_overlap_rows"] >= 1
    assert stats["n_high_leakage_pairs"] >= 1
