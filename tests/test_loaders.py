"""Unit tests for cancer_screen_qc.loaders and canonical_fusions.yaml."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cancer_screen_qc.loaders import (
    _clean_str_col,
    _normalize_lower_limit,
    canonical_drug_name,
    deduplicate_by_patient,
    get_default_catalog_path,
    load_ctrp_table,
    load_depmap_fusions,
    load_depmap_model,
    load_gdsc_table,
    load_prism_primary_ids,
    load_prism_primary_summary,
    load_prism_secondary,
    map_to_depmap,
    normalize_cell_name,
)


def _sample_model_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ModelID": ["ACH-000001", "ACH-000002", "ACH-000003", "ACH-000004"],
            "PatientID": ["PT-1", "PT-1", "PT-2", ""],
            "SangerModelID": ["SIDM00001", "SIDM00002", "", ""],
            "COSMICID": [1001, 1002, 1003, np.nan],
            "RRID": ["CVCL_0001", "CVCL_0002", "CVCL_0003", "CVCL_0004"],
            "StrippedCellLineName": ["OVCAR3", "SYO1", "A673", "K562"],
            "CellLineName": ["NIH:OVCAR-3", "SYO-1", "A-673", "K-562"],
            "CCLEName": ["OVCAR3_OVARY", "SYO1_SOFT_TISSUE", "A673_BONE", "K562_MYELOID"],
            "OncotreeLineage": ["Ovary/Fallopian Tube", "Soft Tissue", "Bone", "Myeloid"],
            "OncotreePrimaryDisease": [
                "Ovarian Epithelial Tumor",
                "Synovial Sarcoma",
                "Ewing Sarcoma",
                "Chronic Myeloid Leukemia",
            ],
        }
    )


def test_normalize_cell_name() -> None:
    assert normalize_cell_name("NIH:OVCAR-3") == "nihovcar3"
    assert normalize_cell_name("  SYO-1 / A  ") == "syo1a"
    assert normalize_cell_name(None) == ""
    assert normalize_cell_name(float("nan")) == ""


def test_canonical_drug_name() -> None:
    assert canonical_drug_name("1S,3R-RSL3") == "RSL3"
    assert canonical_drug_name(" methotrexate ") == "METHOTREXATE"
    assert canonical_drug_name(np.nan) == ""


def test_clean_str_col_all_nan_float() -> None:
    s = pd.Series([np.nan, np.nan], dtype="float64")
    cleaned = _clean_str_col(s)
    assert list(cleaned) == ["", ""]


def test_load_depmap_model_and_fusions(tmp_path: Path) -> None:
    model_path = tmp_path / "Model.csv"
    _sample_model_df().to_csv(model_path, index=False)
    mdf = load_depmap_model(model_path)
    assert len(mdf) == 4
    assert mdf.loc[3, "PatientID"] == ""

    fusion_path = tmp_path / "OmicsFusionFiltered.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-000002", "ACH-000003"],
            "FusionName": ["SS18--SSX2B", "EWSR1::FLI1"],
            "FFPM": ["8.74", "3.21"],
        }
    ).to_csv(fusion_path, index=False)
    fdf = load_depmap_fusions(fusion_path)
    assert list(fdf["left_gene"]) == ["SS18", "EWSR1"]
    assert list(fdf["right_gene"]) == ["SSX2B", "FLI1"]
    assert list(fdf["fusion_key"]) == ["SS18::SSX2B", "EWSR1::FLI1"]
    assert pytest.approx(fdf.loc[0, "FFPM"]) == 8.74

    # Fallback when FusionName is absent and only LeftGene / RightGene exist
    fb_path = tmp_path / "fusions_lr.csv"
    pd.DataFrame(
        {
            "ModelID": ["ACH-000002"],
            "LeftGene": ["SS18 (ENSG00000141380.11)"],
            "RightGene": ["SSX2 (ENSG00000243225.7)"],
            "FFPM": [5.5],
        }
    ).to_csv(fb_path, index=False)
    fb_df = load_depmap_fusions(fb_path)
    assert list(fb_df["left_gene"]) == ["SS18"]
    assert list(fb_df["right_gene"]) == ["SSX2"]
    assert list(fb_df["fusion_key"]) == ["SS18::SSX2"]


def test_load_prism_secondary(tmp_path: Path) -> None:
    p = tmp_path / "prism_sec.csv"
    pd.DataFrame(
        {
            "broad_id": ["BRD-1", "BRD-2"],
            "depmap_id": ["ACH-000001", "ACH-000002"],
            "name": ["methotrexate", "olaparib"],
            "slope": ["-0.5", "1.2"],
            "r2": ["0.1", "0.95"],
            "auc": ["1.7", "0.6"],
            "ic50": ["NA", "0.5"],
            "passed_str_profiling": ["TRUE", "FALSE"],
        }
    ).to_csv(p, index=False)
    df = load_prism_secondary(p)
    assert list(df["ModelID"]) == ["ACH-000001", "ACH-000002"]
    assert list(df["drug_name"]) == ["METHOTREXATE", "OLAPARIB"]
    assert bool(df.loc[0, "passed_str_profiling"]) is True
    assert bool(df.loc[1, "passed_str_profiling"]) is False
    assert np.isnan(df.loc[0, "ic50"])
    assert list(df["auc_scale"]) == ["normalized_0_1", "normalized_0_1"]


def test_load_prism_primary_ids_and_summary(tmp_path: Path) -> None:
    # features_x_models (like real DepMap PRISM Primary matrix)
    fxm = tmp_path / "fxm.csv"
    pd.DataFrame(
        {
            "ACH-000001": [1.0, np.nan],
            "ACH-000002": [np.nan, np.nan],
            "ACH-000003": [np.nan, -2.5],
            "ACH-999999": [0.5, 0.2],
        },
        index=["BRD-1", "BRD-2"],
    ).to_csv(fxm)
    assert load_prism_primary_ids(fxm) == {"ACH-000001", "ACH-000003", "ACH-999999"}
    assert load_prism_primary_ids(fxm, model_ids={"ACH-000001", "ACH-000002"}) == {"ACH-000001"}

    summary = load_prism_primary_summary(fxm, model_ids={"ACH-000001", "ACH-000002", "ACH-000003"})
    assert summary["orientation"] == "features_x_models"
    assert summary["measured_ids"] == {"ACH-000001", "ACH-000003", "ACH-999999"}
    assert summary["matched_ids"] == {"ACH-000001", "ACH-000003"}
    assert summary["unmatched_ids"] == {"ACH-999999"}
    assert summary["n_measured_total"] == 3
    assert summary["n_matched_to_model"] == 2

    # models_x_features
    mxf = tmp_path / "mxf.csv"
    pd.DataFrame(
        {
            "BRD-1": [1.0, np.nan, np.nan],
            "BRD-2": [np.nan, np.nan, -2.5],
        },
        index=["ACH-000001", "ACH-000002", "ACH-000003"],
    ).to_csv(mxf)
    assert load_prism_primary_ids(mxf) == {"ACH-000001", "ACH-000003"}


def test_load_gdsc_table_csv_xlsx_autodetect_and_xls_reject(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw = pd.DataFrame(
        {
            "DATASET": ["GDSC1", "GDSC1"],
            "SANGER_MODEL_ID": ["SIDM00001", "SIDM00002"],
            "COSMIC_ID": [1001, 1002],
            "CELL_LINE_NAME": ["OVCAR-3", "SYO-1"],
            "DRUG_NAME": ["Olaparib", "Methotrexate"],
            "AUC": [0.75, np.nan],
            "LN_IC50": [0.0, 25.0],
            "TCGA_DESC": ["OV", "SARC"],
            "SAMPLE_TYPE": ["metastatic", "primary"],
            "RMSE": [0.08, 0.25],
        }
    )
    csv_path = tmp_path / "gdsc1.csv"
    raw.to_csv(csv_path, index=False)

    # Auto-detect GDSC1 when dataset_label is None
    df_auto = load_gdsc_table(csv_path)
    assert list(df_auto["dataset"]) == ["GDSC1", "GDSC1"]
    assert list(df_auto["source_sample_type"]) == ["metastatic", "primary"]
    assert list(df_auto["auc_scale"]) == ["normalized_0_1", "normalized_0_1"]
    # Overflow flag preserves raw LN_IC50 without silent +-20 clipping
    assert bool(df_auto.loc[0, "ic50_overflow"]) is False
    assert bool(df_auto.loc[1, "ic50_overflow"]) is True
    assert pytest.approx(df_auto.loc[1, "ln_ic50_raw"]) == 25.0
    assert pytest.approx(df_auto.loc[1, "ic50_uM"]) == np.exp(25.0)

    # Explicit contradicting dataset_label emits warning
    with caplog.at_level(logging.WARNING):
        df_override = load_gdsc_table(csv_path, dataset_label="GDSC2")
    assert list(df_override["dataset"]) == ["GDSC2", "GDSC2"]
    assert any("contradicts DATASET" in r.message for r in caplog.records)

    xlsx_path = tmp_path / "gdsc2.xlsx"
    raw.assign(DATASET="GDSC2").to_excel(xlsx_path, index=False, engine="openpyxl")
    df_xlsx = load_gdsc_table(xlsx_path)
    assert list(df_xlsx["dataset"]) == ["GDSC2", "GDSC2"]
    assert list(df_xlsx["drug_name"]) == ["OLAPARIB", "METHOTREXATE"]

    # Reject legacy .xls explicitly
    xls_path = tmp_path / "old.xls"
    xls_path.write_bytes(b"fake")
    with pytest.raises(ValueError, match="\\.xls"):
        load_gdsc_table(xls_path)


def test_normalize_lower_limit_percent_and_proportion() -> None:
    norm_pct, raw_pct, scale_pct = _normalize_lower_limit(
        pd.Series([0.0, 25.0, 50.0, 100.0]), is_percent=True
    )
    assert scale_pct == "percent_to_proportion"
    assert list(raw_pct) == [0.0, 25.0, 50.0, 100.0]
    assert list(norm_pct) == pytest.approx([0.0, 0.25, 0.5, 1.0])

    # Explicit proportion scale never converts outliers like 3.0 to 0.03
    norm_prop, raw_prop, scale_prop = _normalize_lower_limit(
        pd.Series([0.5, 3.0]), is_percent=False
    )
    assert scale_prop == "proportion"
    assert list(raw_prop) == pytest.approx([0.5, 3.0])
    assert list(norm_prop) == pytest.approx([0.5, 3.0])


def test_load_ctrp_table_outlier_invariant_scales(tmp_path: Path) -> None:
    # Flat CSV with AUC outlier [1.7] vs [1.7, 3.0] stays normalized_0_1
    for name, auc_vals in (("single_oot.csv", [1.7]), ("multi_oot.csv", [1.7, 3.0])):
        p = tmp_path / name
        pd.DataFrame(
            {
                "cell_line_name": [f"C{i}" for i in range(len(auc_vals))],
                "drug_name": ["OLAPARIB"] * len(auc_vals),
                "auc": auc_vals,
                "lower_limit": [0.5] if len(auc_vals) == 1 else [0.5, 3.0],
            }
        ).to_csv(p, index=False)
        df = load_ctrp_table(p)
        assert (df["auc_scale"] == "normalized_0_1").all()
        assert list(df["auc"]) == pytest.approx(auc_vals)
        assert (df["lower_limit_scale"] == "proportion").all()
        assert list(df["lower_limit"]) == pytest.approx([0.5] if len(auc_vals) == 1 else [0.5, 3.0])

    # Explicit percent column name divides by 100 even if values are <= 2.0
    pct_path = tmp_path / "e_inf_percent.csv"
    pd.DataFrame(
        {
            "cell_line_name": ["C1", "C2"],
            "drug_name": ["OLAPARIB", "OLAPARIB"],
            "auc": [0.5, 0.8],
            "e_inf_percent": [1.0, 50.0],
        }
    ).to_csv(pct_path, index=False)
    df_pct = load_ctrp_table(pct_path)
    assert (df_pct["lower_limit_scale"] == "percent_to_proportion").all()
    assert list(df_pct["lower_limit"]) == pytest.approx([0.01, 0.5])


def test_load_ctrp_table_csv_and_dir_scales_and_ec50(tmp_path: Path) -> None:
    # Flat CSV with AAC polarity conversion + explicit e_inf_pct + sample_type
    csv_path = tmp_path / "ctrp.csv"
    pd.DataFrame(
        {
            "cell_line_name": ["SYO-1", "A-673"],
            "drug_name": ["1S,3R-RSL3", "Olaparib"],
            "aac": [0.8, 0.2],
            "ec50_uM": [0.1, 5.0],
            "e_inf_pct": [0.0, 50.0],
            "sample_type": ["primary", "metastatic"],
        }
    ).to_csv(csv_path, index=False)
    df_csv = load_ctrp_table(csv_path)
    assert list(df_csv["auc_scale"]) == ["normalized_0_1", "normalized_0_1"]
    assert pytest.approx(df_csv.loc[0, "auc"]) == 0.2
    assert np.isnan(df_csv.loc[0, "ic50_uM"])  # EC50 never stored in ic50_uM
    assert pytest.approx(df_csv.loc[0, "ec50_uM"]) == 0.1
    assert list(df_csv["lower_limit_scale"]) == ["percent_to_proportion", "percent_to_proportion"]
    assert pytest.approx(df_csv.loc[1, "lower_limit"]) == 0.5
    assert pytest.approx(df_csv.loc[1, "lower_limit_raw"]) == 50.0
    assert list(df_csv["source_sample_type"]) == ["primary", "metastatic"]

    # CTD^2 directory layout preserves raw unnormalized AUC and keeps EC50 separate from IC50
    ctrp_dir = tmp_path / "CTRPv2"
    ctrp_dir.mkdir()
    pd.DataFrame(
        {
            "experiment_id": [1, 2],
            "master_cpd_id": [10, 20],
            "area_under_curve": [8.5, 12.1],
            "apparent_ec50_umol": [0.5, 3.2],
        }
    ).to_csv(ctrp_dir / "v20.data.curves_post_qc.txt", sep="\t", index=False)
    pd.DataFrame({"experiment_id": [1, 2], "master_ccl_id": [100, 200]}).to_csv(
        ctrp_dir / "v20.meta.per_experiment.txt", sep="\t", index=False
    )
    pd.DataFrame(
        {
            "master_ccl_id": [100, 200],
            "ccl_name": ["SYO1", "A673"],
            "ccle_primary_site": ["soft_tissue", "bone"],
            "ccle_primary_hist": ["synovial_sarcoma", "ewing_sarcoma"],
            "growth_stage": ["metastatic", "primary"],
        }
    ).to_csv(ctrp_dir / "v20.meta.per_cell_line.txt", sep="\t", index=False)
    pd.DataFrame({"master_cpd_id": [10, 20], "cpd_name": ["1S,3R-RSL3", "navitoclax"]}).to_csv(
        ctrp_dir / "v20.meta.per_compound.txt", sep="\t", index=False
    )
    df_dir = load_ctrp_table(ctrp_dir)
    assert list(df_dir["auc_scale"]) == ["raw_ctd2_unnormalized", "raw_ctd2_unnormalized"]
    assert pytest.approx(df_dir.loc[0, "auc_raw"]) == 8.5
    assert pytest.approx(df_dir.loc[0, "ec50_uM"]) == 0.5
    assert df_dir["ic50_uM"].isna().all()
    assert list(df_dir["source_sample_type"]) == ["metastatic", "primary"]


def test_map_to_depmap_priority_and_row_order_invariance() -> None:
    model_df = _sample_model_df()
    ext = pd.DataFrame(
        {
            "sanger_model_id": ["SIDM00001", "", "", "", ""],
            "cosmic_id": [1002, 1002, np.nan, np.nan, np.nan],
            "rrid": ["CVCL_0003", "CVCL_0003", "CVCL_0003", "", ""],
            "cell_line_name": ["K-562", "K-562", "K-562", "K-562", "NO_MATCH"],
        }
    )
    mapped = map_to_depmap(ext, model_df)
    assert list(mapped["ModelID"]) == ["ACH-000001", "ACH-000002", "ACH-000003", "ACH-000004", ""]
    assert list(mapped["map_method"]) == [
        "SangerModelID",
        "COSMICID",
        "RRID",
        "StrippedCellLineName",
        "unmapped",
    ]

    # Duplicate keys: same PatientID -> patient_tied; different PatientIDs -> ambiguous
    dup_models = pd.DataFrame(
        {
            "ModelID": ["ACH-000010", "ACH-000020", "ACH-000030", "ACH-000040"],
            "PatientID": ["PT-A", "PT-A", "PT-B", "PT-C"],
            "SangerModelID": ["", "", "", ""],
            "COSMICID": [np.nan, np.nan, np.nan, np.nan],
            "RRID": ["CVCL_DUP", "CVCL_DUP", "", ""],
            "StrippedCellLineName": ["RH30", "RH30", "MS1", "MS1"],
            "CellLineName": ["RH-30", "RH30", "MS-1", "MS1"],
            "CCLEName": ["", "", "", ""],
        }
    )
    ext_dup = pd.DataFrame(
        {
            "rrid": ["CVCL_DUP", ""],
            "cell_line_name": ["RH30", "MS1"],
        }
    )
    res_fwd = map_to_depmap(ext_dup, dup_models)
    res_rev = map_to_depmap(ext_dup, dup_models.iloc[::-1].reset_index(drop=True))
    pd.testing.assert_frame_equal(res_fwd, res_rev)
    assert res_fwd.loc[0, "ModelID"] == "ACH-000010"
    assert res_fwd.loc[0, "map_method"] == "RRID_patient_tied"
    assert res_fwd.loc[1, "ModelID"] == ""
    assert res_fwd.loc[1, "map_method"] == "ambiguous_StrippedCellLineName"
    assert res_fwd.loc[1, "ambiguous_candidates"] == "ACH-000030;ACH-000040"


def test_deduplicate_by_patient() -> None:
    model_df = _sample_model_df()
    mr = pd.Series({"ACH-000001": 0.4, "ACH-000002": 0.1, "ACH-000003": 0.0, "ACH-000004": 0.2})
    dedup, n_dup = deduplicate_by_patient(
        model_df,
        {"ACH-000001", "ACH-000002", "ACH-000003", "ACH-000004"},
        missing_rate=mr,
    )
    assert n_dup == 1
    assert list(dedup["ModelID"]) == ["ACH-000002", "ACH-000003", "ACH-000004"]


def test_default_catalog_path_and_yaml_schema() -> None:
    cfg_path = get_default_catalog_path()
    assert cfg_path.is_file()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["paralog_map"]["SSX2B"] == "SSX2"
    assert data["paralog_map"]["SSX4B"] == "SSX4"

    groups_by_id = {g["id"]: g for g in data["fusion_groups"]}
    assert "CNS/Brain" in groups_by_id["ewing_ets"]["excluded_lineages"]
    assert "Acute Myeloid Leukemia" in groups_by_id["apl_pml_rara"]["expected_diseases"]
    assert groups_by_id["apl_pml_rara"]["check_expected_absent"] is False
    for mod_id in ("lung_eml4_alk", "lung_cd74_ros1", "lung_kif5b_ret", "etv6_ntrk3"):
        assert groups_by_id[mod_id]["specificity"] == "moderate"
    for high_id in ("ewing_ets", "synovial_ss18_ssx", "apl_pml_rara"):
        assert groups_by_id[high_id]["specificity"] == "high"
