"""Unit tests for cancer_screen_qc.loaders and canonical_fusions.yaml."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cancer_screen_qc.loaders import (
    canonical_drug_name,
    deduplicate_by_patient,
    load_ctrp_table,
    load_depmap_fusions,
    load_depmap_model,
    load_gdsc_table,
    load_prism_primary_ids,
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


def test_load_prism_primary_ids_both_orientations(tmp_path: Path) -> None:
    # features_x_models (like real DepMap PRISM Primary matrix)
    fxm = tmp_path / "fxm.csv"
    pd.DataFrame(
        {
            "ACH-000001": [1.0, np.nan],
            "ACH-000002": [np.nan, np.nan],
            "ACH-000003": [np.nan, -2.5],
        },
        index=["BRD-1", "BRD-2"],
    ).to_csv(fxm)
    assert load_prism_primary_ids(fxm) == {"ACH-000001", "ACH-000003"}
    assert load_prism_primary_ids(fxm, model_ids={"ACH-000001", "ACH-000002"}) == {"ACH-000001"}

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


def test_load_gdsc_table_csv_and_xlsx(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {
            "SANGER_MODEL_ID": ["SIDM00001", "SIDM00002"],
            "COSMIC_ID": [1001, 1002],
            "CELL_LINE_NAME": ["OVCAR-3", "SYO-1"],
            "DRUG_NAME": ["Olaparib", "Methotrexate"],
            "AUC": [0.75, np.nan],
            "LN_IC50": [0.0, np.log(2.0)],
            "TCGA_DESC": ["OV", "SARC"],
            "RMSE": [0.08, 0.25],
        }
    )
    csv_path = tmp_path / "gdsc2.csv"
    raw.to_csv(csv_path, index=False)
    df_csv = load_gdsc_table(csv_path, dataset_label="GDSC2")
    for col in ("sanger_model_id", "cosmic_id", "cell_line_name", "drug_name", "auc", "ic50_uM", "dataset"):
        assert col in df_csv.columns
    assert len(df_csv) == 2  # retains NaN auc row for downstream audits
    assert list(df_csv["dataset"]) == ["GDSC2", "GDSC2"]
    assert pytest.approx(df_csv.loc[0, "ic50_uM"]) == 1.0
    assert pytest.approx(df_csv.loc[1, "ic50_uM"]) == 2.0

    xlsx_path = tmp_path / "gdsc2.xlsx"
    raw.to_excel(xlsx_path, index=False, engine="openpyxl")
    df_xlsx = load_gdsc_table(xlsx_path, dataset_label="GDSC2")
    assert len(df_xlsx) == 2
    assert list(df_xlsx["drug_name"]) == ["OLAPARIB", "METHOTREXATE"]


def test_load_ctrp_table_csv_and_dir(tmp_path: Path) -> None:
    # Flat CSV with AAC polarity conversion
    csv_path = tmp_path / "ctrp.csv"
    pd.DataFrame(
        {
            "cell_line_name": ["SYO-1", "A-673"],
            "drug_name": ["1S,3R-RSL3", "Olaparib"],
            "aac": [0.8, 0.2],
            "ic50_uM": [0.1, 5.0],
        }
    ).to_csv(csv_path, index=False)
    df_csv = load_ctrp_table(csv_path)
    for col in ("cell_line_name", "drug_name", "auc", "ic50_uM", "dataset"):
        assert col in df_csv.columns
    assert pytest.approx(df_csv.loc[0, "auc"]) == 0.2
    assert df_csv.loc[0, "drug_name"] == "RSL3"

    # Directory layout with CTD^2 v20 files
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
        }
    ).to_csv(ctrp_dir / "v20.meta.per_cell_line.txt", sep="\t", index=False)
    pd.DataFrame({"master_cpd_id": [10, 20], "cpd_name": ["1S,3R-RSL3", "navitoclax"]}).to_csv(
        ctrp_dir / "v20.meta.per_compound.txt", sep="\t", index=False
    )
    df_dir = load_ctrp_table(ctrp_dir)
    assert list(df_dir["cell_line_name"]) == ["SYO1", "A673"]
    assert list(df_dir["drug_name"]) == ["RSL3", "NAVITOCLAX"]
    assert pytest.approx(df_dir.loc[0, "auc"]) == 8.5


def test_map_to_depmap_priority() -> None:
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


def test_canonical_fusions_yaml_schema() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "canonical_fusions.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["paralog_map"]["SSX2B"] == "SSX2"
    assert data["paralog_map"]["SSX4B"] == "SSX4"
    all_fusions = {f for g in data["fusion_groups"] for f in g["fusions"]}
    for expected in (
        "EWSR1::FLI1",
        "FUS::ERG",
        "SS18::SSX1",
        "SS18::SSX2",
        "SS18::SSX4",
        "PAX3::FOXO1",
        "PAX7::FOXO1",
        "NAB2::STAT6",
        "BCOR::CCNB3",
        "COL1A1::PDGFB",
        "BCR::ABL1",
        "PML::RARA",
        "RUNX1::RUNX1T1",
        "CBFB::MYH11",
        "KMT2A::AFF1",
        "EML4::ALK",
        "CD74::ROS1",
        "KIF5B::RET",
        "TMPRSS2::ERG",
        "CCDC6::RET",
        "NCOA4::RET",
        "KIAA1549::BRAF",
        "ETV6::NTRK3",
        "MYB::NFIB",
        "DNAJB1::PRKACA",
    ):
        assert expected in all_fusions
