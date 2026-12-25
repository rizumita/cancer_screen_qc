"""M-B: Cross-Dataset Annotation Drift & Duplicate Model Audit.

Evaluates identifier mapping coverage across DepMap ``Model.csv``, GDSC, and
CTRP; flags tissue/disease/primary-vs-metastasis annotation conflicts across
datasets; and reports ``PatientID`` duplicate/sibling model clusters.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from cancer_screen_qc.loaders import map_to_depmap, normalize_cell_name

_DRIFT_COLUMNS = [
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

_TISSUE_CANDIDATE_COLS = (
    "source_tissue",
    "source_disease",
    "tissue",
    "tissue_sub_type",
    "cancer_type",
    "tcga_desc",
    "oncotree_lineage",
    "disease",
    "ccle_primary_site",
    "ccle_primary_hist",
    "primary_site",
    "histology",
    "lineage",
)

_PRIM_MET_CANDIDATE_COLS = (
    "primary_or_metastasis",
    "PrimaryOrMetastasis",
    "growth_stage",
    "sample_type",
)

_TISSUE_SYNONYMS: dict[str, set[str]] = {
    "lung": {"lung", "nsclc", "sclc", "luad", "lusc", "bronch", "pleura", "meso"},
    "bone": {
        "bone",
        "osteosarcoma",
        "os",
        "ewing",
        "ewsr",
        "chondrosarcoma",
        "chordoma",
        "sarcoma",
        "sarc",
    },
    "soft_tissue": {
        "soft tissue",
        "soft_tissue",
        "sarcoma",
        "rhabdomyosarcoma",
        "synovial",
        "liposarcoma",
        "leiomyosarcoma",
        "sarc",
        "fibrosarcoma",
        "myxoid",
        "mfn",
        "mpnst",
    },
    "skin": {"skin", "melanoma", "skcm", "cutaneous", "uveal"},
    "brain": {
        "brain",
        "cns",
        "glioma",
        "glioblastoma",
        "gbm",
        "lgg",
        "medulloblastoma",
        "astrocytoma",
        "neuro",
    },
    "blood": {
        "blood",
        "leukemia",
        "leukaemia",
        "myeloid",
        "lymphoid",
        "aml",
        "all",
        "cml",
        "cll",
        "laml",
        "hematopoietic",
        "haematopoietic",
    },
    "lymph": {"lymph", "lymphoma", "dlbc", "dlbcl", "hodgkin", "myeloma", "mm"},
    "breast": {"breast", "brca", "mammary"},
    "colon": {"colon", "colorectal", "bowel", "coad", "read", "rectum", "large intestine", "large_intestine"},
    "ovary": {"ovary", "ovarian", "ov", "fallopian"},
    "kidney": {"kidney", "renal", "kirc", "kirp", "kich", "wilms"},
    "liver": {"liver", "hepat", "lihc", "hcc", "biliary", "cholangio"},
    "pancreas": {"pancreas", "pancreatic", "paad", "pdac"},
    "prostate": {"prostate", "prad"},
    "stomach": {"stomach", "gastric", "esophag", "oesophag", "stad", "esca"},
    "thyroid": {"thyroid", "thca"},
    "bladder": {"bladder", "urothelial", "blca", "urinary"},
    "head_neck": {"head", "neck", "hnsc", "oral", "larynx", "pharynx", "upper aerodigestive", "upper_aerodigestive"},
    "cervix": {"cervix", "cervical", "cesc"},
    "uterus": {"uterus", "uterine", "endometr", "ucec", "ucs"},
}

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "na", "null", "unclassified", "unknown"}:
        return ""
    return s


def _canonical_tissues(label: str) -> set[str]:
    low = label.lower().replace("-", " ").replace("_", " ").strip()
    if not low:
        return set()
    matched: set[str] = set()
    for canon, syns in _TISSUE_SYNONYMS.items():
        for s in syns:
            if len(s) <= 4 and s.isalpha():
                if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", low):
                    matched.add(canon)
                    break
            elif s in low:
                matched.add(canon)
                break
    return matched


def _labels_conflict(depmap_label: str, external_label: str) -> bool:
    """Return True if two non-empty tissue/disease labels conflict clearly."""
    d_clean = _clean_str(depmap_label)
    e_clean = _clean_str(external_label)
    if not d_clean or not e_clean:
        return False
    if d_clean.lower() == e_clean.lower():
        return False

    d_can = _canonical_tissues(d_clean)
    e_can = _canonical_tissues(e_clean)
    if d_can and e_can:
        return d_can.isdisjoint(e_can)

    # Fallback: check lexical token overlap when synonym groups didn't match
    d_tokens = {t for t in _TOKEN_SPLIT_RE.split(d_clean.lower()) if len(t) >= 4}
    e_tokens = {t for t in _TOKEN_SPLIT_RE.split(e_clean.lower()) if len(t) >= 4}
    if d_tokens and e_tokens:
        return d_tokens.isdisjoint(e_tokens)
    return False


def _normalize_prim_met(label: str) -> str:
    low = _clean_str(label).lower()
    if not low:
        return ""
    if "met" in low:
        return "metastatic"
    if "prim" in low:
        return "primary"
    return low


def _audit_patient_clusters(model_df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if (
        model_df is None
        or model_df.empty
        or "PatientID" not in model_df.columns
        or "ModelID" not in model_df.columns
    ):
        return rows, {"n_patient_clusters": 0, "n_models_in_clusters": 0, "n_clusters_with_conflict": 0}

    work = model_df.copy()
    work["_pid"] = work["PatientID"].map(_clean_str)
    work["_mid"] = work["ModelID"].map(_clean_str)
    work = work[(work["_pid"] != "") & (work["_mid"] != "")]

    n_clusters = 0
    n_models = 0
    n_conflict = 0

    for pid, grp in work.groupby("_pid", sort=True):
        mids = sorted(grp["_mid"].unique().tolist())
        if len(mids) < 2:
            continue
        n_clusters += 1
        n_models += len(mids)
        names = (
            sorted({_clean_str(x) for x in grp["CellLineName"] if _clean_str(x)})
            if "CellLineName" in grp.columns
            else []
        )
        lineages = (
            sorted({_clean_str(x) for x in grp["OncotreeLineage"] if _clean_str(x)})
            if "OncotreeLineage" in grp.columns
            else []
        )
        diseases = (
            sorted({_clean_str(x) for x in grp["OncotreePrimaryDisease"] if _clean_str(x)})
            if "OncotreePrimaryDisease" in grp.columns
            else []
        )
        prim_mets = (
            sorted({_normalize_prim_met(x) for x in grp["PrimaryOrMetastasis"] if _normalize_prim_met(x)})
            if "PrimaryOrMetastasis" in grp.columns
            else []
        )

        lineage_conflict = len(lineages) > 1
        disease_conflict = len(diseases) > 1
        pm_conflict = len(prim_mets) > 1
        has_conflict = lineage_conflict or disease_conflict
        if has_conflict:
            n_conflict += 1

        conflict_parts = []
        if lineage_conflict:
            conflict_parts.append(f"lineages={lineages}")
        if disease_conflict:
            conflict_parts.append(f"diseases={diseases}")
        if pm_conflict:
            conflict_parts.append(f"primary_or_met={prim_mets}")

        rows.append(
            {
                "alert_type": "patient_duplicate_cluster",
                "severity": "high" if has_conflict else "medium",
                "dataset": "DepMap",
                "model_id": mids[0],
                "patient_id": pid,
                "cell_line_name": "; ".join(names),
                "field": "PatientID",
                "depmap_value": "; ".join(diseases or lineages),
                "external_value": "",
                "map_method": "PatientID",
                "n_models_in_cluster": len(mids),
                "cluster_model_ids": "; ".join(mids),
                "cluster_cell_lines": "; ".join(names),
                "detail": (
                    f"PatientID {pid} maps to {len(mids)} models ({', '.join(mids)})"
                    + (f"; conflicts: {'; '.join(conflict_parts)}" if conflict_parts else "")
                ),
            }
        )

    summary = {
        "n_patient_clusters": int(n_clusters),
        "n_models_in_clusters": int(n_models),
        "n_clusters_with_conflict": int(n_conflict),
    }
    return rows, summary


def _audit_external_dataset(
    ext_df: pd.DataFrame,
    model_df: pd.DataFrame,
    default_label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if ext_df is None or ext_df.empty:
        return [], {}

    dataset_label = default_label
    if "dataset" in ext_df.columns:
        non_empty = ext_df["dataset"].dropna().astype(str).str.strip()
        non_empty = non_empty[non_empty != ""]
        if not non_empty.empty:
            dataset_label = str(non_empty.mode().iloc[0])

    if "ModelID" in ext_df.columns and "map_method" in ext_df.columns:
        mapped = ext_df.copy()
    else:
        mapped = map_to_depmap(ext_df, model_df)

    # Deduplicate to one representative row per unique external model
    if "sanger_model_id" in mapped.columns:
        key_series = (
            mapped["sanger_model_id"].map(_clean_str)
            + "|"
            + (
                mapped["cell_line_name"].map(normalize_cell_name)
                if "cell_line_name" in mapped.columns
                else ""
            )
        )
    elif "cell_line_name" in mapped.columns:
        key_series = mapped["cell_line_name"].map(normalize_cell_name)
    else:
        key_series = mapped.index.astype(str)

    mapped["_ext_key"] = key_series
    uniq = mapped.drop_duplicates(subset=["_ext_key"]).copy()

    uniq["_mid"] = uniq["ModelID"].map(_clean_str) if "ModelID" in uniq.columns else ""
    uniq["_method"] = (
        uniq["map_method"].map(_clean_str) if "map_method" in uniq.columns else "unmapped"
    )
    uniq.loc[uniq["_mid"] == "", "_method"] = "unmapped"

    n_total = int(len(uniq))
    n_mapped = int((uniq["_mid"] != "").sum())
    n_unmapped = n_total - n_mapped
    by_method = {
        str(k): int(v) for k, v in uniq["_method"].value_counts().items()
    }

    # Build DepMap lookup
    dm_lookup: dict[str, dict[str, str]] = {}
    if model_df is not None and not model_df.empty and "ModelID" in model_df.columns:
        for _, r in model_df.iterrows():
            mid = _clean_str(r.get("ModelID"))
            if not mid:
                continue
            dm_lookup[mid] = {
                "patient_id": _clean_str(r.get("PatientID")),
                "cell_line_name": _clean_str(r.get("CellLineName")),
                "lineage": _clean_str(r.get("OncotreeLineage")),
                "disease": _clean_str(r.get("OncotreePrimaryDisease")),
                "subtype": _clean_str(r.get("OncotreeSubtype")),
                "prim_met": _clean_str(r.get("PrimaryOrMetastasis")),
            }

    lower_to_col = {str(c).lower(): str(c) for c in uniq.columns}
    tissue_cols = [
        lower_to_col[c.lower()] for c in _TISSUE_CANDIDATE_COLS if c.lower() in lower_to_col
    ]
    # Deduplicate preserving order
    tissue_cols = list(dict.fromkeys(tissue_cols))
    prim_met_cols = [
        lower_to_col[c.lower()] for c in _PRIM_MET_CANDIDATE_COLS if c.lower() in lower_to_col
    ]
    prim_met_cols = list(dict.fromkeys(prim_met_cols))

    rows: list[dict[str, Any]] = []
    n_drift = 0
    seen_drift_keys: set[tuple[str, str, str]] = set()

    for _, r in uniq.iterrows():
        mid = r["_mid"]
        method = r["_method"]
        ext_name = _clean_str(r.get("cell_line_name")) if "cell_line_name" in uniq.columns else ""
        if not mid:
            ext_id = _clean_str(r.get("sanger_model_id")) if "sanger_model_id" in uniq.columns else ""
            rows.append(
                {
                    "alert_type": "unmapped_model",
                    "severity": "low",
                    "dataset": dataset_label,
                    "model_id": "",
                    "patient_id": "",
                    "cell_line_name": ext_name or ext_id,
                    "field": "ModelID",
                    "depmap_value": "",
                    "external_value": ext_id or ext_name,
                    "map_method": "unmapped",
                    "n_models_in_cluster": 0,
                    "cluster_model_ids": "",
                    "cluster_cell_lines": "",
                    "detail": f"External {dataset_label} model '{ext_name or ext_id}' could not be mapped to DepMap ModelID",
                }
            )
            continue

        dm = dm_lookup.get(mid)
        if dm is None:
            continue

        dm_tissue_combined = " | ".join(
            p for p in (dm["lineage"], dm["disease"], dm["subtype"]) if p
        )
        for col in tissue_cols:
            ext_val = _clean_str(r.get(col))
            if not ext_val or not dm_tissue_combined:
                continue
            if _labels_conflict(dm_tissue_combined, ext_val):
                dk = (mid, col, ext_val.lower())
                if dk in seen_drift_keys:
                    continue
                seen_drift_keys.add(dk)
                n_drift += 1
                rows.append(
                    {
                        "alert_type": "annotation_drift",
                        "severity": "high",
                        "dataset": dataset_label,
                        "model_id": mid,
                        "patient_id": dm["patient_id"],
                        "cell_line_name": dm["cell_line_name"] or ext_name,
                        "field": col,
                        "depmap_value": dm["disease"] or dm["lineage"],
                        "external_value": ext_val,
                        "map_method": method,
                        "n_models_in_cluster": 1,
                        "cluster_model_ids": mid,
                        "cluster_cell_lines": dm["cell_line_name"] or ext_name,
                        "detail": (
                            f"{dataset_label} {col}='{ext_val}' conflicts with DepMap "
                            f"lineage/disease='{dm['lineage']} / {dm['disease']}'"
                        ),
                    }
                )

        dm_pm = _normalize_prim_met(dm["prim_met"])
        for col in prim_met_cols:
            ext_raw = _clean_str(r.get(col))
            ext_pm = _normalize_prim_met(ext_raw)
            if dm_pm and ext_pm and dm_pm != ext_pm:
                dk = (mid, col, ext_pm)
                if dk in seen_drift_keys:
                    continue
                seen_drift_keys.add(dk)
                n_drift += 1
                rows.append(
                    {
                        "alert_type": "annotation_drift",
                        "severity": "medium",
                        "dataset": dataset_label,
                        "model_id": mid,
                        "patient_id": dm["patient_id"],
                        "cell_line_name": dm["cell_line_name"] or ext_name,
                        "field": col,
                        "depmap_value": dm["prim_met"],
                        "external_value": ext_raw,
                        "map_method": method,
                        "n_models_in_cluster": 1,
                        "cluster_model_ids": mid,
                        "cluster_cell_lines": dm["cell_line_name"] or ext_name,
                        "detail": (
                            f"{dataset_label} {col}='{ext_raw}' conflicts with DepMap "
                            f"PrimaryOrMetastasis='{dm['prim_met']}'"
                        ),
                    }
                )

    coverage = {
        "n_unique_external_models": n_total,
        "n_mapped_models": n_mapped,
        "n_unmapped_models": n_unmapped,
        "mapping_rate": round(n_mapped / n_total, 4) if n_total > 0 else 0.0,
        "by_method": by_method,
        "n_annotation_drift": n_drift,
        "tissue_columns_checked": tissue_cols,
    }
    return rows, coverage


def run_cross_dataset_audit(
    model_df: pd.DataFrame,
    *,
    gdsc_df: pd.DataFrame | None = None,
    ctrp_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit cross-dataset mapping coverage, annotation drift, and PatientID clusters.

    Parameters
    ----------
    model_df:
        DepMap ``Model.csv`` DataFrame.
    gdsc_df:
        Optional GDSC table loaded via ``load_gdsc_table`` (may include tissue/disease
        metadata columns such as ``tissue``, ``cancer_type``, ``tcga_desc``).
    ctrp_df:
        Optional CTRP table loaded via ``load_ctrp_table`` (may include tissue/disease
        metadata columns such as ``ccle_primary_site``, ``ccle_primary_hist``).

    Returns
    -------
    drift_df, stats:
        DataFrame with ``patient_duplicate_cluster``, ``annotation_drift``, and
        ``unmapped_model`` records, plus JSON-safe summary statistics dict.
    """
    all_rows: list[dict[str, Any]] = []

    patient_rows, patient_summary = _audit_patient_clusters(model_df)
    all_rows.extend(patient_rows)

    mapping_coverage: dict[str, dict[str, Any]] = {}
    for label, ext_df in (("GDSC", gdsc_df), ("CTRP", ctrp_df)):
        if ext_df is None or ext_df.empty:
            continue
        ext_label = label
        if "dataset" in ext_df.columns:
            vals = ext_df["dataset"].dropna().astype(str).str.strip()
            vals = vals[vals != ""]
            if not vals.empty:
                ext_label = str(vals.mode().iloc[0])
        ext_rows, cov = _audit_external_dataset(ext_df, model_df, default_label=label)
        all_rows.extend(ext_rows)
        mapping_coverage[ext_label] = cov

    drift_df = pd.DataFrame(all_rows, columns=_DRIFT_COLUMNS)
    if not drift_df.empty:
        drift_df = drift_df.replace([np.inf, -np.inf], np.nan)
        type_order = {
            "annotation_drift": 0,
            "patient_duplicate_cluster": 1,
            "unmapped_model": 2,
        }
        sev_order = {"high": 0, "medium": 1, "low": 2}
        drift_df["_t"] = drift_df["alert_type"].map(type_order).fillna(9)
        drift_df["_s"] = drift_df["severity"].map(sev_order).fillna(9)
        drift_df = (
            drift_df.sort_values(by=["_t", "_s", "dataset", "model_id", "patient_id", "field"])
            .drop(columns=["_t", "_s"])
            .reset_index(drop=True)
        )

    by_type: dict[str, int] = {}
    if not drift_df.empty:
        by_type = {
            str(k): int(v) for k, v in drift_df["alert_type"].value_counts().items()
        }

    stats: dict[str, Any] = {
        "n_models_depmap": int(len(model_df)) if model_df is not None else 0,
        "n_alerts_total": int(len(drift_df)),
        "alerts_by_type": by_type,
        "n_annotation_drift": int(by_type.get("annotation_drift", 0)),
        "n_patient_clusters": patient_summary["n_patient_clusters"],
        "n_models_in_patient_clusters": patient_summary["n_models_in_clusters"],
        "n_patient_clusters_with_conflict": patient_summary["n_clusters_with_conflict"],
        "n_unmapped_models": int(by_type.get("unmapped_model", 0)),
        "mapping_coverage": mapping_coverage,
    }
    return drift_df, stats
