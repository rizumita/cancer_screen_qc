"""M-B: Cross-Dataset Annotation Drift & Duplicate Model Audit.

Evaluates identifier mapping coverage across DepMap ``Model.csv``, GDSC, and
CTRP; flags tissue/disease/primary-vs-metastasis annotation conflicts across
datasets using explicit TCGA/GDSC code mappings; surfaces ambiguous identifier
collisions; and reports ``PatientID`` duplicate/sibling model clusters.

Hardening notes:
- Comprehensive ``_TCGA_CODE_MAP`` (incl. ``COREAD``, ``LCML``, ``LAML``, ``ALL``,
  ``CLL``, ``DLBC``, ``MM``, ``LUAD``, ``LUSC``, ``SCLC``, ``BRCA``, ``SKCM``,
  ``PAAD``, ``GBM``, ``LGG``, ``MB``, ``NB``, ``KIRC``, ``KIRP``, ``KICH``,
  ``OV``, ``PRAD``, ``STAD``, ``ESCA``, ``LIHC``, ``BLCA``, ``HNSC``, ``THCA``,
  ``UCEC``, ``CESC``, ``MESO``, ``SARC``, ``ACC``, ``UNCLASSIFIED``).
- Separates ``matched`` / ``conflicting`` / ``unresolved`` / ``missing``: unknown
  disease codes emit ``alert_type="unresolved_code"`` (``severity="low"``), NEVER
  ``high`` ``annotation_drift``.
- Surfaces ``ambiguous_mapping`` rows when ``map_method`` starts with ``"ambiguous_"``.
- Compares ``source_sample_type`` / ``primary_or_metastasis`` against DepMap
  ``PrimaryOrMetastasis``.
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
    "resolution_status",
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
    "source_sample_type",
    "primary_or_metastasis",
    "PrimaryOrMetastasis",
    "growth_stage",
    "sample_type",
)

# P1-3: Explicit TCGA / GDSC TCGA_DESC code -> canonical tissue/lineage groups
_TCGA_CODE_MAP: dict[str, set[str]] = {
    "COREAD": {"colon"},
    "COAD": {"colon"},
    "READ": {"colon"},
    "COAD/READ": {"colon"},
    "LCML": {"blood", "myeloid"},
    "LAML": {"blood", "myeloid"},
    "ALL": {"blood", "lymph"},
    "CLL": {"blood", "lymph"},
    "DLBC": {"lymph"},
    "DLBCL": {"lymph"},
    "MM": {"lymph"},
    "LUAD": {"lung"},
    "LUSC": {"lung"},
    "SCLC": {"lung"},
    "NSCLC": {"lung"},
    "BRCA": {"breast"},
    "SKCM": {"skin"},
    "UVM": {"skin", "eye"},
    "PAAD": {"pancreas"},
    "GBM": {"brain"},
    "LGG": {"brain"},
    "MB": {"brain"},
    "NB": {"pns", "brain"},
    "NBL": {"pns", "brain"},
    "KIRC": {"kidney"},
    "KIRP": {"kidney"},
    "KICH": {"kidney"},
    "OV": {"ovary"},
    "PRAD": {"prostate"},
    "STAD": {"stomach"},
    "ESCA": {"stomach"},
    "LIHC": {"liver"},
    "CHOL": {"liver"},
    "BLCA": {"bladder"},
    "HNSC": {"head_neck"},
    "THCA": {"thyroid"},
    "THYM": {"thymus"},
    "UCEC": {"uterus"},
    "UCS": {"uterus"},
    "CESC": {"cervix"},
    "MESO": {"lung", "pleura"},
    "SARC": {"bone", "soft_tissue"},
    "ACC": {"adrenal"},
    "PCPG": {"adrenal", "pns"},
    "TGCT": {"testis"},
    "UNCLASSIFIED": set(),  # treated as missing / uninformative
}

_TISSUE_SYNONYMS: dict[str, set[str]] = {
    "lung": {"lung", "nsclc", "sclc", "luad", "lusc", "bronch", "pleura", "meso", "mesothelioma"},
    "pleura": {"pleura", "meso", "mesothelioma"},
    "bone": {
        "bone",
        "osteosarcoma",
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
        "mpnst",
        "rhabdoid",
    },
    "skin": {"skin", "melanoma", "skcm", "cutaneous", "uveal", "merkel"},
    "eye": {"eye", "ocular", "uveal", "retinoblastoma"},
    "brain": {
        "brain",
        "cns",
        "glioma",
        "glioblastoma",
        "gbm",
        "lgg",
        "medulloblastoma",
        "astrocytoma",
        "oligodendroglioma",
        "ependymoma",
        "embryonal",
    },
    "pns": {
        "peripheral nervous system",
        "neuroblastoma",
        "nerve sheath",
        "schwannoma",
        "paraganglioma",
        "pheochromocytoma",
    },
    "blood": {
        "blood",
        "leukemia",
        "leukaemia",
        "myeloid",
        "lymphoid",
        "aml",
        "cml",
        "cll",
        "laml",
        "lcml",
        "hematopoietic",
        "haematopoietic",
        "hematologic",
        "myelodysplastic",
    },
    "myeloid": {"myeloid", "aml", "cml", "laml", "lcml", "promyelocytic", "myelodysplastic"},
    "lymph": {
        "lymph",
        "lymphoid",
        "lymphoma",
        "lymphoblastic",
        "dlbc",
        "dlbcl",
        "hodgkin",
        "myeloma",
        "plasma cell",
        "burkitt",
        "cll",
    },
    "breast": {"breast", "brca", "mammary"},
    "colon": {
        "colon",
        "colorectal",
        "bowel",
        "coad",
        "read",
        "coread",
        "rectum",
        "rectal",
        "large intestine",
        "large_intestine",
    },
    "ovary": {"ovary", "ovarian", "fallopian"},
    "kidney": {"kidney", "renal", "kirc", "kirp", "kich", "wilms", "nephro"},
    "liver": {"liver", "hepat", "lihc", "hcc", "biliary", "cholangio", "gallbladder"},
    "pancreas": {"pancreas", "pancreatic", "paad", "pdac"},
    "prostate": {"prostate", "prad"},
    "stomach": {"stomach", "gastric", "esophag", "oesophag", "stad", "esca", "gastro"},
    "thyroid": {"thyroid", "thca"},
    "thymus": {"thymus", "thymic", "thymoma", "thym"},
    "bladder": {"bladder", "urothelial", "blca", "urinary"},
    "head_neck": {
        "head and neck",
        "head_neck",
        "head",
        "neck",
        "hnsc",
        "oral",
        "larynx",
        "pharynx",
        "salivary",
        "upper aerodigestive",
        "upper_aerodigestive",
        "aerodigestive",
    },
    "cervix": {"cervix", "cervical", "cesc"},
    "uterus": {"uterus", "uterine", "endometr", "ucec", "ucs", "vulva"},
    "adrenal": {"adrenal", "adrenocortical", "acc", "pheochromocytoma", "pcpg"},
    "testis": {"testis", "testicular", "germ cell", "tgct"},
}

_SHORT_CODE_TOKENS = {"os", "ov", "mm", "all", "cll", "cml", "aml", "mb", "nb", "acc", "ucs"}
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if s.lower() in {"nan", "none", "na", "null", "unclassified", "unknown", ""}:
        return ""
    return s


def _canonical_tissues(label: str) -> set[str]:
    clean = _clean_str(label)
    if not clean:
        return set()
    upper = clean.upper()
    if upper in _TCGA_CODE_MAP:
        return set(_TCGA_CODE_MAP[upper])

    low = clean.lower().replace("-", " ").replace("_", " ").strip()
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

    # Extra check for 2-4 char uppercase codes inside text
    tokens = {t.lower() for t in _TOKEN_SPLIT_RE.split(low) if t}
    for tok in tokens & _SHORT_CODE_TOKENS:
        if tok == "os":
            matched.add("bone")
        elif tok == "ov":
            matched.add("ovary")
        elif tok == "mm":
            matched.add("lymph")
        elif tok == "all":
            matched.update({"blood", "lymph"})
        elif tok == "cll":
            matched.update({"blood", "lymph"})
        elif tok == "cml":
            matched.update({"blood", "myeloid"})
        elif tok == "aml":
            matched.update({"blood", "myeloid"})
        elif tok == "mb":
            matched.add("brain")
        elif tok == "nb":
            matched.update({"pns", "brain"})
        elif tok == "acc":
            matched.add("adrenal")
        elif tok == "ucs":
            matched.add("uterus")
    return matched


def _compare_labels(depmap_label: str, external_label: str) -> str:
    """Return 4-state resolution: ``matched`` | ``conflicting`` | ``unresolved`` | ``missing``."""
    d_clean = _clean_str(depmap_label)
    e_clean = _clean_str(external_label)
    if not d_clean or not e_clean:
        return "missing"
    if d_clean.lower() == e_clean.lower():
        return "matched"

    d_can = _canonical_tissues(d_clean)
    e_can = _canonical_tissues(e_clean)
    if d_can and e_can:
        return "matched" if not d_can.isdisjoint(e_can) else "conflicting"

    # Explicit lexical match when both are descriptive phrases (not short opaque codes)
    if not e_can:
        d_tokens = {t for t in _TOKEN_SPLIT_RE.split(d_clean.lower()) if len(t) >= 4}
        e_tokens = {t for t in _TOKEN_SPLIT_RE.split(e_clean.lower()) if len(t) >= 4}
        if d_tokens and e_tokens and not d_tokens.isdisjoint(e_tokens):
            return "matched"
        # P1-3: Never turn an unmapped/unknown code into a high-severity conflict!
        return "unresolved"

    return "unresolved"


def _normalize_prim_met(label: str) -> str:
    low = _clean_str(label).lower()
    if not low:
        return ""
    if "met" in low:
        return "metastatic"
    if "prim" in low:
        return "primary"
    return ""


def _audit_patient_clusters(model_df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if (
        model_df is None
        or model_df.empty
        or "PatientID" not in model_df.columns
        or "ModelID" not in model_df.columns
    ):
        return rows, {
            "n_patient_clusters": 0,
            "n_models_in_clusters": 0,
            "n_clusters_with_conflict": 0,
        }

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
            sorted(
                {_normalize_prim_met(x) for x in grp["PrimaryOrMetastasis"] if _normalize_prim_met(x)}
            )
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
                "resolution_status": "conflicting" if has_conflict else "duplicate",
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

    return rows, {
        "n_patient_clusters": int(n_clusters),
        "n_models_in_clusters": int(n_models),
        "n_clusters_with_conflict": int(n_conflict),
    }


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
    uniq.loc[uniq["_method"] == "", "_method"] = "unmapped"
    is_ambig = uniq["_method"].str.startswith("ambiguous_")
    uniq.loc[(uniq["_mid"] == "") & (~is_ambig), "_method"] = "unmapped"

    n_total = int(len(uniq))
    n_ambiguous = int(is_ambig.sum())
    n_mapped = int((uniq["_mid"] != "").sum())
    n_unmapped = int(((uniq["_mid"] == "") & (~is_ambig)).sum())
    by_method = {str(k): int(v) for k, v in uniq["_method"].value_counts().items()}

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
    tissue_cols = list(
        dict.fromkeys(
            lower_to_col[c.lower()] for c in _TISSUE_CANDIDATE_COLS if c.lower() in lower_to_col
        )
    )
    prim_met_cols = list(
        dict.fromkeys(
            lower_to_col[c.lower()] for c in _PRIM_MET_CANDIDATE_COLS if c.lower() in lower_to_col
        )
    )

    rows: list[dict[str, Any]] = []
    n_matched = 0
    n_conflicting = 0
    n_unresolved = 0
    n_missing = 0
    seen_keys: set[tuple[str, str, str, str]] = set()

    for _, r in uniq.iterrows():
        mid = r["_mid"]
        method = r["_method"]
        ext_name = _clean_str(r.get("cell_line_name")) if "cell_line_name" in uniq.columns else ""
        ext_id = _clean_str(r.get("sanger_model_id")) if "sanger_model_id" in uniq.columns else ""

        if method.startswith("ambiguous_"):
            cands = _clean_str(r.get("ambiguous_candidates")) if "ambiguous_candidates" in uniq.columns else ""
            rows.append(
                {
                    "alert_type": "ambiguous_mapping",
                    "severity": "medium",
                    "resolution_status": "ambiguous",
                    "dataset": dataset_label,
                    "model_id": "",
                    "patient_id": "",
                    "cell_line_name": ext_name or ext_id,
                    "field": "ModelID",
                    "depmap_value": cands,
                    "external_value": ext_id or ext_name,
                    "map_method": method,
                    "n_models_in_cluster": len([x for x in cands.split(";") if x.strip()]) if cands else 0,
                    "cluster_model_ids": cands,
                    "cluster_cell_lines": "",
                    "detail": (
                        f"External {dataset_label} model '{ext_name or ext_id}' matched multiple "
                        f"DepMap models ({method}): {cands}"
                    ),
                }
            )
            continue

        if not mid:
            rows.append(
                {
                    "alert_type": "unmapped_model",
                    "severity": "low",
                    "resolution_status": "unmapped",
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
                    "detail": (
                        f"External {dataset_label} model '{ext_name or ext_id}' could not be "
                        f"mapped to DepMap ModelID"
                    ),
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
            status = _compare_labels(dm_tissue_combined, ext_val)
            if status == "missing":
                n_missing += 1
                continue
            if status == "matched":
                n_matched += 1
                continue
            if status == "unresolved":
                dk = ("unresolved", mid, col, ext_val.lower())
                if dk in seen_keys:
                    continue
                seen_keys.add(dk)
                n_unresolved += 1
                rows.append(
                    {
                        "alert_type": "unresolved_code",
                        "severity": "low",
                        "resolution_status": "unresolved",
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
                            f"{dataset_label} {col}='{ext_val}' could not be mapped to a known "
                            f"TCGA/tissue code; verify manually against DepMap '{dm['lineage']} / {dm['disease']}'"
                        ),
                    }
                )
                continue

            # status == "conflicting"
            dk = ("conflicting", mid, col, ext_val.lower())
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            n_conflicting += 1
            rows.append(
                {
                    "alert_type": "annotation_drift",
                    "severity": "high",
                    "resolution_status": "conflicting",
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
            if not dm_pm or not ext_raw:
                continue
            if not ext_pm:
                dk = ("unresolved_pm", mid, col, ext_raw.lower())
                if dk in seen_keys:
                    continue
                seen_keys.add(dk)
                n_unresolved += 1
                rows.append(
                    {
                        "alert_type": "unresolved_code",
                        "severity": "low",
                        "resolution_status": "unresolved",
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
                            f"{dataset_label} {col}='{ext_raw}' could not be normalized to "
                            f"primary/metastatic vs DepMap '{dm['prim_met']}'"
                        ),
                    }
                )
            elif dm_pm != ext_pm:
                dk = ("conflicting_pm", mid, col, ext_pm)
                if dk in seen_keys:
                    continue
                seen_keys.add(dk)
                n_conflicting += 1
                rows.append(
                    {
                        "alert_type": "annotation_drift",
                        "severity": "medium",
                        "resolution_status": "conflicting",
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
        "n_ambiguous_mappings": n_ambiguous,
        "n_unmapped_models": n_unmapped,
        "mapping_rate": round(n_mapped / n_total, 4) if n_total > 0 else 0.0,
        "by_method": by_method,
        "n_matched": n_matched,
        "n_annotation_drift": n_conflicting,
        "n_unresolved_codes": n_unresolved,
        "n_missing_labels": n_missing,
        "tissue_columns_checked": tissue_cols,
        "sample_type_columns_checked": prim_met_cols,
    }
    return rows, coverage


def run_cross_dataset_audit(
    model_df: pd.DataFrame,
    *,
    gdsc_df: pd.DataFrame | None = None,
    ctrp_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit cross-dataset mapping coverage, annotation drift, and PatientID clusters."""
    all_rows: list[dict[str, Any]] = []

    patient_rows, patient_summary = _audit_patient_clusters(model_df)
    all_rows.extend(patient_rows)

    mapping_coverage: dict[str, dict[str, Any]] = {}

    # Support multiple GDSC datasets stacked in gdsc_df (e.g. GDSC1 + GDSC2)
    ext_groups: list[tuple[str, pd.DataFrame]] = []
    for label, ext_df in (("GDSC", gdsc_df), ("CTRP", ctrp_df)):
        if ext_df is None or ext_df.empty:
            continue
        if "dataset" in ext_df.columns:
            ds_vals = (
                ext_df["dataset"].astype("object").fillna("").astype(str).str.strip()
            )
            unique_ds = [d for d in sorted(ds_vals.unique().tolist()) if d]
            if len(unique_ds) > 1:
                for ds_name in unique_ds:
                    ext_groups.append((ds_name, ext_df[ds_vals == ds_name].copy()))
                continue
            elif len(unique_ds) == 1:
                ext_groups.append((unique_ds[0], ext_df))
                continue
        ext_groups.append((label, ext_df))

    for ext_label, ext_df in ext_groups:
        ext_rows, cov = _audit_external_dataset(ext_df, model_df, default_label=ext_label)
        all_rows.extend(ext_rows)
        mapping_coverage[ext_label] = cov

    drift_df = pd.DataFrame(all_rows, columns=_DRIFT_COLUMNS)
    if not drift_df.empty:
        drift_df = drift_df.replace([np.inf, -np.inf], np.nan)
        type_order = {
            "annotation_drift": 0,
            "patient_duplicate_cluster": 1,
            "ambiguous_mapping": 2,
            "unresolved_code": 3,
            "unmapped_model": 4,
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
        by_type = {str(k): int(v) for k, v in drift_df["alert_type"].value_counts().items()}

    stats: dict[str, Any] = {
        "n_models_depmap": int(len(model_df)) if model_df is not None else 0,
        "n_alerts_total": int(len(drift_df)),
        "alerts_by_type": by_type,
        "n_annotation_drift": int(by_type.get("annotation_drift", 0)),
        "n_unresolved_codes": int(by_type.get("unresolved_code", 0)),
        "n_ambiguous_mappings": int(by_type.get("ambiguous_mapping", 0)),
        "n_patient_clusters": patient_summary["n_patient_clusters"],
        "n_models_in_patient_clusters": patient_summary["n_models_in_clusters"],
        "n_patient_clusters_with_conflict": patient_summary["n_clusters_with_conflict"],
        "n_unmapped_models": int(by_type.get("unmapped_model", 0)),
        "mapping_coverage": mapping_coverage,
    }
    return drift_df, stats
