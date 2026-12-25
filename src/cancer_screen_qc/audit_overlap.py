"""M-D: Cohort Overlap & Data Leakage Audit.

Quantifies effective (non-NaN, finite ``auc``) model overlap and biological
sibling (shared ``PatientID``) leakage across screening cohorts (e.g., PRISM
Primary, PRISM Secondary, GDSC, CTRP) at pan-cancer, lineage, disease, and drug
resolutions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from cancer_screen_qc.loaders import canonical_drug_name, map_to_depmap

_OVERLAP_COLUMNS = [
    "scope",
    "target_cohort",
    "reference_cohort",
    "lineage",
    "disease",
    "drug",
    "n_total",
    "n_reference_total",
    "n_overlap_model_id",
    "n_overlap_patient_aware",
    "n_sibling_only_overlap",
    "overlap_rate_model_id",
    "overlap_rate",
    "n_independent",
    "high_leakage",
]


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "na", "null"}:
        return ""
    return s


def _dataset_label(df: pd.DataFrame, default_label: str) -> str:
    if "dataset" in df.columns:
        vals = df["dataset"].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if not vals.empty:
            return str(vals.mode().iloc[0])
    return default_label


def _extract_effective_models(
    df: pd.DataFrame,
    model_df: pd.DataFrame,
) -> tuple[set[str], dict[str, set[str]]]:
    """Return (all_effective_model_ids, {canonical_drug: effective_model_ids}).

    Only rows with a valid ``ModelID`` and finite non-NaN ``auc`` are counted.
    """
    if df is None or df.empty:
        return set(), {}

    work = df.copy()
    if "depmap_id" in work.columns and "ModelID" not in work.columns:
        work["ModelID"] = work["depmap_id"]
    if "ModelID" not in work.columns:
        work = map_to_depmap(work, model_df)

    if "auc" in work.columns:
        auc = pd.to_numeric(work["auc"], errors="coerce").astype("float64")
        auc = auc.replace([np.inf, -np.inf], np.nan)
        work = work[auc.notna()].copy()

    work["_mid"] = work["ModelID"].map(_clean_str)
    work = work[work["_mid"] != ""].copy()
    if work.empty:
        return set(), {}

    all_ids = set(work["_mid"].tolist())

    drug_col = None
    for cand in ("drug_name", "name"):
        if cand in work.columns:
            drug_col = cand
            break

    by_drug: dict[str, set[str]] = {}
    if drug_col is not None:
        work["_drug"] = work[drug_col].map(canonical_drug_name)
        work = work[work["_drug"] != ""]
        for drug, grp in work.groupby("_drug"):
            by_drug[str(drug)] = set(grp["_mid"].tolist())

    return all_ids, by_drug


def _compute_pair_metrics(
    target_ids: set[str],
    ref_ids: set[str],
    model_to_patient: dict[str, str],
    *,
    high_leakage_threshold: float,
) -> dict[str, Any]:
    n_total = len(target_ids)
    n_ref = len(ref_ids)
    ref_patients = {model_to_patient.get(m, m) for m in ref_ids}

    n_ov_id = len(target_ids & ref_ids)
    n_ov_pat = sum(
        1 for m in target_ids if (m in ref_ids) or (model_to_patient.get(m, m) in ref_patients)
    )
    n_sib_only = n_ov_pat - n_ov_id
    ov_rate_id = round(n_ov_id / n_total, 4) if n_total > 0 else 0.0
    ov_rate_pat = round(n_ov_pat / n_total, 4) if n_total > 0 else 0.0
    n_ind = n_total - n_ov_pat
    high_leak = bool(n_total > 0 and (n_ov_pat / n_total) >= high_leakage_threshold)

    return {
        "n_total": int(n_total),
        "n_reference_total": int(n_ref),
        "n_overlap_model_id": int(n_ov_id),
        "n_overlap_patient_aware": int(n_ov_pat),
        "n_sibling_only_overlap": int(n_sib_only),
        "overlap_rate_model_id": ov_rate_id,
        "overlap_rate": ov_rate_pat,
        "n_independent": int(n_ind),
        "high_leakage": high_leak,
    }


def run_cohort_overlap_audit(
    model_df: pd.DataFrame,
    *,
    prism_primary_ids: set[str] | None = None,
    prism_secondary_df: pd.DataFrame | None = None,
    gdsc_df: pd.DataFrame | None = None,
    ctrp_df: pd.DataFrame | None = None,
    target_drugs: Sequence[str] | None = None,
    high_leakage_threshold: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit effective model overlap and PatientID sibling leakage across cohorts.

    Parameters
    ----------
    model_df:
        DepMap ``Model.csv`` DataFrame containing ``ModelID``, ``PatientID``,
        ``OncotreeLineage``, and ``OncotreePrimaryDisease``.
    prism_primary_ids:
        Pre-deduplication measured ``ModelID`` set from PRISM Primary.
    prism_secondary_df:
        PRISM Secondary dose-response DataFrame (counts finite non-NaN ``auc``).
    gdsc_df:
        GDSC dose-response DataFrame (counts finite non-NaN ``auc``).
    ctrp_df:
        CTRP dose-response DataFrame (counts finite non-NaN ``auc``).
    target_drugs:
        Optional list of drug names to restrict drug-level overlap checks.
    high_leakage_threshold:
        Patient-aware overlap rate threshold for ``high_leakage`` flag (default 0.8).

    Returns
    -------
    overlap_df, stats:
        DataFrame with pan-cancer, lineage, disease, and drug-level overlap
        metrics plus JSON-safe summary statistics dict.
    """
    model_to_patient: dict[str, str] = {}
    model_lineage: dict[str, str] = {}
    model_disease: dict[str, str] = {}
    if model_df is not None and not model_df.empty and "ModelID" in model_df.columns:
        for _, r in model_df.iterrows():
            mid = _clean_str(r.get("ModelID"))
            if not mid:
                continue
            pid = _clean_str(r.get("PatientID"))
            model_to_patient[mid] = pid if pid else mid
            model_lineage[mid] = _clean_str(r.get("OncotreeLineage")) or "Unknown"
            model_disease[mid] = _clean_str(r.get("OncotreePrimaryDisease")) or "Unknown"

    cohorts: dict[str, tuple[set[str], dict[str, set[str]]]] = {}

    if prism_primary_ids:
        cleaned_prim = {_clean_str(m) for m in prism_primary_ids if _clean_str(m)}
        if cleaned_prim:
            cohorts["PRISM_Primary"] = (cleaned_prim, {})

    for default_name, df in (
        ("PRISM_Secondary", prism_secondary_df),
        ("GDSC", gdsc_df),
        ("CTRP", ctrp_df),
    ):
        if df is None or df.empty:
            continue
        label = _dataset_label(df, default_name) if default_name != "PRISM_Secondary" else "PRISM_Secondary"
        ids, by_drug = _extract_effective_models(df, model_df)
        if ids:
            cohorts[label] = (ids, by_drug)

    target_drug_set: set[str] | None = None
    if target_drugs is not None:
        target_drug_set = {
            canonical_drug_name(d) for d in target_drugs if canonical_drug_name(d)
        }

    cohort_names = list(cohorts.keys())
    rows: list[dict[str, Any]] = []

    # Pre-group each cohort's models by lineage and disease
    cohort_by_lineage: dict[str, dict[str, set[str]]] = {}
    cohort_by_disease: dict[str, dict[str, tuple[str, set[str]]]] = {}
    for name, (ids, _) in cohorts.items():
        lin_map: dict[str, set[str]] = {}
        dis_map: dict[str, tuple[str, set[str]]] = {}
        for mid in ids:
            lin = model_lineage.get(mid, "Unknown")
            dis = model_disease.get(mid, "Unknown")
            lin_map.setdefault(lin, set()).add(mid)
            if dis not in dis_map:
                dis_map[dis] = (lin, set())
            dis_map[dis][1].add(mid)
        cohort_by_lineage[name] = lin_map
        cohort_by_disease[name] = dis_map

    for t_name in cohort_names:
        t_ids, t_drugs = cohorts[t_name]
        for r_name in cohort_names:
            if t_name == r_name:
                continue
            r_ids, r_drugs = cohorts[r_name]

            # 1. Pan-cancer
            m = _compute_pair_metrics(
                t_ids, r_ids, model_to_patient, high_leakage_threshold=high_leakage_threshold
            )
            rows.append(
                {
                    "scope": "pan_cancer",
                    "target_cohort": t_name,
                    "reference_cohort": r_name,
                    "lineage": "ALL",
                    "disease": "ALL",
                    "drug": "ALL",
                    **m,
                }
            )

            # 2. Per lineage
            for lin in sorted(cohort_by_lineage[t_name]):
                t_lin_ids = cohort_by_lineage[t_name][lin]
                r_lin_ids = cohort_by_lineage[r_name].get(lin, set())
                m_lin = _compute_pair_metrics(
                    t_lin_ids,
                    r_lin_ids,
                    model_to_patient,
                    high_leakage_threshold=high_leakage_threshold,
                )
                rows.append(
                    {
                        "scope": "lineage",
                        "target_cohort": t_name,
                        "reference_cohort": r_name,
                        "lineage": lin,
                        "disease": "ALL",
                        "drug": "ALL",
                        **m_lin,
                    }
                )

            # 3. Per disease
            for dis in sorted(cohort_by_disease[t_name]):
                lin, t_dis_ids = cohort_by_disease[t_name][dis]
                r_dis_entry = cohort_by_disease[r_name].get(dis)
                r_dis_ids = r_dis_entry[1] if r_dis_entry is not None else set()
                m_dis = _compute_pair_metrics(
                    t_dis_ids,
                    r_dis_ids,
                    model_to_patient,
                    high_leakage_threshold=high_leakage_threshold,
                )
                rows.append(
                    {
                        "scope": "disease",
                        "target_cohort": t_name,
                        "reference_cohort": r_name,
                        "lineage": lin,
                        "disease": dis,
                        "drug": "ALL",
                        **m_dis,
                    }
                )

            # 4. Per drug (when both cohorts have drug-level effective AUC tables)
            if t_drugs and r_drugs:
                common_drugs = sorted(set(t_drugs) & set(r_drugs))
                if target_drug_set is not None:
                    common_drugs = [d for d in common_drugs if d in target_drug_set]
                for drug in common_drugs:
                    m_drug = _compute_pair_metrics(
                        t_drugs[drug],
                        r_drugs[drug],
                        model_to_patient,
                        high_leakage_threshold=high_leakage_threshold,
                    )
                    rows.append(
                        {
                            "scope": "drug",
                            "target_cohort": t_name,
                            "reference_cohort": r_name,
                            "lineage": "ALL",
                            "disease": "ALL",
                            "drug": drug,
                            **m_drug,
                        }
                    )

    overlap_df = pd.DataFrame(rows, columns=_OVERLAP_COLUMNS)
    if not overlap_df.empty:
        overlap_df = overlap_df.replace([np.inf, -np.inf], np.nan)
        scope_order = {"pan_cancer": 0, "lineage": 1, "disease": 2, "drug": 3}
        overlap_df["_sc"] = overlap_df["scope"].map(scope_order).fillna(9)
        overlap_df = (
            overlap_df.sort_values(
                by=["_sc", "target_cohort", "reference_cohort", "overlap_rate", "n_total"],
                ascending=[True, True, True, False, False],
            )
            .drop(columns=["_sc"])
            .reset_index(drop=True)
        )

    cohort_sizes = {
        name: {
            "n_models_effective_auc": int(len(ids)),
            "n_patients": int(len({model_to_patient.get(m, m) for m in ids})),
            "n_drugs_with_auc": int(len(by_drug)),
        }
        for name, (ids, by_drug) in cohorts.items()
    }

    pan_cancer_pairs: list[dict[str, Any]] = []
    high_leakage_examples: list[dict[str, Any]] = []
    n_high_leak = 0
    n_sib_rows = 0

    if not overlap_df.empty:
        n_high_leak = int(overlap_df["high_leakage"].sum())
        n_sib_rows = int((overlap_df["n_sibling_only_overlap"] > 0).sum())

        pc = overlap_df[overlap_df["scope"] == "pan_cancer"]
        for _, r in pc.iterrows():
            pan_cancer_pairs.append(
                {
                    "target_cohort": str(r["target_cohort"]),
                    "reference_cohort": str(r["reference_cohort"]),
                    "n_total": int(r["n_total"]),
                    "n_overlap_model_id": int(r["n_overlap_model_id"]),
                    "n_overlap_patient_aware": int(r["n_overlap_patient_aware"]),
                    "n_sibling_only_overlap": int(r["n_sibling_only_overlap"]),
                    "overlap_rate": float(r["overlap_rate"]),
                    "n_independent": int(r["n_independent"]),
                    "high_leakage": bool(r["high_leakage"]),
                }
            )

        hl = (
            overlap_df[overlap_df["high_leakage"]]
            .sort_values(["overlap_rate", "n_total"], ascending=[False, False])
            .head(20)
        )
        for _, r in hl.iterrows():
            high_leakage_examples.append(
                {
                    "scope": str(r["scope"]),
                    "target_cohort": str(r["target_cohort"]),
                    "reference_cohort": str(r["reference_cohort"]),
                    "lineage": str(r["lineage"]),
                    "disease": str(r["disease"]),
                    "drug": str(r["drug"]),
                    "n_total": int(r["n_total"]),
                    "n_overlap_patient_aware": int(r["n_overlap_patient_aware"]),
                    "overlap_rate": float(r["overlap_rate"]),
                    "n_independent": int(r["n_independent"]),
                }
            )

    stats: dict[str, Any] = {
        "cohort_sizes": cohort_sizes,
        "high_leakage_threshold": float(high_leakage_threshold),
        "n_rows": int(len(overlap_df)),
        "n_high_leakage_pairs": n_high_leak,
        "n_sibling_only_overlap_rows": n_sib_rows,
        "pan_cancer_pairs": pan_cancer_pairs,
        "high_leakage_examples": high_leakage_examples,
    }
    return overlap_df, stats
