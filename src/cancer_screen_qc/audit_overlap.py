"""M-D: Cohort Overlap & Data Leakage Audit.

Hardening notes:
- **P2-9**: Computes BOTH ``n_overlap_patient_global`` (against the full reference
  cohort, catching cross-disease/cross-lineage sibling leakage) and
  ``n_overlap_patient_stratum`` (within the same stratum).
- **P2-10**: Keys disease rows deterministically by ``(lineage, disease)`` and adds
  ``scope == "subtype"`` keyed by ``(lineage, disease, subtype)``.
- **P2-11**: Tracks ``n_unmapped_external_models`` and PRISM Primary
  ``n_models_measured_any_finite`` vs ``n_models_matched_to_model``.
- **P2-12**: Requires a valid ``auc`` column on drug-response screen DataFrames;
  marks ``status = "missing_auc_column"`` and skips instead of silently counting
  all rows as valid.
- **P2-13**: Adds ``small_sample_flag`` (``n_total < 5``); ``high_leakage`` requires
  ``overlap_rate >= high_leakage_threshold and n_total >= 5``.
- **P2-14**: Outputs ``n_nonoverlap_models``, ``n_nonoverlap_patients``, and
  ``n_unresolved_patient_ids`` (keeping ``n_independent`` as a backward-compatible
  alias for ``n_nonoverlap_models``).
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
    "subtype",
    "drug",
    "n_total",
    "n_reference_total",
    "n_overlap_model_id",
    "n_overlap_model_id_global",
    "n_overlap_patient_stratum",
    "n_overlap_patient_global",
    "n_overlap_patient_aware",
    "n_sibling_only_stratum",
    "n_sibling_only_global",
    "n_sibling_only_overlap",
    "n_cross_stratum_sibling_overlap",
    "overlap_rate_model_id",
    "overlap_rate_stratum",
    "overlap_rate_global",
    "overlap_rate",
    "n_nonoverlap_models",
    "n_nonoverlap_patients",
    "n_unresolved_patient_ids",
    "n_independent",
    "small_sample_flag",
    "high_leakage_same_drug",
    "high_leakage_any_drug_screen",
    "high_leakage",
]


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if s.lower() in {"nan", "none", "na", "null"}:
        return ""
    return s


def _extract_effective_models(
    df: pd.DataFrame,
    model_df: pd.DataFrame,
) -> tuple[set[str], dict[str, set[str]], dict[str, Any]]:
    """Return ``(all_effective_model_ids, {canonical_drug: ids}, meta)``."""
    meta: dict[str, Any] = {
        "status": "ok",
        "measurement_definition": "finite_non_nan_auc",
        "n_unmapped_external_models": 0,
        "n_ambiguous_external_models": 0,
        "n_rows_missing_or_nonfinite_auc": 0,
    }
    if df is None or df.empty:
        meta["status"] = "empty"
        return set(), {}, meta

    # P2-12: Require valid `auc` column for drug-response DataFrames
    if "auc" not in df.columns:
        meta["status"] = "missing_auc_column"
        return set(), {}, meta

    work = df.copy()
    if "depmap_id" in work.columns and "ModelID" not in work.columns:
        work["ModelID"] = work["depmap_id"]
    if "ModelID" not in work.columns:
        work = map_to_depmap(work, model_df)

    # Track unmapped/ambiguous external cell lines before filtering
    raw_mid = work["ModelID"].map(_clean_str)
    method_s = (
        work["map_method"].map(_clean_str)
        if "map_method" in work.columns
        else pd.Series("", index=work.index, dtype="object")
    )
    name_col = next((c for c in ("cell_line_name", "ccle_name", "sanger_model_id") if c in work.columns), None)
    if name_col is not None:
        ext_keys = work[name_col].map(_clean_str)
        ambig_mask = method_s.str.startswith("ambiguous_")
        unmap_mask = (raw_mid == "") & (~ambig_mask)
        meta["n_ambiguous_external_models"] = int(ext_keys[ambig_mask].nunique())
        meta["n_unmapped_external_models"] = int(ext_keys[unmap_mask].nunique())

    auc = pd.to_numeric(work["auc"], errors="coerce").astype("float64")
    auc = auc.replace([np.inf, -np.inf], np.nan)
    meta["n_rows_missing_or_nonfinite_auc"] = int(auc.isna().sum())
    work = work[auc.notna()].copy()

    work["_mid"] = work["ModelID"].map(_clean_str)
    work = work[work["_mid"] != ""].copy()
    if work.empty:
        meta["status"] = "no_valid_auc_rows"
        return set(), {}, meta

    all_ids = set(work["_mid"].tolist())

    drug_col = next((c for c in ("drug_name", "name") if c in work.columns), None)
    by_drug: dict[str, set[str]] = {}
    if drug_col is not None:
        work["_drug"] = work[drug_col].map(canonical_drug_name)
        work = work[work["_drug"] != ""]
        for drug, grp in work.groupby("_drug"):
            by_drug[str(drug)] = set(grp["_mid"].tolist())

    return all_ids, by_drug, meta


def _compute_pair_metrics(
    target_ids: set[str],
    ref_stratum_ids: set[str],
    ref_global_ids: set[str],
    model_to_real_patient: dict[str, str],
    *,
    high_leakage_threshold: float,
    is_drug_scope: bool = False,
) -> dict[str, Any]:
    """Compute model-ID, stratum-patient, and global-patient overlap metrics."""
    n_total = len(target_ids)
    n_ref = len(ref_stratum_ids)

    def _pid(mid: str) -> str:
        return model_to_real_patient.get(mid, mid)

    ref_stratum_patients = {_pid(m) for m in ref_stratum_ids}
    ref_global_patients = {_pid(m) for m in ref_global_ids}

    n_ov_id = len(target_ids & ref_stratum_ids)
    n_ov_id_global = len(target_ids & ref_global_ids)
    n_ov_stratum = sum(
        1 for m in target_ids if (m in ref_stratum_ids) or (_pid(m) in ref_stratum_patients)
    )
    n_ov_global = sum(
        1 for m in target_ids if (m in ref_global_ids) or (_pid(m) in ref_global_patients)
    )
    n_sib_stratum = n_ov_stratum - n_ov_id
    n_sib_global = n_ov_global - n_ov_id_global
    n_sib_only = n_sib_stratum if is_drug_scope else n_sib_global
    n_cross_stratum = n_ov_global - n_ov_stratum

    ov_rate_id = round(n_ov_id / n_total, 4) if n_total > 0 else 0.0
    ov_rate_stratum = round(n_ov_stratum / n_total, 4) if n_total > 0 else 0.0
    ov_rate_global = round(n_ov_global / n_total, 4) if n_total > 0 else 0.0
    ov_rate = ov_rate_stratum if is_drug_scope else ov_rate_global

    nonoverlap_models = {
        m for m in target_ids if (m not in ref_global_ids) and (_pid(m) not in ref_global_patients)
    }
    n_nonoverlap_models = len(nonoverlap_models)
    n_unresolved_pids = sum(1 for m in target_ids if m not in model_to_real_patient)
    nonoverlap_real_patients = {
        model_to_real_patient[m] for m in nonoverlap_models if m in model_to_real_patient
    }
    n_nonoverlap_patients = len(nonoverlap_real_patients)

    small_sample = bool(n_total < 5)
    high_leak_same_drug = bool(
        is_drug_scope and n_total >= 5 and (n_ov_stratum / n_total) >= high_leakage_threshold
    )
    high_leak_any_screen = bool(
        n_total >= 5 and (n_ov_global / n_total) >= high_leakage_threshold
    )
    high_leak = high_leak_same_drug if is_drug_scope else high_leak_any_screen

    return {
        "n_total": int(n_total),
        "n_reference_total": int(n_ref),
        "n_overlap_model_id": int(n_ov_id),
        "n_overlap_model_id_global": int(n_ov_id_global),
        "n_overlap_patient_stratum": int(n_ov_stratum),
        "n_overlap_patient_global": int(n_ov_global),
        "n_overlap_patient_aware": int(n_ov_global),
        "n_sibling_only_stratum": int(n_sib_stratum),
        "n_sibling_only_global": int(n_sib_global),
        "n_sibling_only_overlap": int(n_sib_only),
        "n_cross_stratum_sibling_overlap": int(n_cross_stratum),
        "overlap_rate_model_id": ov_rate_id,
        "overlap_rate_stratum": ov_rate_stratum,
        "overlap_rate_global": ov_rate_global,
        "overlap_rate": ov_rate,
        "n_nonoverlap_models": int(n_nonoverlap_models),
        "n_nonoverlap_patients": int(n_nonoverlap_patients),
        "n_unresolved_patient_ids": int(n_unresolved_pids),
        "n_independent": int(n_nonoverlap_models),  # backward-compatible alias
        "small_sample_flag": small_sample,
        "high_leakage_same_drug": high_leak_same_drug,
        "high_leakage_any_drug_screen": high_leak_any_screen,
        "high_leakage": high_leak,
    }


def run_cohort_overlap_audit(
    model_df: pd.DataFrame,
    *,
    prism_primary_ids: set[str] | None = None,
    prism_primary_summary: dict[str, Any] | None = None,
    prism_secondary_df: pd.DataFrame | None = None,
    gdsc_df: pd.DataFrame | None = None,
    ctrp_df: pd.DataFrame | None = None,
    target_drugs: Sequence[str] | None = None,
    high_leakage_threshold: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit effective model overlap and PatientID sibling leakage across cohorts."""
    model_to_real_patient: dict[str, str] = {}
    model_lineage: dict[str, str] = {}
    model_disease: dict[str, str] = {}
    model_subtype: dict[str, str] = {}
    known_model_ids: set[str] = set()

    if model_df is not None and not model_df.empty and "ModelID" in model_df.columns:
        for _, r in model_df.iterrows():
            mid = _clean_str(r.get("ModelID"))
            if not mid:
                continue
            known_model_ids.add(mid)
            pid = _clean_str(r.get("PatientID"))
            if pid:
                model_to_real_patient[mid] = pid
            model_lineage[mid] = _clean_str(r.get("OncotreeLineage")) or "Unknown"
            model_disease[mid] = _clean_str(r.get("OncotreePrimaryDisease")) or "Unknown"
            model_subtype[mid] = _clean_str(r.get("OncotreeSubtype")) or "Unknown"

    cohorts: dict[str, tuple[set[str], dict[str, set[str]]]] = {}
    cohort_meta: dict[str, dict[str, Any]] = {}
    skipped_cohorts: dict[str, str] = {}

    if prism_primary_ids or prism_primary_summary:
        raw_prim = (
            set(prism_primary_summary.get("measured_ids", set()))
            if prism_primary_summary and prism_primary_summary.get("measured_ids")
            else set(prism_primary_ids or set())
        )
        cleaned_prim = {_clean_str(m) for m in raw_prim if _clean_str(m)}
        matched_prim = (
            {m for m in cleaned_prim if m in known_model_ids}
            if known_model_ids
            else cleaned_prim
        )
        if matched_prim:
            cohorts["PRISM_Primary"] = (matched_prim, {})
            cohort_meta["PRISM_Primary"] = {
                "status": "ok",
                "measurement_definition": "any_finite_value",
                "n_models_measured_any_finite": int(
                    prism_primary_summary["n_measured_total"]
                    if prism_primary_summary and "n_measured_total" in prism_primary_summary
                    else len(cleaned_prim)
                ),
                "n_models_matched_to_model": int(len(matched_prim)),
                "n_unmapped_external_models": int(len(cleaned_prim - matched_prim)),
                "n_ambiguous_external_models": 0,
            }

    for default_name, df in (
        ("PRISM_Secondary", prism_secondary_df),
        ("GDSC", gdsc_df),
        ("CTRP", ctrp_df),
    ):
        if df is None or df.empty:
            continue
        if default_name != "PRISM_Secondary" and "dataset" in df.columns:
            ds_vals = df["dataset"].astype("object").fillna("").astype(str).str.strip()
            unique_ds = [d for d in sorted(ds_vals.unique().tolist()) if d]
            sub_items = (
                [(d, df[ds_vals == d]) for d in unique_ds]
                if len(unique_ds) > 1
                else [(unique_ds[0] if unique_ds else default_name, df)]
            )
        else:
            sub_items = [(default_name, df)]

        for label, sub_df in sub_items:
            ids, by_drug, meta = _extract_effective_models(sub_df, model_df)
            if ids:
                cohorts[label] = (ids, by_drug)
                cohort_meta[label] = meta
            else:
                skipped_cohorts[label] = meta.get("status", "empty")

    target_drug_set: set[str] | None = None
    if target_drugs is not None:
        target_drug_set = {
            canonical_drug_name(d) for d in target_drugs if canonical_drug_name(d)
        }

    cohort_names = list(cohorts.keys())
    rows: list[dict[str, Any]] = []

    # P2-10: Deterministic strata keys
    cohort_by_lineage: dict[str, dict[str, set[str]]] = {}
    cohort_by_disease: dict[str, dict[tuple[str, str], set[str]]] = {}
    cohort_by_subtype: dict[str, dict[tuple[str, str, str], set[str]]] = {}

    for name, (ids, _) in cohorts.items():
        lin_map: dict[str, set[str]] = {}
        dis_map: dict[tuple[str, str], set[str]] = {}
        sub_map: dict[tuple[str, str, str], set[str]] = {}
        for mid in sorted(ids):
            lin = model_lineage.get(mid, "Unknown")
            dis = model_disease.get(mid, "Unknown")
            sub = model_subtype.get(mid, "Unknown")
            lin_map.setdefault(lin, set()).add(mid)
            dis_map.setdefault((lin, dis), set()).add(mid)
            sub_map.setdefault((lin, dis, sub), set()).add(mid)
        cohort_by_lineage[name] = lin_map
        cohort_by_disease[name] = dis_map
        cohort_by_subtype[name] = sub_map

    for t_name in cohort_names:
        t_ids, t_drugs = cohorts[t_name]
        for r_name in cohort_names:
            if t_name == r_name:
                continue
            r_ids, r_drugs = cohorts[r_name]

            # 1. Pan-cancer
            m = _compute_pair_metrics(
                t_ids,
                r_ids,
                r_ids,
                model_to_real_patient,
                high_leakage_threshold=high_leakage_threshold,
            )
            rows.append(
                {
                    "scope": "pan_cancer",
                    "target_cohort": t_name,
                    "reference_cohort": r_name,
                    "lineage": "ALL",
                    "disease": "ALL",
                    "subtype": "ALL",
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
                    r_ids,
                    model_to_real_patient,
                    high_leakage_threshold=high_leakage_threshold,
                )
                rows.append(
                    {
                        "scope": "lineage",
                        "target_cohort": t_name,
                        "reference_cohort": r_name,
                        "lineage": lin,
                        "disease": "ALL",
                        "subtype": "ALL",
                        "drug": "ALL",
                        **m_lin,
                    }
                )

            # 3. Per (lineage, disease)
            for lin, dis in sorted(cohort_by_disease[t_name]):
                t_dis_ids = cohort_by_disease[t_name][(lin, dis)]
                r_dis_ids = cohort_by_disease[r_name].get((lin, dis), set())
                m_dis = _compute_pair_metrics(
                    t_dis_ids,
                    r_dis_ids,
                    r_ids,
                    model_to_real_patient,
                    high_leakage_threshold=high_leakage_threshold,
                )
                rows.append(
                    {
                        "scope": "disease",
                        "target_cohort": t_name,
                        "reference_cohort": r_name,
                        "lineage": lin,
                        "disease": dis,
                        "subtype": "ALL",
                        "drug": "ALL",
                        **m_dis,
                    }
                )

            # 4. Per (lineage, disease, subtype)
            for lin, dis, sub in sorted(cohort_by_subtype[t_name]):
                t_sub_ids = cohort_by_subtype[t_name][(lin, dis, sub)]
                r_sub_ids = cohort_by_subtype[r_name].get((lin, dis, sub), set())
                m_sub = _compute_pair_metrics(
                    t_sub_ids,
                    r_sub_ids,
                    r_ids,
                    model_to_real_patient,
                    high_leakage_threshold=high_leakage_threshold,
                )
                rows.append(
                    {
                        "scope": "subtype",
                        "target_cohort": t_name,
                        "reference_cohort": r_name,
                        "lineage": lin,
                        "disease": dis,
                        "subtype": sub,
                        "drug": "ALL",
                        **m_sub,
                    }
                )

            # 5. Per drug (when both cohorts have drug-level effective AUC tables)
            if t_drugs and r_drugs:
                common_drugs = sorted(set(t_drugs) & set(r_drugs))
                if target_drug_set is not None:
                    common_drugs = [d for d in common_drugs if d in target_drug_set]
                for drug in common_drugs:
                    m_drug = _compute_pair_metrics(
                        t_drugs[drug],
                        r_drugs[drug],
                        r_ids,
                        model_to_real_patient,
                        high_leakage_threshold=high_leakage_threshold,
                        is_drug_scope=True,
                    )
                    rows.append(
                        {
                            "scope": "drug",
                            "target_cohort": t_name,
                            "reference_cohort": r_name,
                            "lineage": "ALL",
                            "disease": "ALL",
                            "subtype": "ALL",
                            "drug": drug,
                            **m_drug,
                        }
                    )

    overlap_df = pd.DataFrame(rows, columns=_OVERLAP_COLUMNS)
    if not overlap_df.empty:
        overlap_df = overlap_df.replace([np.inf, -np.inf], np.nan)
        scope_order = {"pan_cancer": 0, "lineage": 1, "disease": 2, "subtype": 3, "drug": 4}
        overlap_df["_sc"] = overlap_df["scope"].map(scope_order).fillna(9)
        overlap_df = (
            overlap_df.sort_values(
                by=["_sc", "target_cohort", "reference_cohort", "overlap_rate", "n_total", "lineage", "disease", "subtype", "drug"],
                ascending=[True, True, True, False, False, True, True, True, True],
            )
            .drop(columns=["_sc"])
            .reset_index(drop=True)
        )

    cohort_sizes: dict[str, dict[str, Any]] = {}
    for name, (ids, by_drug) in cohorts.items():
        cm = cohort_meta.get(name, {})
        real_pts = {model_to_real_patient[m] for m in ids if m in model_to_real_patient}
        n_unresolved = sum(1 for m in ids if m not in model_to_real_patient)
        entry: dict[str, Any] = {
            "n_models_effective_auc": int(len(ids)),
            "n_models_matched_to_model": int(len(ids)),
            "n_patients": int(len(real_pts)),
            "n_unresolved_patient_ids": int(n_unresolved),
            "n_drugs_with_auc": int(len(by_drug)),
            "n_unmapped_external_models": int(cm.get("n_unmapped_external_models", 0)),
            "n_ambiguous_external_models": int(cm.get("n_ambiguous_external_models", 0)),
            "measurement_definition": cm.get("measurement_definition", "finite_non_nan_auc"),
        }
        if "n_models_measured_any_finite" in cm:
            entry["n_models_measured_any_finite"] = int(cm["n_models_measured_any_finite"])
        cohort_sizes[name] = entry

    pan_cancer_pairs: list[dict[str, Any]] = []
    high_leakage_examples: list[dict[str, Any]] = []
    n_high_leak = 0
    n_small_sample = 0
    n_sib_rows = 0
    n_cross_stratum_rows = 0

    if not overlap_df.empty:
        n_high_leak = int(overlap_df["high_leakage"].sum())
        n_small_sample = int(overlap_df["small_sample_flag"].sum())
        n_sib_rows = int((overlap_df["n_sibling_only_overlap"] > 0).sum())
        n_cross_stratum_rows = int((overlap_df["n_cross_stratum_sibling_overlap"] > 0).sum())

        pc = overlap_df[overlap_df["scope"] == "pan_cancer"]
        for _, r in pc.iterrows():
            pan_cancer_pairs.append(
                {
                    "target_cohort": str(r["target_cohort"]),
                    "reference_cohort": str(r["reference_cohort"]),
                    "n_total": int(r["n_total"]),
                    "n_overlap_model_id": int(r["n_overlap_model_id"]),
                    "n_overlap_patient_stratum": int(r["n_overlap_patient_stratum"]),
                    "n_overlap_patient_global": int(r["n_overlap_patient_global"]),
                    "n_sibling_only_overlap": int(r["n_sibling_only_overlap"]),
                    "overlap_rate": float(r["overlap_rate"]),
                    "n_nonoverlap_models": int(r["n_nonoverlap_models"]),
                    "n_nonoverlap_patients": int(r["n_nonoverlap_patients"]),
                    "n_unresolved_patient_ids": int(r["n_unresolved_patient_ids"]),
                    "n_independent": int(r["n_independent"]),
                    "small_sample_flag": bool(r["small_sample_flag"]),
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
                    "subtype": str(r["subtype"]),
                    "drug": str(r["drug"]),
                    "n_total": int(r["n_total"]),
                    "n_overlap_patient_global": int(r["n_overlap_patient_global"]),
                    "n_overlap_patient_stratum": int(r["n_overlap_patient_stratum"]),
                    "overlap_rate": float(r["overlap_rate"]),
                    "n_nonoverlap_models": int(r["n_nonoverlap_models"]),
                    "n_nonoverlap_patients": int(r["n_nonoverlap_patients"]),
                }
            )

    stats: dict[str, Any] = {
        "cohort_sizes": cohort_sizes,
        "skipped_cohorts": skipped_cohorts,
        "high_leakage_threshold": float(high_leakage_threshold),
        "min_n_for_high_leakage": 5,
        "n_rows": int(len(overlap_df)),
        "n_high_leakage_pairs": n_high_leak,
        "n_small_sample_rows": n_small_sample,
        "n_sibling_only_overlap_rows": n_sib_rows,
        "n_cross_stratum_sibling_rows": n_cross_stratum_rows,
        "pan_cancer_pairs": pan_cancer_pairs,
        "high_leakage_examples": high_leakage_examples,
    }
    return overlap_df, stats
