"""M-A: Pan-cancer Lineage & Fusion Concordance Audit.

Cross-checks somatic RNA fusions (e.g., DepMap ``OmicsFusionFiltered.csv``)
against registered cell line annotations (``Model.csv``) using an extensible
YAML catalog of canonical lineage-defining fusions with paralog folding
(e.g., ``SSX2B -> SSX2``, ``SSX4B -> SSX4``).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_ENSEMBL_SUFFIX_RE = re.compile(r"\s*\(ENSG[0-9.]+\)\s*$", re.IGNORECASE)
_FUSION_SPLIT_RE = re.compile(r"(?:::|--)")
_COMMENT_MISID_RE = re.compile(
    r"\b(?:misidentified|contaminated|cross[- ]contaminat|str confirms|not .+ but)\b",
    re.IGNORECASE,
)

_ANNOTATION_COLS = (
    "OncotreeLineage",
    "OncotreePrimaryDisease",
    "OncotreeSubtype",
    "OncotreeCode",
    "DepmapModelType",
)

_SPECIFIC_DISEASE_COLS = (
    "OncotreePrimaryDisease",
    "OncotreeSubtype",
    "OncotreeCode",
    "DepmapModelType",
)

_ALERT_COLUMNS = [
    "alert_type",
    "severity",
    "model_id",
    "cell_line_name",
    "patient_id",
    "rrid",
    "known_misidentified_rrid",
    "public_comment_flag",
    "fusion_group",
    "canonical_fusion",
    "raw_fusion",
    "paralog_folded",
    "ffpm",
    "junction_read_count",
    "spanning_frag_count",
    "observed_lineage",
    "observed_disease",
    "observed_subtype",
    "observed_code",
    "expected_lineages",
    "expected_diseases",
    "public_comments",
    "detail",
]


def _clean_str(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "na", "null"}:
        return ""
    return s


def _normalize_gene(symbol: object, paralog_map: dict[str, str]) -> tuple[str, bool]:
    raw = _clean_str(symbol)
    if not raw:
        return "", False
    cleaned = _ENSEMBL_SUFFIX_RE.sub("", raw).strip().upper()
    folded = paralog_map.get(cleaned)
    if folded and folded != cleaned:
        return folded, True
    return cleaned, False


def _parse_fusion_pair(
    raw_fusion: object,
    left_gene: object,
    right_gene: object,
    paralog_map: dict[str, str],
) -> tuple[str, str, str, bool]:
    """Return (left_norm, right_norm, raw_display, any_paralog_folded)."""
    raw_str = _clean_str(raw_fusion)
    left_raw = ""
    right_raw = ""
    if raw_str:
        parts = _FUSION_SPLIT_RE.split(raw_str, maxsplit=1)
        if len(parts) == 2:
            left_raw, right_raw = parts[0], parts[1]
    if not left_raw:
        left_raw = _clean_str(left_gene)
    if not right_raw:
        right_raw = _clean_str(right_gene)

    left_norm, left_folded = _normalize_gene(left_raw, paralog_map)
    right_norm, right_folded = _normalize_gene(right_raw, paralog_map)
    display = raw_str or (f"{left_raw}::{right_raw}" if left_raw and right_raw else "")
    return left_norm, right_norm, display, (left_folded or right_folded)


def _normalize_pattern_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    return []


def _expand_group_pairs(
    spec: dict[str, Any],
    paralog_map: dict[str, str],
) -> set[str]:
    pairs: set[str] = set()

    # Style 1: explicit list of fusion strings under `fusions` or `pairs`
    for key in ("fusions", "pairs", "canonical_pairs"):
        raw_items = spec.get(key)
        if isinstance(raw_items, (list, tuple)):
            for item in raw_items:
                if isinstance(item, str):
                    l_norm, r_norm, _, _ = _parse_fusion_pair(item, "", "", paralog_map)
                    if l_norm and r_norm:
                        pairs.add(f"{l_norm}::{r_norm}")
                elif isinstance(item, dict):
                    l_norm, r_norm, _, _ = _parse_fusion_pair(
                        item.get("fusion", ""),
                        item.get("left", item.get("partner_5p", "")),
                        item.get("right", item.get("partner_3p", "")),
                        paralog_map,
                    )
                    if l_norm and r_norm:
                        pairs.add(f"{l_norm}::{r_norm}")

    # Style 2: Cartesian product of left_genes x right_genes (multiple alias keys)
    lefts = _normalize_pattern_list(
        spec.get("left_genes")
        or spec.get("partners_5p")
        or spec.get("five_prime")
        or spec.get("left")
    )
    rights = _normalize_pattern_list(
        spec.get("right_genes")
        or spec.get("partners_3p")
        or spec.get("three_prime")
        or spec.get("right")
    )
    if lefts and rights:
        for l_gene in lefts:
            for r_gene in rights:
                l_norm, _ = _normalize_gene(l_gene, paralog_map)
                r_norm, _ = _normalize_gene(r_gene, paralog_map)
                if l_norm and r_norm:
                    pairs.add(f"{l_norm}::{r_norm}")

    return pairs


def _load_fusion_catalog(
    catalog_path: Path,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Load and normalize the YAML canonical fusion catalog.

    Supports flexible top-level layouts:
    - ``paralog_map`` / ``paralog_normalization`` / ``paralogs`` / ``gene_aliases``
    - ``fusions`` / ``fusion_groups`` / ``canonical_fusions`` as either a list
      of group dicts or a mapping of ``group_name -> group_dict``.
    """
    raw = yaml.safe_load(Path(catalog_path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Fusion catalog must be a YAML mapping: {catalog_path}")

    raw_paralogs: dict[str, Any] = {}
    for key in (
        "paralog_map",
        "paralog_normalization",
        "paralogs",
        "gene_aliases",
    ):
        cand = raw.get(key)
        if isinstance(cand, dict):
            raw_paralogs.update(cand)
    paralog_map: dict[str, str] = {
        str(k).strip().upper(): str(v).strip().upper()
        for k, v in raw_paralogs.items()
        if str(k).strip() and str(v).strip()
    }

    raw_groups: Any = None
    for key in ("fusions", "fusion_groups", "canonical_fusions", "groups"):
        if key in raw and raw[key] is not None:
            raw_groups = raw[key]
            break

    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_groups, list):
        for idx, entry in enumerate(raw_groups):
            if not isinstance(entry, dict):
                continue
            name = _clean_str(
                entry.get("id")
                or entry.get("name")
                or entry.get("group")
                or f"group_{idx}"
            )
            items.append((name, entry))
    elif isinstance(raw_groups, dict):
        for name, entry in raw_groups.items():
            if isinstance(entry, dict):
                items.append((str(name).strip(), entry))

    groups: list[dict[str, Any]] = []
    for name, spec in items:
        pairs = _expand_group_pairs(spec, paralog_map)
        if not pairs:
            continue
        expected_lineages = _normalize_pattern_list(
            spec.get("expected_lineages") or spec.get("lineages")
        )
        expected_diseases = _normalize_pattern_list(
            spec.get("expected_diseases")
            or spec.get("expected_subtypes")
            or spec.get("diseases")
            or spec.get("disease_keywords")
            or spec.get("subtypes")
        )
        expected_codes = _normalize_pattern_list(
            spec.get("expected_oncotree_codes")
            or spec.get("expected_codes")
            or spec.get("oncotree_codes")
        )
        # Allow a group to omit expected_lineages and only specify diseases/codes
        check_absent_default = bool(expected_diseases or expected_codes)
        check_absent = bool(
            spec.get("check_expected_absent", spec.get("check_absent", check_absent_default))
        )
        groups.append(
            {
                "name": name,
                "pairs": pairs,
                "expected_lineages": expected_lineages,
                "expected_diseases": expected_diseases,
                "expected_codes": expected_codes,
                "check_absent": check_absent,
                "bidirectional": bool(spec.get("bidirectional", False)),
                "description": _clean_str(spec.get("description", "")),
            }
        )

    return paralog_map, groups


def _matches_any_keyword(text: str, keywords: list[str]) -> bool:
    if not text or not keywords:
        return False
    low = text.lower()
    for kw in keywords:
        kw_low = kw.lower()
        if not kw_low:
            continue
        if len(kw_low) <= 4 and kw_low.isalpha():
            # Short tokens like "OS", "SS", "CML", "AML", "ALL" match whole words
            if re.search(rf"(?<![a-z0-9]){re.escape(kw_low)}(?![a-z0-9])", low):
                return True
        elif kw_low in low:
            return True
    return False


def _matches_code(observed_code: str, expected_codes: list[str]) -> bool:
    if not observed_code or not expected_codes:
        return False
    obs = observed_code.strip().upper()
    return obs in {c.strip().upper() for c in expected_codes if c.strip()}


def _model_matches_group_for_concordance(
    row_meta: dict[str, str],
    group: dict[str, Any],
) -> bool:
    """Return True if a model's annotation is compatible with a fusion group."""
    lineage = row_meta["lineage"]
    disease = row_meta["disease"]
    subtype = row_meta["subtype"]
    code = row_meta["code"]
    model_type = row_meta["model_type"]

    combined_all = " | ".join(
        part for part in (lineage, disease, subtype, code, model_type) if part
    )
    if _matches_any_keyword(lineage, group["expected_lineages"]):
        return True
    if _matches_any_keyword(combined_all, group["expected_lineages"]):
        return True
    if _matches_any_keyword(combined_all, group["expected_diseases"]):
        return True
    if _matches_code(code, group["expected_codes"]) or _matches_code(
        model_type, group["expected_codes"]
    ):
        return True
    return False


def _model_strictly_expects_group(
    row_meta: dict[str, str],
    group: dict[str, Any],
) -> bool:
    """Return True only when specific disease/subtype/code requires the fusion."""
    if not group["check_absent"]:
        return False
    disease_text = " | ".join(
        part
        for part in (
            row_meta["disease"],
            row_meta["subtype"],
            row_meta["code"],
            row_meta["model_type"],
        )
        if part
    )
    if group["expected_diseases"] and _matches_any_keyword(
        disease_text, group["expected_diseases"]
    ):
        return True
    if group["expected_codes"] and (
        _matches_code(row_meta["code"], group["expected_codes"])
        or _matches_code(row_meta["model_type"], group["expected_codes"])
    ):
        return True
    return False


def _safe_float(val: object) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    if math.isinf(f):
        return float("nan")
    return f


def _safe_int_or_nan(val: object) -> float:
    f = _safe_float(val)
    return f


def run_lineage_fusion_audit(
    model_df: pd.DataFrame,
    fusion_df: pd.DataFrame,
    catalog_path: Path,
    *,
    min_ffpm: float = 0.0,
    cellosaurus_misid_rrids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit RNA fusion calls against registered cell line lineage/disease.

    Parameters
    ----------
    model_df:
        DepMap ``Model.csv`` DataFrame (expects ``ModelID`` and OncoTree columns).
    fusion_df:
        DepMap ``OmicsFusionFiltered.csv`` DataFrame (expects ``ModelID`` and
        ``FusionName`` and/or ``LeftGene``/``RightGene``; optional ``FFPM``).
    catalog_path:
        Path to ``config/canonical_fusions.yaml``.
    min_ffpm:
        Minimum ``FFPM`` required for a fusion call to be evaluated.
    cellosaurus_misid_rrids:
        Optional set of known misidentified/contaminated Cellosaurus RRIDs
        (e.g. ``{"CVCL_ZV94"}``).

    Returns
    -------
    alerts_df, stats:
        DataFrame of alerts (``lineage_mismatch``, ``expected_fusion_absent``,
        ``known_misidentified_rrid``) and JSON-safe summary statistics dict.
    """
    paralog_map, groups = _load_fusion_catalog(catalog_path)

    # Index canonical fusion pair -> list of matching catalog groups
    pair_to_groups: dict[str, list[dict[str, Any]]] = {}
    for g in groups:
        for pair in g["pairs"]:
            pair_to_groups.setdefault(pair, []).append(g)
            if g["bidirectional"]:
                left, right = pair.split("::", 1)
                rev = f"{right}::{left}"
                if rev != pair:
                    pair_to_groups.setdefault(rev, []).append(g)

    misid_set = {
        str(r).strip().upper()
        for r in (cellosaurus_misid_rrids or set())
        if _clean_str(r)
    }

    # Build model metadata lookup
    model_meta: dict[str, dict[str, str]] = {}
    if model_df is not None and not model_df.empty and "ModelID" in model_df.columns:
        for _, row in model_df.iterrows():
            mid = _clean_str(row.get("ModelID"))
            if not mid:
                continue
            model_meta[mid] = {
                "model_id": mid,
                "cell_line_name": _clean_str(row.get("CellLineName")),
                "patient_id": _clean_str(row.get("PatientID")),
                "rrid": _clean_str(row.get("RRID")).upper(),
                "lineage": _clean_str(row.get("OncotreeLineage")),
                "disease": _clean_str(row.get("OncotreePrimaryDisease")),
                "subtype": _clean_str(row.get("OncotreeSubtype")),
                "code": _clean_str(row.get("OncotreeCode")),
                "model_type": _clean_str(row.get("DepmapModelType")),
                "public_comments": _clean_str(row.get("PublicComments")),
            }

    # Normalize fusions and aggregate best call per (ModelID, canonical_fusion)
    profiled_models: set[str] = set()
    best_fusions: dict[tuple[str, str], dict[str, Any]] = {}
    model_groups_present: dict[str, set[str]] = {}
    paralog_folded_examples: set[str] = set()
    n_paralog_folded = 0

    if fusion_df is not None and not fusion_df.empty and "ModelID" in fusion_df.columns:
        has_ffpm = "FFPM" in fusion_df.columns
        has_junc = "JunctionReadCount" in fusion_df.columns
        has_span = "SpanningFragCount" in fusion_df.columns
        has_fname = "FusionName" in fusion_df.columns
        has_left = "LeftGene" in fusion_df.columns
        has_right = "RightGene" in fusion_df.columns

        for _, row in fusion_df.iterrows():
            mid = _clean_str(row.get("ModelID"))
            if not mid:
                continue
            profiled_models.add(mid)

            ffpm = _safe_float(row.get("FFPM")) if has_ffpm else float("nan")
            if min_ffpm > 0.0 and (math.isnan(ffpm) or ffpm < min_ffpm):
                continue

            l_norm, r_norm, raw_display, folded = _parse_fusion_pair(
                row.get("FusionName") if has_fname else "",
                row.get("LeftGene") if has_left else "",
                row.get("RightGene") if has_right else "",
                paralog_map,
            )
            if not l_norm or not r_norm:
                continue
            canonical = f"{l_norm}::{r_norm}"
            if folded:
                n_paralog_folded += 1
                if len(paralog_folded_examples) < 25:
                    paralog_folded_examples.add(f"{raw_display} -> {canonical}")

            if canonical not in pair_to_groups:
                continue

            junc = _safe_int_or_nan(row.get("JunctionReadCount")) if has_junc else float("nan")
            span = _safe_int_or_nan(row.get("SpanningFragCount")) if has_span else float("nan")

            for g in pair_to_groups[canonical]:
                model_groups_present.setdefault(mid, set()).add(g["name"])

            key = (mid, canonical)
            prev = best_fusions.get(key)
            prev_ffpm = prev["ffpm"] if prev is not None else float("-inf")
            cand_score = -1.0 if math.isnan(ffpm) else ffpm
            prev_score = -1.0 if math.isnan(prev_ffpm) else prev_ffpm
            if prev is None or cand_score > prev_score:
                best_fusions[key] = {
                    "raw_fusion": raw_display,
                    "paralog_folded": folded,
                    "ffpm": ffpm,
                    "junction_read_count": junc,
                    "spanning_frag_count": span,
                }

    alerts: list[dict[str, Any]] = []
    models_with_mismatch_or_absent: set[str] = set()

    # 1. Lineage mismatches for detected canonical fusions
    for (mid, canonical), call in best_fusions.items():
        meta = model_meta.get(mid)
        if meta is None:
            continue
        matching_groups = pair_to_groups[canonical]
        compatible = any(
            _model_matches_group_for_concordance(meta, g) for g in matching_groups
        )
        if compatible:
            continue

        models_with_mismatch_or_absent.add(mid)
        primary_group = matching_groups[0]
        known_misid = bool(meta["rrid"] and meta["rrid"] in misid_set)
        comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
        exp_lineages = sorted(
            {ln for g in matching_groups for ln in g["expected_lineages"]}
        )
        exp_diseases = sorted(
            {ds for g in matching_groups for ds in g["expected_diseases"]}
        )
        ffpm_txt = (
            f"{call['ffpm']:.4f}"
            if isinstance(call["ffpm"], float) and not math.isnan(call["ffpm"])
            else "NA"
        )
        alerts.append(
            {
                "alert_type": "lineage_mismatch",
                "severity": "high",
                "model_id": mid,
                "cell_line_name": meta["cell_line_name"],
                "patient_id": meta["patient_id"],
                "rrid": meta["rrid"],
                "known_misidentified_rrid": known_misid,
                "public_comment_flag": comment_flag,
                "fusion_group": primary_group["name"],
                "canonical_fusion": canonical,
                "raw_fusion": call["raw_fusion"],
                "paralog_folded": call["paralog_folded"],
                "ffpm": call["ffpm"],
                "junction_read_count": call["junction_read_count"],
                "spanning_frag_count": call["spanning_frag_count"],
                "observed_lineage": meta["lineage"],
                "observed_disease": meta["disease"],
                "observed_subtype": meta["subtype"],
                "observed_code": meta["code"],
                "expected_lineages": "; ".join(exp_lineages),
                "expected_diseases": "; ".join(exp_diseases),
                "public_comments": meta["public_comments"],
                "detail": (
                    f"Detected {canonical} (raw={call['raw_fusion']}, FFPM={ffpm_txt}) "
                    f"in {meta['disease'] or meta['lineage'] or 'unknown'}, "
                    f"expected {'; '.join(exp_diseases or exp_lineages)}"
                ),
            }
        )

    # 2. Expected fusion absent (only for profiled models with specific disease/subtype)
    for mid in sorted(profiled_models):
        meta = model_meta.get(mid)
        if meta is None:
            continue
        present_groups = model_groups_present.get(mid, set())
        for g in groups:
            if not _model_strictly_expects_group(meta, g):
                continue
            if g["name"] in present_groups:
                continue
            models_with_mismatch_or_absent.add(mid)
            known_misid = bool(meta["rrid"] and meta["rrid"] in misid_set)
            comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
            expected_sample = ", ".join(sorted(g["pairs"])[:5])
            alerts.append(
                {
                    "alert_type": "expected_fusion_absent",
                    "severity": "medium",
                    "model_id": mid,
                    "cell_line_name": meta["cell_line_name"],
                    "patient_id": meta["patient_id"],
                    "rrid": meta["rrid"],
                    "known_misidentified_rrid": known_misid,
                    "public_comment_flag": comment_flag,
                    "fusion_group": g["name"],
                    "canonical_fusion": "",
                    "raw_fusion": "",
                    "paralog_folded": False,
                    "ffpm": float("nan"),
                    "junction_read_count": float("nan"),
                    "spanning_frag_count": float("nan"),
                    "observed_lineage": meta["lineage"],
                    "observed_disease": meta["disease"],
                    "observed_subtype": meta["subtype"],
                    "observed_code": meta["code"],
                    "expected_lineages": "; ".join(g["expected_lineages"]),
                    "expected_diseases": "; ".join(g["expected_diseases"]),
                    "public_comments": meta["public_comments"],
                    "detail": (
                        f"Expected canonical fusion group '{g['name']}' "
                        f"({expected_sample}) not detected at FFPM >= {min_ffpm}"
                    ),
                }
            )

    # 3. Known misidentified RRIDs without another alert on the same model
    if misid_set:
        for mid in sorted(model_meta):
            meta = model_meta[mid]
            if not meta["rrid"] or meta["rrid"] not in misid_set:
                continue
            if mid in models_with_mismatch_or_absent:
                continue
            comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
            alerts.append(
                {
                    "alert_type": "known_misidentified_rrid",
                    "severity": "high",
                    "model_id": mid,
                    "cell_line_name": meta["cell_line_name"],
                    "patient_id": meta["patient_id"],
                    "rrid": meta["rrid"],
                    "known_misidentified_rrid": True,
                    "public_comment_flag": comment_flag,
                    "fusion_group": "",
                    "canonical_fusion": "",
                    "raw_fusion": "",
                    "paralog_folded": False,
                    "ffpm": float("nan"),
                    "junction_read_count": float("nan"),
                    "spanning_frag_count": float("nan"),
                    "observed_lineage": meta["lineage"],
                    "observed_disease": meta["disease"],
                    "observed_subtype": meta["subtype"],
                    "observed_code": meta["code"],
                    "expected_lineages": "",
                    "expected_diseases": "",
                    "public_comments": meta["public_comments"],
                    "detail": f"RRID {meta['rrid']} matches known misidentified Cellosaurus list",
                }
            )

    alerts_df = pd.DataFrame(alerts, columns=_ALERT_COLUMNS)
    if not alerts_df.empty:
        alerts_df = alerts_df.replace([np.inf, -np.inf], np.nan)
        sev_order = {"high": 0, "medium": 1, "low": 2}
        type_order = {
            "lineage_mismatch": 0,
            "known_misidentified_rrid": 1,
            "expected_fusion_absent": 2,
        }
        alerts_df["_sev_ord"] = alerts_df["severity"].map(sev_order).fillna(9)
        alerts_df["_type_ord"] = alerts_df["alert_type"].map(type_order).fillna(9)
        alerts_df["_ffpm_ord"] = alerts_df["ffpm"].fillna(-1.0)
        alerts_df = (
            alerts_df.sort_values(
                by=["_sev_ord", "_type_ord", "_ffpm_ord", "model_id", "canonical_fusion"],
                ascending=[True, True, False, True, True],
            )
            .drop(columns=["_sev_ord", "_type_ord", "_ffpm_ord"])
            .reset_index(drop=True)
        )

    by_type: dict[str, int] = {}
    if not alerts_df.empty:
        by_type = {
            str(k): int(v) for k, v in alerts_df["alert_type"].value_counts().items()
        }

    n_known_misid_flagged = int(
        sum(
            1
            for meta in model_meta.values()
            if meta["rrid"] and meta["rrid"] in misid_set
        )
    )

    top_mismatches: list[dict[str, Any]] = []
    if not alerts_df.empty:
        mm = alerts_df[alerts_df["alert_type"] == "lineage_mismatch"].head(20)
        for _, r in mm.iterrows():
            ffpm_val = r["ffpm"]
            top_mismatches.append(
                {
                    "model_id": r["model_id"],
                    "cell_line_name": r["cell_line_name"],
                    "rrid": r["rrid"],
                    "known_misidentified_rrid": bool(r["known_misidentified_rrid"]),
                    "canonical_fusion": r["canonical_fusion"],
                    "raw_fusion": r["raw_fusion"],
                    "ffpm": (
                        None
                        if (isinstance(ffpm_val, float) and math.isnan(ffpm_val))
                        else round(float(ffpm_val), 4)
                    ),
                    "observed_lineage": r["observed_lineage"],
                    "observed_disease": r["observed_disease"],
                    "expected_diseases": r["expected_diseases"],
                    "public_comments": r["public_comments"],
                }
            )

    stats: dict[str, Any] = {
        "n_models_total": int(len(model_meta)),
        "n_models_with_fusions": int(len(profiled_models & set(model_meta))),
        "n_catalog_groups": int(len(groups)),
        "min_ffpm": float(min_ffpm),
        "n_alerts_total": int(len(alerts_df)),
        "alerts_by_type": by_type,
        "n_lineage_mismatch": int(by_type.get("lineage_mismatch", 0)),
        "n_expected_fusion_absent": int(by_type.get("expected_fusion_absent", 0)),
        "n_known_misidentified_rrid": n_known_misid_flagged,
        "n_paralog_folded": int(n_paralog_folded),
        "paralog_folded_examples": sorted(paralog_folded_examples),
        "top_mismatches": top_mismatches,
    }
    return alerts_df, stats
