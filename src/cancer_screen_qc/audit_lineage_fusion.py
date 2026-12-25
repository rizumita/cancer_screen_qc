"""M-A: Pan-cancer Lineage & Fusion Concordance Audit.

Cross-checks somatic RNA fusions (e.g., DepMap ``OmicsFusionFiltered.csv``)
against registered cell line annotations (``Model.csv``) using an extensible
YAML catalog of canonical lineage-defining fusions with paralog folding
(e.g., ``SSX2B -> SSX2``, ``SSX4B -> SSX4``).

Hardening notes:
- Prioritizes ``expected_diseases`` / ``expected_codes`` over ``expected_lineages``
  whenever ``expected_diseases`` is non-empty and the model carries a disease/subtype
  annotation (distinguishing ``same_lineage_disease_mismatch`` from
  ``cross_lineage_mismatch``).
- Honors YAML ``specificity``: ``"high"`` emits ``lineage_mismatch`` (``severity="high"``);
  ``"moderate"`` / ``"low"`` emits ``unusual_fusion_context`` (``severity="medium"``).
- Respects ``excluded_lineages`` when evaluating ``expected_fusion_absent`` and
  labels absence as ``not_detected_in_filtered_calls``.
- Defaults ``check_expected_absent`` to ``False`` when omitted in YAML and raises
  ``ValueError`` on malformed catalog groups.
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

_VALID_SPECIFICITIES = {"high", "moderate", "low"}

_ALERT_COLUMNS = [
    "alert_type",
    "severity",
    "specificity",
    "mismatch_scope",
    "detection_status",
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
    "excluded_lineages",
    "public_comments",
    "detail",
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
    """Return ``(left_norm, right_norm, raw_display, any_paralog_folded)``."""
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


def _normalize_pattern_list(value: object, *, field_name: str = "pattern") -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            if not isinstance(item, (str, int, float)):
                raise ValueError(f"Invalid entry in '{field_name}': {item!r}")
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    raise ValueError(f"Expected string or list for '{field_name}', got {type(value).__name__}")


def _expand_group_pairs(
    spec: dict[str, Any],
    paralog_map: dict[str, str],
    *,
    group_name: str,
) -> set[str]:
    pairs: set[str] = set()

    for key in ("fusions", "pairs", "canonical_pairs"):
        if key not in spec or spec[key] is None:
            continue
        raw_items = spec[key]
        if not isinstance(raw_items, (list, tuple)):
            raise ValueError(
                f"Fusion group '{group_name}' field '{key}' must be a list, got {type(raw_items).__name__}"
            )
        for item in raw_items:
            if isinstance(item, str):
                l_norm, r_norm, _, _ = _parse_fusion_pair(item, "", "", paralog_map)
                if not (l_norm and r_norm):
                    raise ValueError(
                        f"Fusion group '{group_name}' contains malformed fusion string: {item!r}"
                    )
                pairs.add(f"{l_norm}::{r_norm}")
            elif isinstance(item, dict):
                l_norm, r_norm, _, _ = _parse_fusion_pair(
                    item.get("fusion", ""),
                    item.get("left", item.get("partner_5p", "")),
                    item.get("right", item.get("partner_3p", "")),
                    paralog_map,
                )
                if not (l_norm and r_norm):
                    raise ValueError(
                        f"Fusion group '{group_name}' contains malformed fusion dict: {item!r}"
                    )
                pairs.add(f"{l_norm}::{r_norm}")
            else:
                raise ValueError(
                    f"Fusion group '{group_name}' field '{key}' has invalid item: {item!r}"
                )

    lefts = _normalize_pattern_list(
        spec.get("left_genes")
        or spec.get("partners_5p")
        or spec.get("five_prime")
        or spec.get("left"),
        field_name=f"{group_name}.left_genes",
    )
    rights = _normalize_pattern_list(
        spec.get("right_genes")
        or spec.get("partners_3p")
        or spec.get("three_prime")
        or spec.get("right"),
        field_name=f"{group_name}.right_genes",
    )
    if bool(lefts) != bool(rights):
        raise ValueError(
            f"Fusion group '{group_name}' must specify both left_genes and right_genes"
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
    """Load and strictly validate the YAML canonical fusion catalog."""
    raw = yaml.safe_load(Path(catalog_path).read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Fusion catalog is empty: {catalog_path}")
    if not isinstance(raw, dict):
        raise ValueError(f"Fusion catalog must be a YAML mapping: {catalog_path}")

    raw_paralogs: dict[str, Any] = {}
    for key in ("paralog_map", "paralog_normalization", "paralogs", "gene_aliases"):
        cand = raw.get(key)
        if cand is not None and not isinstance(cand, dict):
            raise ValueError(f"Catalog field '{key}' must be a mapping in {catalog_path}")
        if isinstance(cand, dict):
            raw_paralogs.update(cand)
    paralog_map: dict[str, str] = {
        str(k).strip().upper(): str(v).strip().upper()
        for k, v in raw_paralogs.items()
        if str(k).strip() and str(v).strip()
    }

    raw_groups: Any = None
    for key in ("fusion_groups", "fusions", "canonical_fusions", "groups"):
        if key in raw and raw[key] is not None:
            raw_groups = raw[key]
            break

    if raw_groups is None:
        raise ValueError(
            f"Fusion catalog missing 'fusion_groups' (or 'fusions') section: {catalog_path}"
        )

    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_groups, list):
        for idx, entry in enumerate(raw_groups):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Fusion group at index {idx} must be a mapping, got {type(entry).__name__}"
                )
            name = _clean_str(entry.get("id") or entry.get("name") or entry.get("group"))
            if not name:
                name = f"group_{idx}"
            items.append((name, entry))
    elif isinstance(raw_groups, dict):
        for name, entry in raw_groups.items():
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Fusion group '{name}' must be a mapping, got {type(entry).__name__}"
                )
            items.append((str(name).strip(), entry))
    else:
        raise ValueError(
            f"Catalog 'fusion_groups' must be a list or mapping, got {type(raw_groups).__name__}"
        )

    groups: list[dict[str, Any]] = []
    for name, spec in items:
        pairs = _expand_group_pairs(spec, paralog_map, group_name=name)
        if not pairs:
            raise ValueError(f"Fusion group '{name}' defines no valid fusion pairs")

        expected_lineages = _normalize_pattern_list(
            spec.get("expected_lineages") or spec.get("lineages"),
            field_name=f"{name}.expected_lineages",
        )
        expected_diseases = _normalize_pattern_list(
            spec.get("expected_diseases")
            or spec.get("expected_subtypes")
            or spec.get("diseases")
            or spec.get("disease_keywords")
            or spec.get("subtypes"),
            field_name=f"{name}.expected_diseases",
        )
        expected_codes = _normalize_pattern_list(
            spec.get("expected_oncotree_codes")
            or spec.get("expected_codes")
            or spec.get("oncotree_codes"),
            field_name=f"{name}.expected_codes",
        )
        excluded_lineages = _normalize_pattern_list(
            spec.get("excluded_lineages"),
            field_name=f"{name}.excluded_lineages",
        )
        if not (expected_lineages or expected_diseases or expected_codes):
            raise ValueError(
                f"Fusion group '{name}' must specify at least one of expected_lineages, expected_diseases, or expected_codes"
            )

        # P3-10: Default check_expected_absent to False unless explicitly enabled
        check_absent_raw = spec.get("check_expected_absent", spec.get("check_absent", False))
        if not isinstance(check_absent_raw, bool):
            raise ValueError(
                f"Fusion group '{name}' field 'check_expected_absent' must be boolean, got {check_absent_raw!r}"
            )

        specificity = _clean_str(spec.get("specificity", "high")).lower() or "high"
        if specificity not in _VALID_SPECIFICITIES:
            raise ValueError(
                f"Fusion group '{name}' has invalid specificity '{specificity}' "
                f"(expected one of {sorted(_VALID_SPECIFICITIES)})"
            )

        groups.append(
            {
                "name": name,
                "pairs": pairs,
                "expected_lineages": expected_lineages,
                "expected_diseases": expected_diseases,
                "expected_codes": expected_codes,
                "excluded_lineages": excluded_lineages,
                "check_absent": check_absent_raw,
                "specificity": specificity,
                "bidirectional": bool(spec.get("bidirectional", False)),
                "description": _clean_str(spec.get("description") or spec.get("notes") or ""),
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


def _evaluate_group_concordance(
    row_meta: dict[str, str],
    group: dict[str, Any],
) -> tuple[bool, str]:
    """Evaluate model vs fusion group concordance.

    Returns ``(is_concordant, mismatch_scope)``.
    ``mismatch_scope`` is ``""`` when concordant, or one of:
    - ``"same_lineage_disease_mismatch"``
    - ``"cross_lineage_mismatch"``

    P1-4: Whenever ``expected_diseases`` (or ``expected_codes``) is non-empty AND
    the model carries a disease/subtype/code annotation, disease/code match is
    required rather than falling back to ``expected_lineages``.
    """
    lineage = row_meta["lineage"]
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
    has_disease_label = bool(disease_text)
    lineage_match = _matches_any_keyword(lineage, group["expected_lineages"])

    if (group["expected_diseases"] or group["expected_codes"]) and has_disease_label:
        disease_match = _matches_any_keyword(disease_text, group["expected_diseases"])
        code_match = _matches_code(row_meta["code"], group["expected_codes"]) or _matches_code(
            row_meta["model_type"], group["expected_codes"]
        )
        if disease_match or code_match:
            return True, ""
        scope = "same_lineage_disease_mismatch" if lineage_match else "cross_lineage_mismatch"
        return False, scope

    # Fallback to lineage only when expected_diseases is empty OR model lacks disease label
    if lineage_match:
        return True, ""
    return False, "cross_lineage_mismatch"


def _model_strictly_expects_group(
    row_meta: dict[str, str],
    group: dict[str, Any],
) -> bool:
    """Return True only when specific disease/subtype/code requires the fusion."""
    if not group["check_absent"]:
        return False
    # P2-4: Respect excluded_lineages (e.g. CNS/Brain PNET excluded from ewing_ets absent check)
    if group["excluded_lineages"] and _matches_any_keyword(
        row_meta["lineage"], group["excluded_lineages"]
    ):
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


def run_lineage_fusion_audit(
    model_df: pd.DataFrame,
    fusion_df: pd.DataFrame,
    catalog_path: Path,
    *,
    min_ffpm: float = 0.0,
    cellosaurus_misid_rrids: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit RNA fusion calls against registered cell line lineage/disease.

    Returns ``(alerts_df, stats)`` with zero ``inf`` values.
    """
    paralog_map, groups = _load_fusion_catalog(catalog_path)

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

            junc = _safe_float(row.get("JunctionReadCount")) if has_junc else float("nan")
            span = _safe_float(row.get("SpanningFragCount")) if has_span else float("nan")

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
    models_with_other_alert: set[str] = set()

    # 1. Mismatch / unusual context for detected canonical fusions
    for (mid, canonical), call in best_fusions.items():
        meta = model_meta.get(mid)
        if meta is None:
            continue
        matching_groups = pair_to_groups[canonical]
        evaluations = [_evaluate_group_concordance(meta, g) for g in matching_groups]
        if any(ok for ok, _ in evaluations):
            continue

        # Select primary group (prefer highest specificity, then cross-lineage)
        primary_group = sorted(
            matching_groups,
            key=lambda g: (0 if g["specificity"] == "high" else (1 if g["specificity"] == "moderate" else 2)),
        )[0]
        _, mismatch_scope = _evaluate_group_concordance(meta, primary_group)
        specificity = primary_group["specificity"]
        if specificity == "high":
            alert_type = "lineage_mismatch"
            severity = "high"
        else:
            alert_type = "unusual_fusion_context"
            severity = "medium"

        models_with_other_alert.add(mid)
        known_misid = bool(meta["rrid"] and meta["rrid"] in misid_set)
        comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
        exp_lineages = sorted({ln for g in matching_groups for ln in g["expected_lineages"]})
        exp_diseases = sorted({ds for g in matching_groups for ds in g["expected_diseases"]})
        excl_lineages = sorted({el for g in matching_groups for el in g["excluded_lineages"]})
        ffpm_txt = (
            f"{call['ffpm']:.4f}"
            if isinstance(call["ffpm"], float) and not math.isnan(call["ffpm"])
            else "NA"
        )
        alerts.append(
            {
                "alert_type": alert_type,
                "severity": severity,
                "specificity": specificity,
                "mismatch_scope": mismatch_scope,
                "detection_status": "detected",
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
                "excluded_lineages": "; ".join(excl_lineages),
                "public_comments": meta["public_comments"],
                "detail": (
                    f"Detected {canonical} (raw={call['raw_fusion']}, FFPM={ffpm_txt}, "
                    f"specificity={specificity}, scope={mismatch_scope}) in "
                    f"{meta['lineage'] or 'unknown'} / {meta['disease'] or meta['subtype'] or 'unknown'}, "
                    f"expected {'; '.join(exp_diseases or exp_lineages)}"
                ),
            }
        )

    # 2. Expected fusion not detected in filtered calls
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
            models_with_other_alert.add(mid)
            known_misid = bool(meta["rrid"] and meta["rrid"] in misid_set)
            comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
            expected_sample = ", ".join(sorted(g["pairs"])[:5])
            alerts.append(
                {
                    "alert_type": "expected_fusion_absent",
                    "severity": "medium",
                    "specificity": g["specificity"],
                    "mismatch_scope": "not_detected_in_filtered_calls",
                    "detection_status": "not_detected_in_filtered_calls",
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
                    "excluded_lineages": "; ".join(g["excluded_lineages"]),
                    "public_comments": meta["public_comments"],
                    "detail": (
                        f"Expected canonical fusion group '{g['name']}' ({expected_sample}) "
                        f"not_detected_in_filtered_calls at FFPM >= {min_ffpm} "
                        f"(model has filtered fusion records; absence may reflect below-threshold "
                        f"expression, assay dropout, or fusion-negative biology)"
                    ),
                }
            )

    # 3. Known misidentified RRIDs without another alert on the same model
    if misid_set:
        for mid in sorted(model_meta):
            meta = model_meta[mid]
            if not meta["rrid"] or meta["rrid"] not in misid_set:
                continue
            if mid in models_with_other_alert:
                continue
            comment_flag = bool(_COMMENT_MISID_RE.search(meta["public_comments"]))
            alerts.append(
                {
                    "alert_type": "known_misidentified_rrid",
                    "severity": "high",
                    "specificity": "high",
                    "mismatch_scope": "rrid_registry",
                    "detection_status": "not_applicable",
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
                    "excluded_lineages": "",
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
            "unusual_fusion_context": 2,
            "expected_fusion_absent": 3,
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
    by_scope: dict[str, int] = {}
    if not alerts_df.empty:
        by_type = {str(k): int(v) for k, v in alerts_df["alert_type"].value_counts().items()}
        by_scope = {str(k): int(v) for k, v in alerts_df["mismatch_scope"].value_counts().items()}

    models_with_fusions = int(len(profiled_models & set(model_meta)))
    models_without_fusions = int(len(model_meta) - models_with_fusions)
    n_known_misid_flagged = int(
        sum(1 for meta in model_meta.values() if meta["rrid"] and meta["rrid"] in misid_set)
    )

    top_mismatches: list[dict[str, Any]] = []
    if not alerts_df.empty:
        mm = alerts_df[
            alerts_df["alert_type"].isin({"lineage_mismatch", "unusual_fusion_context"})
        ].head(20)
        for _, r in mm.iterrows():
            ffpm_val = r["ffpm"]
            top_mismatches.append(
                {
                    "alert_type": r["alert_type"],
                    "severity": r["severity"],
                    "specificity": r["specificity"],
                    "mismatch_scope": r["mismatch_scope"],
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
        "n_models_with_fusions": models_with_fusions,
        "n_models_without_fusion_records": models_without_fusions,
        "n_catalog_groups": int(len(groups)),
        "min_ffpm": float(min_ffpm),
        "n_alerts_total": int(len(alerts_df)),
        "alerts_by_type": by_type,
        "alerts_by_mismatch_scope": by_scope,
        "n_lineage_mismatch": int(by_type.get("lineage_mismatch", 0)),
        "n_unusual_fusion_context": int(by_type.get("unusual_fusion_context", 0)),
        "n_expected_fusion_absent": int(by_type.get("expected_fusion_absent", 0)),
        "n_known_misidentified_rrid": n_known_misid_flagged,
        "n_paralog_folded": int(n_paralog_folded),
        "paralog_folded_examples": sorted(paralog_folded_examples),
        "top_mismatches": top_mismatches,
    }
    return alerts_df, stats
