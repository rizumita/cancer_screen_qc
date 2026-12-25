"""Shared loaders, identifier normalization, DepMap mapping, and patient deduplication."""

from __future__ import annotations

import logging
import re
import warnings
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ACH_RE = re.compile(r"^ACH-\d+$")
_GENE_SYMBOL_RE = re.compile(r"^([A-Za-z0-9._-]+)")

_COMPOUND_ALIAS_MAP: dict[str, str] = {
    "1s3rrsl3": "RSL3",
    "rsl3": "RSL3",
    "1s3rrsl": "RSL3",
    "ml210": "ML210",
    "ml162": "ML162",
    "erastin": "ERASTIN",
    "fin56": "FIN56",
    "pitavastatin": "PITAVASTATIN",
    "fluvastatin": "FLUVASTATIN",
    "talazoparib": "TALAZOPARIB",
    "olaparib": "OLAPARIB",
    "niraparib": "NIRAPARIB",
    "melphalan": "MELPHALAN",
    "methotrexate": "METHOTREXATE",
    "topotecan": "TOPOTECAN",
    "trifluridine": "TRIFLURIDINE",
    "voreloxin": "VORELOXIN",
    "trilaciclib": "TRILACICLIB",
}

_GDSC_REQUIRED_COLS = [
    "sanger_model_id",
    "cosmic_id",
    "cell_line_name",
    "drug_name",
    "auc",
    "ic50_uM",
    "dataset",
]

_CTRP_REQUIRED_COLS = [
    "cell_line_name",
    "drug_name",
    "auc",
    "ic50_uM",
    "dataset",
]

_SAMPLE_TYPE_ALIASES = (
    "SAMPLE_TYPE",
    "sample_type",
    "primary_or_metastasis",
    "PrimaryOrMetastasis",
    "growth_stage",
    "Metastatic",
)


def get_default_catalog_path() -> Path:
    """Resolve the bundled `canonical_fusions.yaml` catalog path.

    Prefers package data bundled inside the wheel (`cancer_screen_qc/data/canonical_fusions.yaml`),
    falling back to `<repo_root>/config/canonical_fusions.yaml` for editable/source checkouts.
    """
    try:
        ref = resources.files("cancer_screen_qc").joinpath("data/canonical_fusions.yaml")
        candidate = Path(str(ref))
        if candidate.is_file():
            return candidate
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass

    repo_candidate = Path(__file__).resolve().parents[2] / "config" / "canonical_fusions.yaml"
    if repo_candidate.is_file():
        return repo_candidate

    raise FileNotFoundError(
        "Could not locate default canonical_fusions.yaml in package data or config/."
    )


def normalize_cell_name(name: object) -> str:
    """Normalize a cell-line name to lowercase alphanumeric characters only."""
    if name is None or (isinstance(name, (float, np.floating)) and np.isnan(name)):
        return ""
    if pd.isna(name):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def canonical_drug_name(name: object) -> str:
    """Normalize a compound name to a canonical uppercase identifier."""
    if name is None or (isinstance(name, (float, np.floating)) and np.isnan(name)):
        return ""
    if pd.isna(name):
        return ""
    key = normalize_cell_name(name)
    if key in _COMPOUND_ALIAS_MAP:
        return _COMPOUND_ALIAS_MAP[key]
    return str(name).strip().upper()


def _clean_str_col(series: pd.Series) -> pd.Series:
    return series.astype("object").fillna("").astype(str).str.strip()


def _parse_bool_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    low = series.astype("object").fillna("").astype(str).str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out = out.mask(low.isin({"true", "1", "yes", "t"}), True)
    out = out.mask(low.isin({"false", "0", "no", "f"}), False)
    return out


def _clean_gene_symbol(raw: object) -> str:
    if raw is None or pd.isna(raw):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    m = _GENE_SYMBOL_RE.match(s)
    return m.group(1).upper() if m else s.upper()


def _split_fusion_name(name: str) -> tuple[str, str, str]:
    s = name.strip()
    if "::" in s:
        left, right = s.split("::", 1)
    elif "--" in s:
        left, right = s.split("--", 1)
    else:
        return s.upper(), "", s.upper()
    left_u = left.strip().upper()
    right_u = right.strip().upper()
    return left_u, right_u, f"{left_u}::{right_u}"


def _normalize_lower_limit(
    raw_series: pd.Series, *, is_percent: bool
) -> tuple[pd.Series, pd.Series, str]:
    """Normalize asymptote `lower_limit` / `E_inf` using explicit schema/format scale.

    Returns `(normalized_series, raw_series_numeric, scale_label)`.
    Never infers percentage scale from data outliers (`nanmax`).
    """
    raw_num = pd.to_numeric(raw_series, errors="coerce")
    if is_percent:
        return raw_num / 100.0, raw_num, "percent_to_proportion"
    return raw_num, raw_num, "proportion"


def _extract_sample_type_series(df: pd.DataFrame) -> pd.Series | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for alias in _SAMPLE_TYPE_ALIASES:
        orig = lower_map.get(alias.lower())
        if orig is not None:
            cleaned = _clean_str_col(df[orig])
            if alias.lower() == "metastatic":
                low = cleaned.str.lower()
                mapped = pd.Series("", index=df.index, dtype="object")
                mapped = mapped.mask(low.isin({"true", "1", "yes", "y", "metastatic"}), "Metastatic")
                mapped = mapped.mask(low.isin({"false", "0", "no", "n", "primary"}), "Primary")
                other = (~low.isin({"", "true", "1", "yes", "y", "metastatic", "false", "0", "no", "n", "primary"}))
                mapped = mapped.mask(other, cleaned)
                return mapped
            return cleaned
    return None


def _safe_exp_ln_ic50(ln_ic_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Convert `LN_IC50` to `ic50_uM` without silent `+-20` clipping.

    Returns `(ic50_uM, ln_ic50_raw, ic50_overflow)`.
    Flags `ic50_overflow=True` when `|LN_IC50| > 20`; sets `ic50_uM=NaN` only on
    true IEEE-754 overflow (`|LN_IC50| > 709`) to avoid emitting `inf`.
    """
    ln_raw = pd.to_numeric(ln_ic_series, errors="coerce")
    is_fin = np.isfinite(ln_raw)
    overflow = (is_fin & (ln_raw.abs() > 20.0)).astype(bool)
    safe_mask = is_fin & (ln_raw.abs() <= 709.0)
    ic50 = pd.Series(np.nan, index=ln_raw.index, dtype="float64")
    if safe_mask.any():
        ic50.loc[safe_mask] = np.exp(ln_raw.loc[safe_mask])
    return ic50, ln_raw, overflow


def load_depmap_model(path: Path) -> pd.DataFrame:
    """Load DepMap `Model.csv` with normalized identifier and lineage columns."""
    p = Path(path)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    if "ModelID" not in df.columns:
        raise ValueError(f"DepMap model file missing required 'ModelID' column: {p}")

    str_cols = (
        "ModelID",
        "PatientID",
        "CellLineName",
        "StrippedCellLineName",
        "CCLEName",
        "SangerModelID",
        "RRID",
        "OncotreeLineage",
        "OncotreePrimaryDisease",
        "OncotreeSubtype",
        "OncotreeCode",
        "PrimaryOrMetastasis",
    )
    for col in str_cols:
        if col in df.columns:
            df[col] = _clean_str_col(df[col])
    if "COSMICID" in df.columns:
        df["COSMICID"] = pd.to_numeric(df["COSMICID"], errors="coerce")

    df = df[df["ModelID"] != ""].drop_duplicates(subset=["ModelID"], keep="first")
    return df.reset_index(drop=True)


def load_depmap_fusions(path: Path) -> pd.DataFrame:
    """Load DepMap `OmicsFusionFiltered.csv` and add parsed fusion partner columns.

    Supports either `FusionName` or fallback `LeftGene`/`RightGene` columns.
    """
    p = Path(path)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    if "ModelID" not in df.columns:
        raise ValueError(f"DepMap fusion file missing required 'ModelID' column: {p}")

    has_fusion_name = "FusionName" in df.columns
    has_left_right = "LeftGene" in df.columns and "RightGene" in df.columns
    if not has_fusion_name and not has_left_right:
        raise ValueError(
            f"DepMap fusion file missing required 'FusionName' (or 'LeftGene'/'RightGene') column: {p}"
        )

    df["ModelID"] = _clean_str_col(df["ModelID"])
    for num_col in ("FFPM", "JunctionReadCount", "SpanningFragCount"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    if has_fusion_name:
        df["FusionName"] = _clean_str_col(df["FusionName"])
        parsed = df["FusionName"].map(_split_fusion_name)
        left_s = parsed.map(lambda x: x[0])
        right_s = parsed.map(lambda x: x[1])
        key_s = parsed.map(lambda x: x[2])
        if has_left_right:
            fallback_left = df["LeftGene"].map(_clean_gene_symbol)
            fallback_right = df["RightGene"].map(_clean_gene_symbol)
            use_fb = (left_s == "") & (right_s == "") & (fallback_left != "") & (fallback_right != "")
            left_s = left_s.mask(use_fb, fallback_left)
            right_s = right_s.mask(use_fb, fallback_right)
            key_s = key_s.mask(use_fb, fallback_left + "::" + fallback_right)
    else:
        left_s = df["LeftGene"].map(_clean_gene_symbol)
        right_s = df["RightGene"].map(_clean_gene_symbol)
        key_s = pd.Series(
            [f"{l}::{r}" if (l and r) else (l or r) for l, r in zip(left_s, right_s)],
            index=df.index,
            dtype="object",
        )
        df["FusionName"] = key_s

    df["left_gene"] = left_s
    df["right_gene"] = right_s
    df["fusion_key"] = key_s
    df = df[df["ModelID"] != ""].reset_index(drop=True)
    return df


def load_prism_secondary(path: Path) -> pd.DataFrame:
    """Load PRISM Secondary dose-response curve parameters CSV."""
    p = Path(path)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    if "depmap_id" in df.columns:
        df["ModelID"] = _clean_str_col(df["depmap_id"])
    elif "ModelID" in df.columns:
        df["ModelID"] = _clean_str_col(df["ModelID"])
    else:
        df["ModelID"] = ""

    for str_col in ("broad_id", "ccle_name", "screen_id", "name", "moa", "target"):
        if str_col in df.columns:
            df[str_col] = _clean_str_col(df[str_col])

    for num_col in ("upper_limit", "lower_limit", "slope", "r2", "auc", "ec50", "ic50"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    if "lower_limit" in df.columns:
        df["lower_limit_raw"] = df["lower_limit"]
        df["lower_limit_scale"] = "proportion"

    if "auc" in df.columns:
        df["auc_raw"] = df["auc"]
        df["auc_scale"] = "normalized_0_1"

    if "passed_str_profiling" in df.columns:
        df["passed_str_profiling"] = _parse_bool_col(df["passed_str_profiling"])

    if "name" in df.columns:
        df["drug_name"] = df["name"].map(canonical_drug_name)
    elif "drug_name" in df.columns:
        df["drug_name"] = df["drug_name"].map(canonical_drug_name)
    elif "broad_id" in df.columns:
        df["drug_name"] = df["broad_id"].map(canonical_drug_name)
    else:
        df["drug_name"] = ""

    return df.reset_index(drop=True)


def load_prism_primary_summary(
    path: Path, model_ids: set[str] | None = None
) -> dict[str, Any]:
    """Summarize measured ModelIDs (>=1 finite non-NaN value) in a PRISM Primary matrix.

    Returns dict with keys: `measured_ids`, `matched_ids`, `unmatched_ids`,
    `n_measured_total`, `n_matched_to_model`, and `orientation`.
    """
    p = Path(path)
    df = pd.read_csv(p, index_col=0, low_memory=False)
    col_labels = pd.Index([str(c).strip() for c in df.columns])
    row_labels = pd.Index([str(r).strip() for r in df.index])

    target_set = (
        {str(m).strip() for m in model_ids if str(m).strip()}
        if model_ids is not None
        else None
    )

    if target_set is not None:
        col_matches = int(col_labels.isin(target_set).sum())
        row_matches = int(row_labels.isin(target_set).sum())
    else:
        col_matches = int(sum(1 for c in col_labels if _ACH_RE.match(c)))
        row_matches = int(sum(1 for r in row_labels if _ACH_RE.match(r)))

    if col_matches == 0 and row_matches == 0:
        return {
            "measured_ids": set(),
            "matched_ids": set(),
            "unmatched_ids": set(),
            "n_measured_total": 0,
            "n_matched_to_model": 0,
            "orientation": "unknown",
        }

    df.columns = col_labels
    df.index = row_labels
    num_df = df.apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(num_df.to_numpy(dtype=np.float64, na_value=np.nan))

    if col_matches >= row_matches:
        orientation = "features_x_models"
        has_val = finite_mask.any(axis=0)
        measured_raw = [c for c, ok in zip(col_labels, has_val) if ok]
    else:
        orientation = "models_x_features"
        has_val = finite_mask.any(axis=1)
        measured_raw = [r for r, ok in zip(row_labels, has_val) if ok]

    if target_set is not None:
        measured_ids = {m for m in measured_raw if _ACH_RE.match(m) or m in target_set}
        matched_ids = measured_ids & target_set
        unmatched_ids = measured_ids - target_set
    else:
        measured_ids = {m for m in measured_raw if _ACH_RE.match(m)}
        matched_ids = set(measured_ids)
        unmatched_ids = set()

    return {
        "measured_ids": measured_ids,
        "matched_ids": matched_ids,
        "unmatched_ids": unmatched_ids,
        "n_measured_total": len(measured_ids),
        "n_matched_to_model": len(matched_ids),
        "orientation": orientation,
    }


def load_prism_primary_ids(path: Path, model_ids: set[str] | None = None) -> set[str]:
    """Return pre-dedup measured ModelIDs (>=1 finite non-NaN value) in a PRISM Primary matrix.

    Automatically detects `features_x_models` vs `models_x_features` orientation.
    """
    summary = load_prism_primary_summary(path, model_ids=model_ids)
    return set(summary["matched_ids"])


def load_gdsc_table(path: Path, dataset_label: str | None = None) -> pd.DataFrame:
    """Load GDSC fitted dose-response table (`.xlsx`, `.csv`, `.tsv`, `.txt`).

    Auto-detects `GDSC1` / `GDSC2` from the `DATASET` column when `dataset_label`
    is `None`; logs a warning if an explicit `dataset_label` contradicts `DATASET`.
    Rejects legacy `.xls` explicitly.
    """
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".xls":
        raise ValueError(
            f"Legacy .xls format is not supported for GDSC input ({p}); convert to .xlsx or .csv."
        )
    if suf == ".xlsx":
        df = pd.read_excel(p, engine="openpyxl")
    elif suf in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suf in {".tsv", ".txt"} else ","
        df = pd.read_csv(p, sep=sep, low_memory=False)
    else:
        raise ValueError(f"Unsupported GDSC file format: {p}")

    if df.empty:
        return pd.DataFrame(columns=_GDSC_REQUIRED_COLS)

    upper_map = {str(c).strip().upper(): c for c in df.columns}

    def _get_col(name: str) -> pd.Series | None:
        orig = upper_map.get(name)
        return df[orig] if orig is not None else None

    s_dataset = _get_col("DATASET")
    if s_dataset is not None:
        detected = _clean_str_col(s_dataset)
        unique_detected = sorted({v for v in detected.unique() if v})
        if dataset_label is None:
            ds_col = detected.mask(detected == "", "GDSC")
        else:
            if unique_detected and any(v.upper() != dataset_label.strip().upper() for v in unique_detected):
                logger.warning(
                    "Explicit dataset_label=%r contradicts DATASET column values %s in %s",
                    dataset_label,
                    unique_detected,
                    p,
                )
            ds_col = pd.Series(dataset_label, index=df.index, dtype="object")
    else:
        ds_col = pd.Series(dataset_label if dataset_label is not None else "GDSC", index=df.index, dtype="object")

    s_sanger = _get_col("SANGER_MODEL_ID")
    s_cosmic = _get_col("COSMIC_ID")
    s_cell = _get_col("CELL_LINE_NAME")
    s_drug = _get_col("DRUG_NAME")
    s_auc = _get_col("AUC")
    s_ln_ic50 = _get_col("LN_IC50")
    s_ic50 = _get_col("IC50_UM")

    ln_ic50_raw: pd.Series | None = None
    ic50_overflow: pd.Series | None = None
    if s_ln_ic50 is not None:
        ic50_uM, ln_ic50_raw, ic50_overflow = _safe_exp_ln_ic50(s_ln_ic50)
    elif s_ic50 is not None:
        ic50_uM = pd.to_numeric(s_ic50, errors="coerce")
    else:
        ic50_uM = pd.Series(np.nan, index=df.index, dtype="float64")

    auc_num = pd.to_numeric(s_auc, errors="coerce") if s_auc is not None else pd.Series(np.nan, index=df.index, dtype="float64")
    source_drug = _clean_str_col(s_drug) if s_drug is not None else pd.Series("", index=df.index, dtype="object")
    out = pd.DataFrame(
        {
            "sanger_model_id": _clean_str_col(s_sanger) if s_sanger is not None else "",
            "cosmic_id": pd.to_numeric(s_cosmic, errors="coerce") if s_cosmic is not None else np.nan,
            "cell_line_name": _clean_str_col(s_cell) if s_cell is not None else "",
            "drug_name": source_drug.map(canonical_drug_name),
            "source_drug_name": source_drug,
            "auc": auc_num,
            "auc_raw": auc_num,
            "auc_scale": "normalized_0_1",
            "ic50_uM": ic50_uM,
            "dataset": ds_col,
        }
    )

    if ln_ic50_raw is not None and ic50_overflow is not None:
        out["ln_ic50_raw"] = ln_ic50_raw
        out["ic50_overflow"] = ic50_overflow

    s_tcga = _get_col("TCGA_DESC")
    if s_tcga is not None:
        out["source_disease"] = _clean_str_col(s_tcga)

    s_sample_type = _extract_sample_type_series(df)
    if s_sample_type is not None:
        out["source_sample_type"] = s_sample_type

    for src, dst in (("RMSE", "rmse"), ("MIN_CONC", "min_conc"), ("MAX_CONC", "max_conc")):
        col_s = _get_col(src)
        if col_s is not None:
            out[dst] = pd.to_numeric(col_s, errors="coerce")

    return out.reset_index(drop=True)


def _load_ctrp_rds(path: Path) -> pd.DataFrame:
    import rdata  # lazy import

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = rdata.parser.parse_file(str(path))
        pset = rdata.conversion.convert(parsed, default_encoding="utf-8")

    sens_info = pset.sensitivity["info"].copy()
    sens_prof = pset.sensitivity["profiles"].copy()
    cell_df = pset.cell.copy()

    sens_info.columns = [str(c) for c in sens_info.columns]
    sens_prof.columns = [str(c) for c in sens_prof.columns]
    cell_df.columns = [str(c) for c in cell_df.columns]

    info_cols = [c for c in ("cellid", "drugid", "chosen.min.range", "chosen.max.range") if c in sens_info.columns]
    joined = sens_info[info_cols].join(sens_prof, how="inner")

    if "aac_recomputed" in joined.columns:
        aac_raw = pd.to_numeric(joined["aac_recomputed"], errors="coerce")
        auc = 1.0 - aac_raw
        auc_raw = aac_raw
        auc_scale = "normalized_0_1"
    elif "aac_published" in joined.columns:
        aac_pub = pd.to_numeric(joined["aac_published"], errors="coerce")
        valid_aac = aac_pub.dropna()
        scale = 100.0 if (not valid_aac.empty and float(valid_aac.quantile(0.99)) > 2.0) else 1.0
        auc = 1.0 - (aac_pub / scale)
        auc_raw = aac_pub
        auc_scale = "normalized_0_1"
    else:
        raise ValueError(f"CTRP .rds missing 'aac_recomputed' and 'aac_published' columns: {path}")

    # Strictly separate IC50 from EC50 (never fall back from IC50 to EC50)
    if "ic50_recomputed" in joined.columns:
        ic50_uM = pd.to_numeric(joined["ic50_recomputed"], errors="coerce")
        ic50_uM = ic50_uM.where(np.isfinite(ic50_uM) & (ic50_uM > 0), np.nan)
    else:
        ic50_uM = pd.Series(np.nan, index=joined.index, dtype="float64")

    ec50_col = "ec50_published" if "ec50_published" in joined.columns else ("EC50" if "EC50" in joined.columns else None)
    if ec50_col is not None:
        ec50_uM = pd.to_numeric(joined[ec50_col], errors="coerce")
        ec50_uM = ec50_uM.where(np.isfinite(ec50_uM) & (ec50_uM > 0), np.nan)
    else:
        ec50_uM = pd.Series(np.nan, index=joined.index, dtype="float64")

    cell_meta = cell_df.copy()
    if "cellid" in cell_meta.columns:
        cell_meta["cellid"] = _clean_str_col(cell_meta["cellid"])
    else:
        cell_meta["cellid"] = cell_meta.index.astype(str).str.strip()
    cell_meta = cell_meta.drop_duplicates(subset=["cellid"], keep="first").set_index("cellid")

    cid = _clean_str_col(joined["cellid"])
    name_col = "ccl_name" if "ccl_name" in cell_meta.columns else None
    rrid_col = "Cellosaurus.Accession.id" if "Cellosaurus.Accession.id" in cell_meta.columns else None
    tissue_col = (
        "tissueid"
        if "tissueid" in cell_meta.columns
        else ("ccle_primary_site" if "ccle_primary_site" in cell_meta.columns else None)
    )
    disease_col = (
        "Cellosaurus.Disease.Type"
        if "Cellosaurus.Disease.Type" in cell_meta.columns
        else ("ccle_primary_hist" if "ccle_primary_hist" in cell_meta.columns else None)
    )

    source_drug = _clean_str_col(joined["drugid"])
    out = pd.DataFrame(
        {
            "cell_line_name": (
                cell_meta[name_col].reindex(cid).astype("object").fillna(cid).astype(str).str.strip().to_numpy()
                if name_col is not None
                else cid.to_numpy()
            ),
            "rrid": (
                _clean_str_col(cell_meta[rrid_col].reindex(cid)).to_numpy()
                if rrid_col is not None
                else ""
            ),
            "source_drug_name": source_drug.to_numpy(),
            "drug_name": source_drug.map(canonical_drug_name).to_numpy(),
            "auc": auc.to_numpy(dtype=np.float64),
            "auc_raw": auc_raw.to_numpy(dtype=np.float64),
            "auc_scale": auc_scale,
            "ic50_uM": ic50_uM.to_numpy(dtype=np.float64),
            "ec50_uM": ec50_uM.to_numpy(dtype=np.float64),
            "dataset": "CTRPv2",
        }
    )
    if tissue_col is not None:
        out["source_tissue"] = _clean_str_col(cell_meta[tissue_col].reindex(cid)).to_numpy()
    if disease_col is not None:
        out["source_disease"] = _clean_str_col(cell_meta[disease_col].reindex(cid)).to_numpy()

    meta_sample_type = _extract_sample_type_series(cell_meta)
    if meta_sample_type is not None:
        out["source_sample_type"] = _clean_str_col(meta_sample_type.reindex(cid)).to_numpy()

    if "HS" in joined.columns:
        out["hill_slope"] = pd.to_numeric(joined["HS"], errors="coerce").to_numpy(dtype=np.float64)
    if "E_inf" in joined.columns:
        # ORCESTRA CTRPv2 PharmacoSet stores E_inf on percentage scale (0..100).
        norm_ll, raw_ll, ll_scale = _normalize_lower_limit(joined["E_inf"], is_percent=True)
        out["lower_limit_raw"] = raw_ll.to_numpy(dtype=np.float64)
        out["lower_limit"] = norm_ll.to_numpy(dtype=np.float64)
        out["lower_limit_scale"] = ll_scale
    if "chosen.min.range" in joined.columns:
        out["min_conc"] = pd.to_numeric(joined["chosen.min.range"], errors="coerce").to_numpy(dtype=np.float64)
    if "chosen.max.range" in joined.columns:
        out["max_conc"] = pd.to_numeric(joined["chosen.max.range"], errors="coerce").to_numpy(dtype=np.float64)
    return out.reset_index(drop=True)


def _load_ctrp_flat(curves_path: Path, meta_dir: Path | None = None) -> pd.DataFrame:
    suf = curves_path.suffix.lower()
    sep = "\t" if suf in {".tsv", ".txt"} else ","
    df = pd.read_csv(curves_path, sep=sep, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    lower_map = {c.lower(): c for c in df.columns}

    # Join CTD^2 metadata tables if present and curve table uses experiment_id / master_cpd_id
    if meta_dir is not None and meta_dir.is_dir():
        exp_path = meta_dir / "v20.meta.per_experiment.txt"
        cell_path = meta_dir / "v20.meta.per_cell_line.txt"
        cpd_path = meta_dir / "v20.meta.per_compound.txt"

        if "experiment_id" in lower_map and exp_path.exists() and "ccl_name" not in lower_map:
            exp_df = pd.read_csv(exp_path, sep="\t", low_memory=False)
            exp_df.columns = [str(c).strip() for c in exp_df.columns]
            if {"experiment_id", "master_ccl_id"}.issubset(exp_df.columns):
                exp_df = exp_df[["experiment_id", "master_ccl_id"]].drop_duplicates(subset=["experiment_id"])
                df = df.merge(exp_df, left_on=lower_map["experiment_id"], right_on="experiment_id", how="left")
                if cell_path.exists():
                    cell_df = pd.read_csv(cell_path, sep="\t", low_memory=False)
                    cell_df.columns = [str(c).strip() for c in cell_df.columns]
                    keep_cell = [
                        c
                        for c in (
                            "master_ccl_id",
                            "ccl_name",
                            "ccle_primary_site",
                            "ccle_primary_hist",
                            "ccle_hist_subtype_1",
                            "sample_type",
                            "primary_or_metastasis",
                            "growth_stage",
                        )
                        if c in cell_df.columns
                    ]
                    if "master_ccl_id" in keep_cell:
                        cell_df = cell_df[keep_cell].drop_duplicates(subset=["master_ccl_id"])
                        df = df.merge(cell_df, on="master_ccl_id", how="left")

        if "master_cpd_id" in lower_map and cpd_path.exists() and "cpd_name" not in lower_map:
            cpd_df = pd.read_csv(cpd_path, sep="\t", low_memory=False)
            cpd_df.columns = [str(c).strip() for c in cpd_df.columns]
            if {"master_cpd_id", "cpd_name"}.issubset(cpd_df.columns):
                cpd_df = cpd_df[["master_cpd_id", "cpd_name"]].drop_duplicates(subset=["master_cpd_id"])
                df = df.merge(cpd_df, left_on=lower_map["master_cpd_id"], right_on="master_cpd_id", how="left")

        lower_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(*candidates: str) -> tuple[str | None, pd.Series | None]:
        for cand in candidates:
            orig = lower_map.get(cand.lower())
            if orig is not None:
                return cand.lower(), df[orig]
        return None, None

    _, cell_s = _pick("ccl_name", "cell_line_name", "cell_line", "cellid")
    _, drug_s = _pick("cpd_name", "drug_name", "drugid", "master_cpd_id")
    _, rrid_s = _pick("rrid", "cellosaurus_id", "Cellosaurus.Accession.id")
    auc_key, auc_s = _pick("auc", "area_under_curve")
    _, aac_s = _pick("aac", "aac_recomputed")
    _, ic50_s = _pick("ic50_um", "ic50")
    _, ec50_s = _pick("apparent_ec50_umol", "ec50_um", "ec50")
    _, tissue_s = _pick("ccle_primary_site", "tissueid", "source_tissue")
    _, disease_s = _pick("ccle_primary_hist", "source_disease")
    lower_key, lower_s = _pick(
        "e_inf_pct",
        "e_inf_percent",
        "lower_limit",
        "apparent_lower_limit",
        "e_inf",
    )

    is_ctd2_curves = curves_path.name.lower() == "v20.data.curves_post_qc.txt"
    if auc_s is not None:
        auc_raw = pd.to_numeric(auc_s, errors="coerce")
        auc = auc_raw
        if is_ctd2_curves or auc_key == "area_under_curve":
            auc_scale = "raw_ctd2_unnormalized"
        else:
            auc_scale = "normalized_0_1"
    elif aac_s is not None:
        auc_raw = pd.to_numeric(aac_s, errors="coerce")
        auc = 1.0 - auc_raw
        auc_scale = "normalized_0_1"
    else:
        auc_raw = pd.Series(np.nan, index=df.index, dtype="float64")
        auc = auc_raw
        auc_scale = "unknown"

    ic50_uM = pd.to_numeric(ic50_s, errors="coerce") if ic50_s is not None else pd.Series(np.nan, index=df.index, dtype="float64")
    ec50_uM = pd.to_numeric(ec50_s, errors="coerce") if ec50_s is not None else pd.Series(np.nan, index=df.index, dtype="float64")

    source_drug = _clean_str_col(drug_s) if drug_s is not None else pd.Series("", index=df.index, dtype="object")
    out = pd.DataFrame(
        {
            "cell_line_name": _clean_str_col(cell_s) if cell_s is not None else "",
            "drug_name": source_drug.map(canonical_drug_name),
            "source_drug_name": source_drug,
            "auc": auc,
            "auc_raw": auc_raw,
            "auc_scale": auc_scale,
            "ic50_uM": ic50_uM,
            "ec50_uM": ec50_uM,
            "dataset": "CTRPv2",
        }
    )
    if rrid_s is not None:
        out["rrid"] = _clean_str_col(rrid_s)
    if tissue_s is not None:
        out["source_tissue"] = _clean_str_col(tissue_s)
    if disease_s is not None:
        out["source_disease"] = _clean_str_col(disease_s)
    sample_type_s = _extract_sample_type_series(df)
    if sample_type_s is not None:
        out["source_sample_type"] = sample_type_s
    if lower_s is not None:
        is_pct = lower_key in {"e_inf_pct", "e_inf_percent"}
        norm_ll, raw_ll, ll_scale = _normalize_lower_limit(lower_s, is_percent=is_pct)
        out["lower_limit_raw"] = raw_ll
        out["lower_limit"] = norm_ll
        out["lower_limit_scale"] = ll_scale
    return out.reset_index(drop=True)


def load_ctrp_table(path: Path) -> pd.DataFrame:
    """Load CTRP v2 from an ORCESTRA `.rds` PharmacoSet, a CTD² directory, or a flat CSV/TSV/TXT file."""
    p = Path(path)
    if p.is_dir():
        curves_path = p / "v20.data.curves_post_qc.txt"
        if not curves_path.exists():
            raise FileNotFoundError(f"CTRP directory missing v20.data.curves_post_qc.txt: {p}")
        return _load_ctrp_flat(curves_path, meta_dir=p)

    suf = p.suffix.lower()
    if suf == ".rds":
        return _load_ctrp_rds(p)
    if suf in {".csv", ".tsv", ".txt"}:
        return _load_ctrp_flat(p, meta_dir=p.parent)
    raise ValueError(f"Unsupported CTRP input format: {p}")


def map_to_depmap(df: pd.DataFrame, model_df: pd.DataFrame) -> pd.DataFrame:
    """Deterministically and row-order-invariantly map external rows to DepMap `ModelID`.

    Priority: `SangerModelID` -> `COSMICID` -> `RRID` -> `StrippedCellLineName`.
    Duplicate keys in `model_df` are never resolved by input row order:
    - First tries secondary identifiers on the same row to resolve unambiguously.
    - If remaining candidates share a single non-empty `PatientID`, picks the
      lowest sorted `ModelID` with `map_method = "<id>_patient_tied"`.
    - If candidates span multiple `PatientID`s (or blank `PatientID`), leaves
      `ModelID = ""`, sets `map_method = "ambiguous_<id>"`, and populates
      `ambiguous_candidates` (`;` joined sorted IDs).
    """
    out = df.copy()
    if out.empty:
        out["ModelID"] = pd.Series(dtype="object")
        out["map_method"] = pd.Series(dtype="object")
        out["ambiguous_candidates"] = pd.Series(dtype="object")
        return out
    if model_df.empty:
        out["ModelID"] = ""
        out["map_method"] = "unmapped"
        out["ambiguous_candidates"] = ""
        return out

    m = model_df.copy()
    m["ModelID"] = _clean_str_col(m["ModelID"])
    m = m[m["ModelID"] != ""].drop_duplicates(subset=["ModelID"], keep="first")

    patient_by_model: dict[str, str] = {}
    if "PatientID" in m.columns:
        for mid, pid in zip(m["ModelID"], _clean_str_col(m["PatientID"])):
            patient_by_model[mid] = pid
    else:
        for mid in m["ModelID"]:
            patient_by_model[mid] = ""

    def _build_multi_str_lookup(col_name: str) -> dict[str, tuple[str, ...]]:
        if col_name not in m.columns:
            return {}
        buckets: dict[str, set[str]] = {}
        for mid, val in zip(m["ModelID"], _clean_str_col(m[col_name])):
            if not val:
                continue
            key = val.upper()
            buckets.setdefault(key, set()).add(mid)
        return {k: tuple(sorted(v)) for k, v in buckets.items()}

    sanger_lookup = _build_multi_str_lookup("SangerModelID")
    rrid_lookup = _build_multi_str_lookup("RRID")

    cosmic_buckets: dict[int, set[str]] = {}
    if "COSMICID" in m.columns:
        cosmic_vals = pd.to_numeric(m["COSMICID"], errors="coerce")
        for mid, val in zip(m["ModelID"], cosmic_vals):
            if pd.notna(val) and np.isfinite(val):
                cosmic_buckets.setdefault(int(val), set()).add(mid)
    cosmic_lookup: dict[int, tuple[str, ...]] = {
        k: tuple(sorted(v)) for k, v in cosmic_buckets.items()
    }

    name_buckets: dict[str, set[str]] = {}
    for col_name in ("StrippedCellLineName", "CellLineName", "CCLEName"):
        if col_name not in m.columns:
            continue
        for mid, raw_s in zip(m["ModelID"], _clean_str_col(m[col_name])):
            if not raw_s:
                continue
            tok = raw_s.split("_", 1)[0] if (col_name == "CCLEName" and "_" in raw_s) else raw_s
            key = normalize_cell_name(tok)
            if key:
                name_buckets.setdefault(key, set()).add(mid)
    name_lookup: dict[str, tuple[str, ...]] = {
        k: tuple(sorted(v)) for k, v in name_buckets.items()
    }

    lower_cols = {str(c).lower(): c for c in out.columns}

    def _find_col(*candidates: str) -> str | None:
        for cand in candidates:
            if cand.lower() in lower_cols:
                return lower_cols[cand.lower()]
        return None

    col_sanger = _find_col("SangerModelID", "sanger_model_id")
    col_cosmic = _find_col("COSMICID", "cosmic_id")
    col_rrid = _find_col("RRID", "rrid")
    col_name = _find_col(
        "StrippedCellLineName",
        "stripped_cell_line_name",
        "cell_line_name",
        "CellLineName",
        "ccl_name",
    )

    sanger_keys = (
        _clean_str_col(out[col_sanger]).str.upper().to_numpy()
        if col_sanger is not None and sanger_lookup
        else np.full(len(out), "", dtype=object)
    )
    if col_cosmic is not None and cosmic_lookup:
        cosmic_nums = pd.to_numeric(out[col_cosmic], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        cosmic_keys = np.array(
            [int(v) if np.isfinite(v) else None for v in cosmic_nums], dtype=object
        )
    else:
        cosmic_keys = np.full(len(out), None, dtype=object)
    rrid_keys = (
        _clean_str_col(out[col_rrid]).str.upper().to_numpy()
        if col_rrid is not None and rrid_lookup
        else np.full(len(out), "", dtype=object)
    )
    name_keys = (
        out[col_name].map(normalize_cell_name).to_numpy(dtype=object)
        if col_name is not None and name_lookup
        else np.full(len(out), "", dtype=object)
    )

    def _is_single_patient(cands: tuple[str, ...]) -> bool:
        pids = {patient_by_model.get(c, "") for c in cands}
        return len(pids) == 1 and "" not in pids

    def _resolve_tuple(sk: str, ck: int | None, rk: str, nk: str) -> tuple[str, str, str]:
        checks: list[tuple[str, tuple[str, ...]]] = []
        if sk and sk in sanger_lookup:
            checks.append(("SangerModelID", sanger_lookup[sk]))
        if ck is not None and ck in cosmic_lookup:
            checks.append(("COSMICID", cosmic_lookup[ck]))
        if rk and rk in rrid_lookup:
            checks.append(("RRID", rrid_lookup[rk]))
        if nk and nk in name_lookup:
            checks.append(("StrippedCellLineName", name_lookup[nk]))

        if not checks:
            return "", "unmapped", ""

        primary_label, primary_cands = checks[0]
        if len(primary_cands) == 1:
            return primary_cands[0], primary_label, ""

        # Narrow primary candidates using secondary identifiers on the same row.
        narrowed = set(primary_cands)
        narrowing_label = primary_label
        for label, cands in checks[1:]:
            inter = narrowed.intersection(cands)
            if inter and len(inter) < len(narrowed):
                narrowed = inter
                narrowing_label = label
            if len(narrowed) == 1:
                return next(iter(narrowed)), narrowing_label, ""

        sorted_narrowed = tuple(sorted(narrowed))
        if _is_single_patient(sorted_narrowed):
            return sorted_narrowed[0], f"{narrowing_label}_patient_tied", ""

        return "", f"ambiguous_{primary_label}", ";".join(primary_cands)

    # Memoize over unique key tuples for speed on large screens (CTRP/GDSC)
    cache: dict[tuple[str, int | None, str, str], tuple[str, str, str]] = {}
    n_rows = len(out)
    mapped_ids = np.empty(n_rows, dtype=object)
    map_methods = np.empty(n_rows, dtype=object)
    ambig_cands = np.empty(n_rows, dtype=object)

    for i in range(n_rows):
        key_tuple = (sanger_keys[i], cosmic_keys[i], rrid_keys[i], name_keys[i])
        res = cache.get(key_tuple)
        if res is None:
            res = _resolve_tuple(*key_tuple)
            cache[key_tuple] = res
        mapped_ids[i], map_methods[i], ambig_cands[i] = res

    out["ModelID"] = mapped_ids
    out["map_method"] = map_methods
    out["ambiguous_candidates"] = ambig_cands
    return out


def deduplicate_by_patient(
    model_df: pd.DataFrame,
    model_ids: set[str],
    missing_rate: pd.Series | None = None,
) -> tuple[pd.DataFrame, int]:
    """Select one deterministic representative model per non-empty `PatientID`.

    Returns `(deduplicated_df, n_duplicate_models_removed)`.
    Tie-break order: lowest `missing_rate` (if supplied), then ascending `ModelID`.
    Models with blank/missing `PatientID` are retained.
    """
    if model_df.empty or not model_ids:
        return model_df.iloc[0:0].copy(), 0

    target_ids = {str(m).strip() for m in model_ids if str(m).strip()}
    sub = model_df[model_df["ModelID"].astype(str).str.strip().isin(target_ids)].copy()
    sub["ModelID"] = _clean_str_col(sub["ModelID"])
    sub = sub.drop_duplicates(subset=["ModelID"], keep="first")

    if sub.empty or "PatientID" not in sub.columns:
        return sub.sort_values("ModelID").reset_index(drop=True), 0

    sub["_pid_norm"] = _clean_str_col(sub["PatientID"])
    with_pid = sub[sub["_pid_norm"] != ""].copy()
    without_pid = sub[sub["_pid_norm"] == ""].copy()

    dup_count = int(with_pid["_pid_norm"].duplicated(keep="first").sum())
    if dup_count == 0:
        return sub.drop(columns=["_pid_norm"]).sort_values("ModelID").reset_index(drop=True), 0

    if missing_rate is not None:
        mr = pd.Series(
            pd.to_numeric(missing_rate, errors="coerce").to_numpy(),
            index=[str(i).strip() for i in missing_rate.index],
        )
        with_pid["_missing_rate"] = with_pid["ModelID"].map(mr).fillna(1.0)
    else:
        with_pid["_missing_rate"] = 0.0

    with_pid = with_pid.sort_values(
        by=["_pid_norm", "_missing_rate", "ModelID"],
        ascending=[True, True, True],
    )
    kept_with_pid = with_pid.drop_duplicates(subset=["_pid_norm"], keep="first").drop(
        columns=["_pid_norm", "_missing_rate"]
    )
    without_pid = without_pid.drop(columns=["_pid_norm"])
    result = pd.concat([kept_with_pid, without_pid], ignore_index=True).sort_values("ModelID")
    return result.reset_index(drop=True), dup_count
