"""Shared loaders, identifier normalization, DepMap mapping, and patient deduplication."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ACH_RE = re.compile(r"^ACH-\d+$")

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
    return series.fillna("").astype(str).str.strip()


def _parse_bool_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    low = series.astype(str).str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out = out.mask(low.isin({"true", "1", "yes", "t"}), True)
    out = out.mask(low.isin({"false", "0", "no", "f"}), False)
    return out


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
    """Load DepMap `OmicsFusionFiltered.csv` and add parsed fusion partner columns."""
    p = Path(path)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    for req in ("ModelID", "FusionName"):
        if req not in df.columns:
            raise ValueError(f"DepMap fusion file missing required '{req}' column: {p}")

    df["ModelID"] = _clean_str_col(df["ModelID"])
    df["FusionName"] = _clean_str_col(df["FusionName"])
    for num_col in ("FFPM", "JunctionReadCount", "SpanningFragCount"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    parsed = df["FusionName"].map(_split_fusion_name)
    df["left_gene"] = parsed.map(lambda x: x[0])
    df["right_gene"] = parsed.map(lambda x: x[1])
    df["fusion_key"] = parsed.map(lambda x: x[2])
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


def load_prism_primary_ids(path: Path, model_ids: set[str] | None = None) -> set[str]:
    """Return pre-dedup measured ModelIDs (>=1 finite non-NaN value) in a PRISM Primary matrix.

    Automatically detects `features_x_models` vs `models_x_features` orientation.
    """
    p = Path(path)
    df = pd.read_csv(p, index_col=0, low_memory=False)
    col_labels = pd.Index([str(c).strip() for c in df.columns])
    row_labels = pd.Index([str(r).strip() for r in df.index])

    if model_ids is not None:
        target_set = {str(m).strip() for m in model_ids if str(m).strip()}
        col_matches = int(col_labels.isin(target_set).sum())
        row_matches = int(row_labels.isin(target_set).sum())
    else:
        col_matches = int(sum(1 for c in col_labels if _ACH_RE.match(c)))
        row_matches = int(sum(1 for r in row_labels if _ACH_RE.match(r)))
        target_set = None

    if col_matches == 0 and row_matches == 0:
        return set()

    df.columns = col_labels
    df.index = row_labels
    num_df = df.apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(num_df.to_numpy(dtype=np.float64, na_value=np.nan))

    if col_matches >= row_matches:
        # features_x_models: columns are ModelIDs
        has_val = finite_mask.any(axis=0)
        measured = [c for c, ok in zip(col_labels, has_val) if ok]
    else:
        # models_x_features: rows are ModelIDs
        has_val = finite_mask.any(axis=1)
        measured = [r for r, ok in zip(row_labels, has_val) if ok]

    if target_set is not None:
        return {m for m in measured if m in target_set}
    return {m for m in measured if _ACH_RE.match(m)}


def load_gdsc_table(path: Path, dataset_label: str = "GDSC") -> pd.DataFrame:
    """Load GDSC fitted dose-response table (`.xlsx`, `.xls`, `.csv`, `.tsv`, `.txt`).

    Retains rows with missing or out-of-range `auc` so curve sanity and overlap
    audits can inspect them explicitly.
    """
    p = Path(path)
    suf = p.suffix.lower()
    if suf in {".xlsx", ".xls"}:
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

    s_sanger = _get_col("SANGER_MODEL_ID")
    s_cosmic = _get_col("COSMIC_ID")
    s_cell = _get_col("CELL_LINE_NAME")
    s_drug = _get_col("DRUG_NAME")
    s_auc = _get_col("AUC")
    s_ln_ic50 = _get_col("LN_IC50")
    s_ic50 = _get_col("IC50_UM")

    if s_ln_ic50 is not None:
        ln_ic = pd.to_numeric(s_ln_ic50, errors="coerce")
        ic50_uM = np.exp(ln_ic.clip(-20.0, 20.0))
        ic50_uM = ic50_uM.where(np.isfinite(ln_ic), np.nan)
    elif s_ic50 is not None:
        ic50_uM = pd.to_numeric(s_ic50, errors="coerce")
    else:
        ic50_uM = pd.Series(np.nan, index=df.index, dtype="float64")

    source_drug = _clean_str_col(s_drug) if s_drug is not None else pd.Series("", index=df.index)
    out = pd.DataFrame(
        {
            "sanger_model_id": _clean_str_col(s_sanger) if s_sanger is not None else "",
            "cosmic_id": pd.to_numeric(s_cosmic, errors="coerce") if s_cosmic is not None else np.nan,
            "cell_line_name": _clean_str_col(s_cell) if s_cell is not None else "",
            "drug_name": source_drug.map(canonical_drug_name),
            "source_drug_name": source_drug,
            "auc": pd.to_numeric(s_auc, errors="coerce") if s_auc is not None else np.nan,
            "ic50_uM": ic50_uM,
            "dataset": dataset_label,
        }
    )

    s_tcga = _get_col("TCGA_DESC")
    if s_tcga is not None:
        out["source_disease"] = _clean_str_col(s_tcga)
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
        aac = pd.to_numeric(joined["aac_recomputed"], errors="coerce")
        auc = 1.0 - aac
    elif "aac_published" in joined.columns:
        aac_pub = pd.to_numeric(joined["aac_published"], errors="coerce")
        valid_aac = aac_pub.dropna()
        scale = 100.0 if (not valid_aac.empty and float(valid_aac.quantile(0.99)) > 2.0) else 1.0
        auc = 1.0 - (aac_pub / scale)
    else:
        raise ValueError(f"CTRP .rds missing 'aac_recomputed' and 'aac_published' columns: {path}")

    ic50_col = (
        "ic50_recomputed"
        if "ic50_recomputed" in joined.columns
        else ("ec50_published" if "ec50_published" in joined.columns else None)
    )
    if ic50_col is not None:
        ic50_uM = pd.to_numeric(joined[ic50_col], errors="coerce")
        ic50_uM = ic50_uM.where(np.isfinite(ic50_uM) & (ic50_uM > 0), np.nan)
    else:
        ic50_uM = pd.Series(np.nan, index=joined.index, dtype="float64")

    cell_meta = cell_df.copy()
    if "cellid" in cell_meta.columns:
        cell_meta["cellid"] = cell_meta["cellid"].astype(str)
    else:
        cell_meta["cellid"] = cell_meta.index.astype(str)
    cell_meta = cell_meta.drop_duplicates(subset=["cellid"], keep="first").set_index("cellid")

    cid = joined["cellid"].astype(str)
    name_col = "ccl_name" if "ccl_name" in cell_meta.columns else None
    rrid_col = "Cellosaurus.Accession.id" if "Cellosaurus.Accession.id" in cell_meta.columns else None
    tissue_col = "tissueid" if "tissueid" in cell_meta.columns else (
        "ccle_primary_site" if "ccle_primary_site" in cell_meta.columns else None
    )
    disease_col = "Cellosaurus.Disease.Type" if "Cellosaurus.Disease.Type" in cell_meta.columns else (
        "ccle_primary_hist" if "ccle_primary_hist" in cell_meta.columns else None
    )

    source_drug = joined["drugid"].astype(str).str.strip()
    out = pd.DataFrame(
        {
            "cell_line_name": (
                cell_meta[name_col].reindex(cid).fillna(cid).astype(str).str.strip().to_numpy()
                if name_col is not None
                else cid.to_numpy()
            ),
            "rrid": (
                cell_meta[rrid_col].reindex(cid).fillna("").astype(str).str.strip().to_numpy()
                if rrid_col is not None
                else ""
            ),
            "source_drug_name": source_drug.to_numpy(),
            "drug_name": source_drug.map(canonical_drug_name).to_numpy(),
            "auc": auc.to_numpy(dtype=np.float64),
            "ic50_uM": ic50_uM.to_numpy(dtype=np.float64),
            "dataset": "CTRPv2",
        }
    )
    if tissue_col is not None:
        out["source_tissue"] = cell_meta[tissue_col].reindex(cid).fillna("").astype(str).str.strip().to_numpy()
    if disease_col is not None:
        out["source_disease"] = cell_meta[disease_col].reindex(cid).fillna("").astype(str).str.strip().to_numpy()
    if "HS" in joined.columns:
        out["hill_slope"] = pd.to_numeric(joined["HS"], errors="coerce").to_numpy(dtype=np.float64)
    if "E_inf" in joined.columns:
        out["lower_limit"] = pd.to_numeric(joined["E_inf"], errors="coerce").to_numpy(dtype=np.float64)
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

    def _pick(*candidates: str) -> pd.Series | None:
        for cand in candidates:
            orig = lower_map.get(cand.lower())
            if orig is not None:
                return df[orig]
        return None

    cell_s = _pick("ccl_name", "cell_line_name", "cell_line", "cellid")
    drug_s = _pick("cpd_name", "drug_name", "drugid", "master_cpd_id")
    rrid_s = _pick("rrid", "cellosaurus_id", "Cellosaurus.Accession.id")
    auc_s = _pick("auc", "area_under_curve")
    aac_s = _pick("aac", "aac_recomputed")
    ic50_s = _pick("ic50_um", "apparent_ec50_umol", "ec50_um", "ic50")
    tissue_s = _pick("ccle_primary_site", "tissueid", "source_tissue")
    disease_s = _pick("ccle_primary_hist", "source_disease")

    if auc_s is not None:
        auc = pd.to_numeric(auc_s, errors="coerce")
    elif aac_s is not None:
        auc = 1.0 - pd.to_numeric(aac_s, errors="coerce")
    else:
        auc = pd.Series(np.nan, index=df.index, dtype="float64")

    source_drug = _clean_str_col(drug_s) if drug_s is not None else pd.Series("", index=df.index)
    out = pd.DataFrame(
        {
            "cell_line_name": _clean_str_col(cell_s) if cell_s is not None else "",
            "drug_name": source_drug.map(canonical_drug_name),
            "source_drug_name": source_drug,
            "auc": auc,
            "ic50_uM": pd.to_numeric(ic50_s, errors="coerce") if ic50_s is not None else np.nan,
            "dataset": "CTRPv2",
        }
    )
    if rrid_s is not None:
        out["rrid"] = _clean_str_col(rrid_s)
    if tissue_s is not None:
        out["source_tissue"] = _clean_str_col(tissue_s)
    if disease_s is not None:
        out["source_disease"] = _clean_str_col(disease_s)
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
    """Deterministically map external cell-line rows to DepMap `ModelID`.

    Priority: `SangerModelID` -> `COSMICID` -> `RRID` -> `StrippedCellLineName`.
    Adds `ModelID` and `map_method` columns to a copy of `df`.
    """
    out = df.copy()
    if out.empty:
        out["ModelID"] = pd.Series(dtype="object")
        out["map_method"] = pd.Series(dtype="object")
        return out
    if model_df.empty:
        out["ModelID"] = ""
        out["map_method"] = "unmapped"
        return out

    m = model_df.copy()
    m["ModelID"] = _clean_str_col(m["ModelID"])
    m = m[m["ModelID"] != ""].drop_duplicates(subset=["ModelID"], keep="first")

    def _build_str_lookup(col_name: str, *, upper: bool = True) -> dict[str, str]:
        if col_name not in m.columns:
            return {}
        lookup: dict[str, str] = {}
        for mid, val in zip(m["ModelID"], m[col_name]):
            if pd.isna(val):
                continue
            s = str(val).strip()
            if not s:
                continue
            key = s.upper() if upper else s
            if key not in lookup:
                lookup[key] = mid
        return lookup

    sanger_lookup = _build_str_lookup("SangerModelID", upper=True)
    rrid_lookup = _build_str_lookup("RRID", upper=True)

    cosmic_lookup: dict[int, str] = {}
    if "COSMICID" in m.columns:
        cosmic_vals = pd.to_numeric(m["COSMICID"], errors="coerce")
        for mid, val in zip(m["ModelID"], cosmic_vals):
            if pd.notna(val) and np.isfinite(val):
                key = int(val)
                if key not in cosmic_lookup:
                    cosmic_lookup[key] = mid

    name_lookup: dict[str, str] = {}
    for col_name in ("StrippedCellLineName", "CellLineName", "CCLEName"):
        if col_name not in m.columns:
            continue
        for mid, val in zip(m["ModelID"], m[col_name]):
            if pd.isna(val):
                continue
            raw = str(val).strip()
            if col_name == "CCLEName" and "_" in raw:
                raw = raw.split("_", 1)[0]
            key = normalize_cell_name(raw)
            if key and key not in name_lookup:
                name_lookup[key] = mid

    mapped_id = pd.Series("", index=out.index, dtype="object")
    map_method = pd.Series("unmapped", index=out.index, dtype="object")

    def _find_col(*candidates: str) -> str | None:
        lower_cols = {str(c).lower(): c for c in out.columns}
        for cand in candidates:
            if cand.lower() in lower_cols:
                return lower_cols[cand.lower()]
        return None

    # 1. SangerModelID
    col = _find_col("SangerModelID", "sanger_model_id")
    if col is not None and sanger_lookup:
        keys = _clean_str_col(out[col]).str.upper()
        hit = keys.map(sanger_lookup)
        mask = (mapped_id == "") & hit.notna()
        mapped_id = mapped_id.mask(mask, hit)
        map_method = map_method.mask(mask, "SangerModelID")

    # 2. COSMICID
    col = _find_col("COSMICID", "cosmic_id")
    if col is not None and cosmic_lookup:
        nums = pd.to_numeric(out[col], errors="coerce")
        hit = nums.map(lambda v: cosmic_lookup.get(int(v)) if pd.notna(v) and np.isfinite(v) else None)
        mask = (mapped_id == "") & hit.notna()
        mapped_id = mapped_id.mask(mask, hit)
        map_method = map_method.mask(mask, "COSMICID")

    # 3. RRID
    col = _find_col("RRID", "rrid")
    if col is not None and rrid_lookup:
        keys = _clean_str_col(out[col]).str.upper()
        hit = keys.map(rrid_lookup)
        mask = (mapped_id == "") & hit.notna()
        mapped_id = mapped_id.mask(mask, hit)
        map_method = map_method.mask(mask, "RRID")

    # 4. StrippedCellLineName
    col = _find_col("StrippedCellLineName", "stripped_cell_line_name", "cell_line_name", "CellLineName", "ccl_name")
    if col is not None and name_lookup:
        keys = out[col].map(normalize_cell_name)
        hit = keys.map(name_lookup)
        mask = (mapped_id == "") & hit.notna()
        mapped_id = mapped_id.mask(mask, hit)
        map_method = map_method.mask(mask, "StrippedCellLineName")

    out["ModelID"] = mapped_id.astype(str)
    out["map_method"] = map_method.astype(str)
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
