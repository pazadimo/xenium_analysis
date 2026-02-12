#!/usr/bin/env python3
"""
Xenium Option B (Pseudo-bulk) with ROI set-ops and multiple DE scenarios.

Data:
- 2 slides: one "high" risk slide and one "low" risk slide
- Each slide has multiple patients (you have 7 high + 7 low)
- GeoJSON v4 has per-patient regions; region naming like:
  "<patient id>_<class>_<optional number>" e.g. VS15-35430_ALLIN_2
  or with hyphen e.g. VS11-32932-ALLIN
- "AllTissue" class indicates whole-tissue ROI per patient
- There may also be a "Control" annotation class

What this script does:
1) Load Xenium counts (10x H5 / MTX), and cell centroids.
2) Load ROIs per class and compute membership masks per cell for ALLIN, Tumor, Control (and others if present).
   IMPORTANT: Forces ROI pixels->microns scaling using pixel_size=0.2125 (based on your bbox evidence).
3) Assign a single patient_id per cell using priority: AllTissue > ALLIN > Tumor > Control (fallback).
4) Run these DE scenarios:

A) High vs Low (patient-level pseudo-bulk) for:
  1. ALLIN(high) vs ALLIN(low)
  2. Tumor(high) vs Tumor(low)
  3. Union(ALLIN ∪ Tumor)(high) vs Union(ALLIN ∪ Tumor)(low)
  4. Overlap(ALLIN ∩ Tumor)(high) vs Overlap(ALLIN ∩ Tumor)(low)
  5. Subtract(ALLIN − Tumor)(high) vs Subtract(ALLIN − Tumor)(low)

B) Within-risk (paired by patient; design ~ patient_id + region_group) for:
  6. High: (ALLIN − Tumor) vs Tumor
  7. Low:  (ALLIN − Tumor) vs Tumor
  8. High: ALLIN vs Tumor
  9. Low:  ALLIN vs Tumor
  10. High: (ALLIN − Tumor) vs Overlap(ALLIN ∩ Tumor)
  11. Low:  (ALLIN − Tumor) vs Overlap(ALLIN ∩ Tumor)

  Added (Control-based) modes:
  12. High: Tumor vs Control
  13. Low:  Tumor vs Control
  14. Low:  ALLIN vs Control
  (High ALLIN vs Tumor is already #8; High ALLIN vs Tumor requested is covered.)

Outputs:
- CSVs written under OUTDIR_RESULTS (default: de_results_roi_comparisons)

Install:
pip install scanpy anndata pandas numpy scipy shapely pyarrow pydeseq2 matplotlib
"""

import os
import glob
import re
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from anndata import AnnData

from shapely.geometry import Point, shape
from shapely.strtree import STRtree
from shapely.affinity import scale as shp_scale

from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats


# =============================
# USER INPUTS
# =============================
HIGH_OUTDIR = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_OUTDIR  = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON = "/Users/puriaazadimoghadam/Downloads/High_annotation_v4.geojson"
LOW_GEOJSON  = "/Users/puriaazadimoghadam/Downloads/Low_annotation_v4.geojson"

PIXEL_SIZE = 0.2125
FORCE_ROI_PIXELS_TO_MICRONS = True

OUTDIR_RESULTS = "de_results_roi_comparisons_v2.2"
os.makedirs(OUTDIR_RESULTS, exist_ok=True)

N_CPUS = 8


# =============================
# Helpers
# =============================
def normalize_outdir(outdir: str) -> str:
    outdir = os.path.abspath(outdir)
    if os.path.isdir(os.path.join(outdir, "outs")):
        return os.path.join(outdir, "outs")
    return outdir


def find_any(outdir: str, patterns: list[str]) -> list[str]:
    hits = []
    for pat in patterns:
        hits.extend(glob.glob(os.path.join(outdir, pat), recursive=True))
    hits = sorted(set(hits), key=lambda p: (p.count(os.sep), len(p), p))
    return hits


def harmonize_cell_ids(ids: pd.Index) -> pd.Index:
    return pd.Index([str(x).strip() for x in ids])


PATIENT_ID_REGEX = re.compile(r"([A-Z]{2}\d{2}-\d{3,6})")  # e.g. VS12-33021


def parse_roi_name_and_class(roi_name: str, classification_name: str | None):
    s = (roi_name or "").strip()
    cls = (classification_name or "").strip()

    m = PATIENT_ID_REGEX.search(s)
    patient_id = m.group(1) if m else None

    s_norm = re.sub(r"[-]+", "_", s)  # tokenize-friendly
    parts = [p for p in s_norm.split("_") if p]
    region_idx = int(parts[-1]) if parts and parts[-1].isdigit() else None

    if cls and cls.lower() != "unclassified":
        class_token = cls
    else:
        class_token = None
        if patient_id:
            pid_norm = patient_id.replace("-", "_")
            if pid_norm in parts:
                i = parts.index(pid_norm)
                if i + 1 < len(parts):
                    class_token = parts[i + 1]
        if class_token is None:
            class_token = parts[1] if len(parts) > 1 else None

    return patient_id, class_token, region_idx


# =============================
# Xenium loaders
# =============================
def load_xenium_counts(outdir: str) -> AnnData:
    outdir = normalize_outdir(outdir)

    h5_candidates = find_any(outdir, [
        "**/cell_feature_matrix.h5",
        "**/filtered_feature_bc_matrix.h5",
        "**/raw_feature_bc_matrix.h5",
        "**/*feature*matrix*.h5",
        "**/*matrix*.h5",
    ])
    for h5 in h5_candidates:
        try:
            ad = sc.read_10x_h5(h5)
            ad.var_names_make_unique()
            print(f"[OK] Loaded count matrix: {h5}")
            return ad
        except Exception as e:
            print(f"[WARN] read_10x_h5 failed on {h5}: {e}")

    mtx_dirs = find_any(outdir, ["**/filtered_feature_bc_matrix", "**/raw_feature_bc_matrix"])
    for d in mtx_dirs:
        if not os.path.isdir(d):
            continue
        if not (os.path.exists(os.path.join(d, "matrix.mtx")) or os.path.exists(os.path.join(d, "matrix.mtx.gz"))):
            continue
        try:
            ad = sc.read_10x_mtx(d, var_names="gene_symbols", make_unique=True)
            print(f"[OK] Loaded count matrix: {d}")
            return ad
        except Exception as e:
            print(f"[WARN] read_10x_mtx failed on {d}: {e}")

    raise FileNotFoundError(f"Could not find Xenium count matrix under: {outdir}")


def load_xenium_centroids(outdir: str) -> pd.DataFrame:
    outdir = normalize_outdir(outdir)
    candidates = []
    candidates += find_any(outdir, ["**/cells.parquet", "**/*cells*.parquet"])
    candidates += find_any(outdir, ["**/cells.csv", "**/cells.csv.gz"])

    if not candidates:
        raise FileNotFoundError(f"Could not find cells.parquet/csv under: {outdir}")

    path = candidates[0]
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)

    xcol = next((c for c in ["x_centroid", "centroid_x", "x", "x_um"] if c in df.columns), None)
    ycol = next((c for c in ["y_centroid", "centroid_y", "y", "y_um"] if c in df.columns), None)
    cell_id_col = next((c for c in ["cell_id", "barcode", "cell_barcode"] if c in df.columns), None)

    if xcol is None or ycol is None or cell_id_col is None:
        raise ValueError(f"Could not infer centroid columns in {path}. Columns: {list(df.columns)[:80]}")

    out = df[[cell_id_col, xcol, ycol]].copy()
    out.columns = ["cell_id", "x", "y"]
    out["cell_id"] = out["cell_id"].astype(str).str.strip()
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)

    print(f"[OK] Loaded centroids: {path}")
    return out


# =============================
# ROI loading + membership masks
# =============================
def load_polygons_by_class(geojson_path: str):
    """
    Returns:
      class_to_polys: dict[str, list[shapely geom]]
      class_to_patient: dict[str, list[str]] aligned with polys
    """
    with open(geojson_path, "r") as f:
        gj = json.load(f)

    class_to_polys: dict[str, list] = {}
    class_to_patient: dict[str, list[str]] = {}

    for ft in gj.get("features", []):
        geom = ft.get("geometry")
        props = ft.get("properties", {}) or {}
        if geom is None:
            continue

        g = shape(geom)
        if g.is_empty:
            continue

        roi_name = str(props.get("name", "") or "").strip()
        cls = props.get("classification", {}) or {}
        cls_name = cls.get("name") if isinstance(cls, dict) else None

        patient_id, class_token, _ = parse_roi_name_and_class(roi_name, cls_name)
        if not patient_id or not class_token:
            continue

        class_token = str(class_token).strip()
        class_to_polys.setdefault(class_token, []).append(g)
        class_to_patient.setdefault(class_token, []).append(patient_id)

    if FORCE_ROI_PIXELS_TO_MICRONS:
        for c in list(class_to_polys.keys()):
            class_to_polys[c] = [shp_scale(g, xfact=PIXEL_SIZE, yfact=PIXEL_SIZE, origin=(0, 0)) for g in class_to_polys[c]]

    classes = sorted(class_to_polys.keys())
    print(f"[OK] Loaded ROI classes from {geojson_path}: {classes}")
    # bbox QC (post conversion)
    all_polys = [g for polys in class_to_polys.values() for g in polys]
    minx = min(g.bounds[0] for g in all_polys); maxx = max(g.bounds[2] for g in all_polys)
    miny = min(g.bounds[1] for g in all_polys); maxy = max(g.bounds[3] for g in all_polys)
    print("[QC] ROI bbox (post conversion):", (minx, miny, maxx, maxy))
    return class_to_polys, class_to_patient


def compute_membership(cells_df: pd.DataFrame, class_to_polys: dict, class_to_patient: dict):
    """
    For each class, compute:
      - boolean membership: in_<class>
      - patient assignment for that class: patient_<class>
    """
    out = cells_df.copy()
    pts = [Point(float(x), float(y)) for x, y in out[["x", "y"]].to_numpy()]

    for cls, polys in class_to_polys.items():
        tree = STRtree(polys)
        patients = class_to_patient[cls]

        in_cls = np.zeros(len(out), dtype=bool)
        pid_cls = np.array([None] * len(out), dtype=object)

        for i, pt in enumerate(pts):
            cand = tree.query(pt)  # shapely 2.x: indices
            if len(cand) == 0:
                continue
            hit = None
            for j in cand:
                j = int(j)
                if polys[j].contains(pt):
                    hit = j
                    break
            if hit is not None:
                in_cls[i] = True
                pid_cls[i] = patients[hit]

        out[f"in_{cls.lower()}"] = in_cls
        out[f"patient_{cls.lower()}"] = pid_cls

    return out


def assign_patient_from_priority(df: pd.DataFrame):
    """
    Choose a single patient_id per cell using priority:
      AllTissue > ALLIN > Tumor > Control
    Uses patient_* columns computed by compute_membership.
    """
    df = df.copy()

    priority = ["alltissue", "allin", "tumor", "control"]
    cand_cols = [f"patient_{p}" for p in priority if f"patient_{p}" in df.columns]

    def pick_pid(row):
        for col in cand_cols:
            v = row[col]
            if pd.notna(v):
                return v
        return None

    df["patient_id"] = df.apply(pick_pid, axis=1)
    return df


# =============================
# Region-set masks
# =============================
def region_mask(obs: pd.DataFrame, mode: str) -> np.ndarray:
    """
    modes:
      allin
      tumor
      control
      union_allin_tumor
      overlap_allin_tumor
      allin_minus_tumor
    """
    in_allin = obs.get("in_allin", pd.Series(False, index=obs.index)).to_numpy(dtype=bool)
    in_tumor = obs.get("in_tumor", pd.Series(False, index=obs.index)).to_numpy(dtype=bool)
    in_control = obs.get("in_control", pd.Series(False, index=obs.index)).to_numpy(dtype=bool)

    if mode == "allin":
        return in_allin
    if mode == "tumor":
        return in_tumor
    if mode == "control":
        return in_control
    if mode == "union_allin_tumor":
        return in_allin | in_tumor
    if mode == "overlap_allin_tumor":
        return in_allin & in_tumor
    if mode == "allin_minus_tumor":
        return in_allin & (~in_tumor)

    raise ValueError(f"Unknown mode: {mode}")


# =============================
# Pseudobulk + DE
# =============================
def pseudobulk_counts(adata: AnnData, group_key: str) -> pd.DataFrame:
    X = adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)

    groups = adata.obs[group_key]
    valid = groups.notna()
    ad = adata[valid].copy()
    groups = ad.obs[group_key].astype("category")

    codes = groups.cat.codes.to_numpy()
    n_cells = ad.n_obs
    n_groups = len(groups.cat.categories)

    G = sp.csr_matrix((np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), codes)),
                      shape=(n_cells, n_groups))
    pb = (G.T @ ad.X).astype(np.int64)

    return pd.DataFrame(pb.toarray(), index=groups.cat.categories.astype(str), columns=ad.var_names.astype(str))


def pseudobulk_counts_multiindex(adata: AnnData, keys: list[str]) -> pd.DataFrame:
    """
    Pseudobulk by multiple keys (e.g., ['patient_id', 'region_group']).
    Returns a dataframe with a MultiIndex.
    """
    X = adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)

    dfk = adata.obs[keys].copy()
    valid = dfk.notna().all(axis=1)
    ad = adata[valid].copy()
    dfk = ad.obs[keys].astype(str)

    group = dfk.apply(lambda r: "||".join(r.values), axis=1).astype("category")
    codes = group.cat.codes.to_numpy()

    n_cells = ad.n_obs
    n_groups = len(group.cat.categories)

    G = sp.csr_matrix((np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), codes)),
                      shape=(n_cells, n_groups))
    pb = (G.T @ ad.X).astype(np.int64)

    idx = pd.MultiIndex.from_tuples(
        [tuple(s.split("||")) for s in group.cat.categories],
        names=keys
    )
    return pd.DataFrame(pb.toarray(), index=idx, columns=ad.var_names.astype(str))


def run_deseq2_high_vs_low(counts_df: pd.DataFrame, meta_df: pd.DataFrame, out_csv: str):
    """
    High vs Low DE, design ~ risk
    """
    counts_df = counts_df.loc[:, (counts_df.sum(axis=0) >= 10)]

    n_high = (meta_df["risk"] == "high").sum()
    n_low = (meta_df["risk"] == "low").sum()
    if n_high < 2 or n_low < 2:
        raise ValueError(f"Not enough replicates for DESeq2: high={n_high}, low={n_low}")

    dds = DeseqDataSet(
        counts=counts_df.astype(int),
        metadata=meta_df,
        design_factors="risk",
        refit_cooks=True,
        n_cpus=N_CPUS,
    )
    dds.deseq2()
    stats = DeseqStats(dds, contrast=("risk", "high", "low"), n_cpus=N_CPUS)
    stats.summary()
    res = stats.results_df.sort_values("padj")
    res.to_csv(out_csv)
    print(f"[OK] Saved: {out_csv}")
    return res


def run_deseq2_within_risk_blocked(counts_df: pd.DataFrame, meta_df: pd.DataFrame, out_csv: str):
    """
    Within-risk DE, design ~ patient_id + region_group
    Contrast: region_group A vs B (A=target, B=reference)
    """
    counts_df = counts_df.loc[:, (counts_df.sum(axis=0) >= 10)]

    vc = meta_df["region_group"].value_counts()
    if vc.min() < 2:
        raise ValueError(f"Not enough samples per region_group for DESeq2:\n{vc}")

    try:
        dds = DeseqDataSet(
            counts=counts_df.astype(int),
            metadata=meta_df,
            design="~ patient_id + region_group",
            refit_cooks=True,
            n_cpus=N_CPUS,
        )
    except TypeError:
        dds = DeseqDataSet(
            counts=counts_df.astype(int),
            metadata=meta_df,
            design_factors=["patient_id", "region_group"],
            refit_cooks=True,
            n_cpus=N_CPUS,
        )

    dds.deseq2()
    stats = DeseqStats(dds, contrast=("region_group", "A", "B"), n_cpus=N_CPUS)
    stats.summary()
    res = stats.results_df.sort_values("padj")
    res.to_csv(out_csv)
    print(f"[OK] Saved: {out_csv}")
    return res


# =============================
# Slide wrapper
# =============================
def load_slide(outdir: str, geojson_path: str, risk_label: str) -> AnnData:
    ad = load_xenium_counts(outdir)
    cent = load_xenium_centroids(outdir)

    ad.obs_names = harmonize_cell_ids(ad.obs_names)
    cent["cell_id"] = cent["cell_id"].astype(str).str.strip()

    class_to_polys, class_to_patient = load_polygons_by_class(geojson_path)
    cent2 = compute_membership(cent, class_to_polys, class_to_patient)
    cent2 = assign_patient_from_priority(cent2)

    print(f"[QC] {risk_label}: cell bbox:", (cent2["x"].min(), cent2["y"].min(), cent2["x"].max(), cent2["y"].max()))
    print(f"[QC] {risk_label}: patient-assigned fraction = {cent2['patient_id'].notna().mean():.3f}")
    print(f"[QC] {risk_label}: unique patients (assigned) = {pd.Series(cent2['patient_id']).dropna().nunique()}")
    if "patient_alltissue" in cent2.columns:
        print(f"[QC] {risk_label}: cells in AllTissue = {cent2['patient_alltissue'].notna().sum()}")

    cent2 = cent2.set_index("cell_id")
    shared = ad.obs_names.intersection(cent2.index)
    if len(shared) == 0:
        raise RuntimeError(
            f"No shared cell IDs for {risk_label}. "
            f"Example count IDs {list(ad.obs_names[:5])}, centroid IDs {list(cent2.index[:5])}"
        )

    ad = ad[shared].copy()
    ad.obs = ad.obs.join(cent2.loc[shared, :])
    ad.obs["risk"] = risk_label
    ad.obs_names_make_unique()
    return ad


# =============================
# Scenario runners
# =============================
def run_high_vs_low_region_comparison(adata: AnnData, mode: str, name: str):
    """
    High vs Low for a region selection (mode)
    """
    mask = region_mask(adata.obs, mode)
    ad_sub = adata[mask].copy()
    ad_sub = ad_sub[ad_sub.obs["patient_id"].notna()].copy()

    print(f"\n=== {name} ===")
    print("[QC] unique patients per risk:\n", ad_sub.obs.groupby("risk")["patient_id"].nunique())
    print("[QC] cells per risk:\n", ad_sub.obs["risk"].value_counts())

    pb = pseudobulk_counts(ad_sub, "patient_id")

    meta = (
        ad_sub.obs[["patient_id", "risk"]]
        .dropna()
        .groupby("patient_id")["risk"]
        .agg(lambda s: s.value_counts().index[0])
        .to_frame()
    )
    meta.index = meta.index.astype(str)
    meta["risk"] = pd.Categorical(meta["risk"], categories=["low", "high"])

    pb = pb.loc[meta.index]

    out_csv = os.path.join(OUTDIR_RESULTS, f"DE_{name}.csv")
    return run_deseq2_high_vs_low(pb, meta, out_csv)


def run_within_risk_region_de(adata: AnnData, risk: str, mode_a: str, mode_b: str, name: str):
    """
    Within one risk group:
      region A vs region B
    using design ~ patient_id + region_group (patient-blocked).
    """
    ad_r = adata[adata.obs["risk"] == risk].copy()

    mask_a = region_mask(ad_r.obs, mode_a)
    mask_b = region_mask(ad_r.obs, mode_b)

    ad_a = ad_r[mask_a].copy()
    ad_b = ad_r[mask_b].copy()

    ad_a = ad_a[ad_a.obs["patient_id"].notna()].copy()
    ad_b = ad_b[ad_b.obs["patient_id"].notna()].copy()

    ad_a.obs["region_group"] = "A"
    ad_b.obs["region_group"] = "B"

    ad_rb = ad_a.concatenate(ad_b, join="inner", batch_key=None, index_unique="-")
    ad_rb.var_names_make_unique()

    pb = pseudobulk_counts_multiindex(ad_rb, ["patient_id", "region_group"])

    meta = pb.index.to_frame(index=False)
    meta["patient_id"] = meta["patient_id"].astype(str)
    meta["region_group"] = pd.Categorical(meta["region_group"], categories=["B", "A"])  # B reference

    pb_simple = pb.copy()
    pb_simple.index = pb_simple.index.map(lambda t: f"{t[0]}__{t[1]}")
    meta.index = pb_simple.index

    print(f"\n=== {name} ===")
    print("[QC] samples per region_group:\n", meta["region_group"].value_counts())
    print("[QC] unique patients:", meta["patient_id"].nunique())

    out_csv = os.path.join(OUTDIR_RESULTS, f"DE_{name}.csv")
    return run_deseq2_within_risk_blocked(pb_simple, meta, out_csv)


# =============================
# Main
# =============================
def main():
    print("\n=== Loading slides ===")
    ad_high = load_slide(HIGH_OUTDIR, HIGH_GEOJSON, "high")
    ad_low  = load_slide(LOW_OUTDIR,  LOW_GEOJSON,  "low")

    print("\n=== Concatenating ===")
    adata = ad_high.concatenate(
        ad_low,
        join="inner",
        batch_key="slide_batch",
        batch_categories=["high_slide", "low_slide"],
        index_unique="-",
    )
    adata.var_names_make_unique()

    print("[QC] total cells:", adata.n_obs)
    print("[QC] unique patients per risk:\n", adata.obs.groupby("risk")["patient_id"].nunique())
    print("[QC] total unique patients (assigned):", pd.Series(adata.obs["patient_id"]).dropna().nunique())

    # Optional: confirm Control exists (if annotated)
    if "in_control" in adata.obs.columns:
        print("[QC] cells in Control:", int(adata.obs["in_control"].sum()))
    else:
        print("[QC] no Control class found (no in_control column).")

    # -------------------------
    # A) High vs Low (patient-level)
    # -------------------------
    run_high_vs_low_region_comparison(adata, "allin", "1_ALLIN_high_vs_low")
    run_high_vs_low_region_comparison(adata, "tumor", "2_Tumor_high_vs_low")
    run_high_vs_low_region_comparison(adata, "union_allin_tumor", "3_Union_ALLIN_Tumor_high_vs_low")
    run_high_vs_low_region_comparison(adata, "overlap_allin_tumor", "4_Overlap_ALLIN_Tumor_high_vs_low")
    run_high_vs_low_region_comparison(adata, "allin_minus_tumor", "5_ALLIN_minus_Tumor_high_vs_low")

    # -------------------------
    # B) Within-risk (patient-blocked)
    # -------------------------
    run_within_risk_region_de(
        adata, risk="high",
        mode_a="allin_minus_tumor", mode_b="tumor",
        name="6_High_ALLINminusTumor_vs_Tumor"
    )

    run_within_risk_region_de(
        adata, risk="low",
        mode_a="allin_minus_tumor", mode_b="tumor",
        name="7_Low_ALLINminusTumor_vs_Tumor"
    )

    # Requested: High ALLIN vs Tumor (already present)
    run_within_risk_region_de(
        adata, risk="high",
        mode_a="allin", mode_b="tumor",
        name="8_High_ALLIN_vs_Tumor"
    )

    run_within_risk_region_de(
        adata, risk="low",
        mode_a="allin", mode_b="tumor",
        name="9_Low_ALLIN_vs_Tumor"
    )

    run_within_risk_region_de(
        adata, risk="high",
        mode_a="allin_minus_tumor", mode_b="overlap_allin_tumor",
        name="10_High_ALLINminusTumor_vs_OverlapALLIN_Tumor"
    )

    run_within_risk_region_de(
        adata, risk="low",
        mode_a="allin_minus_tumor", mode_b="overlap_allin_tumor",
        name="11_Low_ALLINminusTumor_vs_OverlapALLIN_Tumor"
    )

    # -------------------------
    # Added: Control-based scenarios (within-risk, patient-blocked)
    # -------------------------
    # Requested: High Tumor vs Control
    run_within_risk_region_de(
        adata, risk="high",
        mode_a="tumor", mode_b="control",
        name="12_High_Tumor_vs_Control"
    )

    # Requested: Low Tumor vs Control
    run_within_risk_region_de(
        adata, risk="low",
        mode_a="tumor", mode_b="control",
        name="13_Low_Tumor_vs_Control"
    )


    # Requested: High Tumor vs Control
    run_within_risk_region_de(
        adata, risk="high",
        mode_a="allin", mode_b="control",
        name="14_High_ALLIN_vs_Control"
    )

    # Requested: Low ALLIN vs Control
    run_within_risk_region_de(
        adata, risk="low",
        mode_a="allin", mode_b="control",
        name="15_Low_ALLIN_vs_Control"
    )

    print("\n[DONE] Saved all results under:", OUTDIR_RESULTS)


if __name__ == "__main__":
    main()
