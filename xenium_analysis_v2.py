#!/usr/bin/env python3
"""
Xenium ROI comparisons (ALLIN / Tumor / Control) with overlap-aware sets + consensus markers.

Key additions:
- Overlap handling per patient: ALLIN_only, Tumor_only, Overlap
- Patient-aware detection/mean matrices for "expressed in ALLIN"
- Final goal lists:
    High-specific: expressed in HIGH ALLIN (most patients) AND not detected anywhere in LOW slide
    Low-specific: expressed in LOW  ALLIN (most patients) AND not detected anywhere in HIGH slide
where "not detected anywhere" = detection rate in ALL cells on slide <= NOT_DET_RATE

Dependencies:
  pip install pandas numpy scipy anndata scanpy geopandas shapely pyarrow

Run:
  python xenium_roi_compare_v2.py
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep as shp_prep

import anndata as ad
import scanpy as sc

# ----------------------------
# USER CONFIG
# ----------------------------

HIGH_SLIDE_DIR = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_SLIDE_DIR  = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON = "/Users/puriaazadimoghadam/Downloads/high_annotation.geojson"
LOW_GEOJSON  = "/Users/puriaazadimoghadam/Downloads/Low_risk.geojson"

PIXEL_SIZE = 0.2125  # microns/pixel
ANNOTATIONS_ARE_PIXELS = True  # if geojson coords are in pixels -> convert to microns via PIXEL_SIZE

OUTDIR = "./xenium_roi_comparisons_out_v2"

# DE settings
MIN_CELLS_PER_GROUP = 30

# "Expressed in patient ALLIN" definition
USE_ALLIN_ONLY_FOR_SIGNATURE = False  # True uses ALLIN_only; False uses ALLIN (includes overlap)
EXP_DET_RATE   = 0.10   # % cells with counts > 0
EXP_MEAN_LOG1P = 0.50   # mean log1p(norm) threshold

# "Not expressed anywhere on slide" definition (your requirement)
# detection rate in ALL CELLS of slide <= this threshold counts as "not detected"
NOT_DET_RATE = 0.001  # 0.1% of all slide cells

# Consensus requirement ("repeated for most patients")
MIN_PATIENTS_SUPPORT = None  # if None -> auto = ceil(0.7 * nPatients)

# ----------------------------
# Xenium loading helpers
# ----------------------------

def _find_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

def load_xenium_anndata(slide_dir: str) -> ad.AnnData:
    """
    Load expression + cell centroids from a Xenium output folder.
    Tries common locations (h5 or mtx) and cells.csv(.gz) for centroids.
    """
    cells_csv = _find_first_existing([
        os.path.join(slide_dir, "cells.csv.gz"),
        os.path.join(slide_dir, "cells.csv"),
        os.path.join(slide_dir, "cell_metadata.csv.gz"),
        os.path.join(slide_dir, "cell_metadata.csv"),
    ])
    if cells_csv is None:
        raise FileNotFoundError(f"Could not find cells.csv(.gz) in {slide_dir}")

    cells = pd.read_csv(cells_csv)

    cand_x = ["x_centroid", "centroid_x", "x", "X", "x_location"]
    cand_y = ["y_centroid", "centroid_y", "y", "Y", "y_location"]
    xcol = next((c for c in cand_x if c in cells.columns), None)
    ycol = next((c for c in cand_y if c in cells.columns), None)
    if xcol is None or ycol is None:
        raise ValueError(f"Could not find centroid columns in {cells_csv}. Columns: {list(cells.columns)[:50]} ...")

    cand_id = ["cell_id", "barcode", "cell", "CellId", "cellID"]
    idcol = next((c for c in cand_id if c in cells.columns), None)
    if idcol is None:
        idcol = cells.columns[0]

    cells = cells[[idcol, xcol, ycol]].copy()
    cells.columns = ["cell_id", "x", "y"]
    cells["cell_id"] = cells["cell_id"].astype(str)

    h5 = _find_first_existing([
        os.path.join(slide_dir, "cell_feature_matrix.h5"),
        os.path.join(slide_dir, "cell_feature_matrix", "filtered_feature_bc_matrix.h5"),
        os.path.join(slide_dir, "cell_feature_matrix", "raw_feature_bc_matrix.h5"),
    ])
    if h5 is not None:
        adata = sc.read_10x_h5(h5)
    else:
        mtx_dir = _find_first_existing([
            os.path.join(slide_dir, "cell_feature_matrix", "filtered_feature_bc_matrix"),
            os.path.join(slide_dir, "cell_feature_matrix"),
        ])
        if mtx_dir is None:
            raise FileNotFoundError(f"Could not find expression matrix under {slide_dir}")
        adata = sc.read_10x_mtx(mtx_dir, var_names="gene_symbols", make_unique=True)

    obs = pd.DataFrame(index=adata.obs_names.astype(str))
    obs["cell_id"] = obs.index.astype(str)
    merged = obs.merge(cells, on="cell_id", how="inner").set_index("cell_id")

    if merged.shape[0] < 0.5 * adata.n_obs:
        print(f"[WARN] matched {merged.shape[0]} / {adata.n_obs} cells between expression and cells.csv")

    adata = adata[merged.index].copy()
    adata.obs["x"] = merged["x"].values
    adata.obs["y"] = merged["y"].values
    return adata

# ----------------------------
# GeoJSON parsing
# ----------------------------

@dataclass
class Region:
    patient_id: str
    label: str   # ALLIN / TUMOR / CONTROL
    region_name: str
    geometry: object

def parse_region_name(name: str) -> Tuple[str, str]:
    """
    Accepts names like:
      VS15-35430_ALLIN_2
      VS15-35430_ALLIN_1
      VS11-32932-ALLIN
      VS10-35884-Tumor_3
      VS10-35884_Control

    Returns (patient_id, label) where label in {ALLIN,TUMOR,CONTROL}.
    """
    s = str(name).strip()
    s_norm = s.replace("-", "_")

    label_found = None
    for lab in ["ALLIN", "Tumor", "TUMOR", "Control", "CONTROL"]:
        if re.search(rf"(^|_){re.escape(lab)}($|_)", s_norm, flags=re.IGNORECASE):
            label_found = lab.upper()
            break
    if label_found is None:
        m = re.search(r"(ALLIN|TUMOR|CONTROL)$", s_norm, flags=re.IGNORECASE)
        if m:
            label_found = m.group(1).upper()
        else:
            raise ValueError(f"Could not parse label from region name: {name}")

    if label_found == "TUMOR":
        label = "TUMOR"
    elif label_found == "CONTROL":
        label = "CONTROL"
    else:
        label = "ALLIN"

    m2 = re.search(rf"^(.*?)(?:_{label})(?:_|$)", s_norm, flags=re.IGNORECASE)
    if m2:
        patient = m2.group(1)
    else:
        m3 = re.search(rf"^(.*?)(?:{label})$", s_norm, flags=re.IGNORECASE)
        if not m3:
            raise ValueError(f"Could not parse patient id from region name: {name}")
        patient = m3.group(1).rstrip("_")

    patient = patient.strip("_").replace("__", "_")
    return patient, label

def load_regions(geojson_path: str, pixel_size: float, annotations_are_pixels: bool) -> List[Region]:
    gdf = gpd.read_file(geojson_path)
    if "name" not in gdf.columns:
        raise ValueError(f"GeoJSON {geojson_path} missing 'name' field. Columns: {list(gdf.columns)}")

    regions: List[Region] = []
    for _, row in gdf.iterrows():
        rname = row["name"]
        patient, label = parse_region_name(rname)
        geom = row.geometry

        if annotations_are_pixels:
            from shapely.affinity import scale as shp_scale
            geom = shp_scale(geom, xfact=pixel_size, yfact=pixel_size, origin=(0, 0))

        regions.append(Region(patient_id=patient, label=label, region_name=rname, geometry=geom))
    return regions

# ----------------------------
# Geometry unions and subsetting
# ----------------------------

def union_geom(regions: List[Region], patient: Optional[str]=None, labels: Optional[Set[str]]=None):
    geoms = []
    for r in regions:
        if patient is not None and r.patient_id != patient:
            continue
        if labels is not None and r.label not in labels:
            continue
        geoms.append(r.geometry)
    if len(geoms) == 0:
        return None
    return unary_union(geoms)

def subset_adata_by_union(adata: ad.AnnData, geom_union) -> ad.AnnData:
    if geom_union is None:
        return adata[:0].copy()
    prepared = shp_prep(geom_union)
    xs = adata.obs["x"].to_numpy()
    ys = adata.obs["y"].to_numpy()
    mask = np.fromiter((prepared.contains(Point(x, y)) for x, y in zip(xs, ys)), dtype=bool, count=len(xs))
    return adata[mask].copy()

# ----------------------------
# Normalization utilities
# ----------------------------

def normalize_log1p(adata: ad.AnnData) -> ad.AnnData:
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a

def run_de(
    adata_a: ad.AnnData,
    adata_b: ad.AnnData,
    label_a: str,
    label_b: str,
    out_csv: str,
    min_cells: int = MIN_CELLS_PER_GROUP
) -> Optional[pd.DataFrame]:
    if adata_a.n_obs < min_cells or adata_b.n_obs < min_cells:
        print(f"[SKIP] {label_a} vs {label_b}: too few cells ({adata_a.n_obs}, {adata_b.n_obs})")
        return None

    a = normalize_log1p(adata_a)
    b = normalize_log1p(adata_b)

    common = a.var_names.intersection(b.var_names)
    a = a[:, common].copy()
    b = b[:, common].copy()

    comb = ad.concat([a, b], join="inner", label="group", keys=[label_a, label_b])
    comb.obs["group"] = comb.obs["group"].astype(str)

    sc.tl.rank_genes_groups(
        comb,
        groupby="group",
        groups=[label_a],
        reference=label_b,
        method="wilcoxon",
        n_genes=comb.n_vars,
    )
    res = sc.get.rank_genes_groups_df(comb, group=label_a).rename(columns={"names": "gene"})
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    res.to_csv(out_csv, index=False)
    return res

# ----------------------------
# Detection / mean matrices (patient-aware)
# ----------------------------

def detection_and_mean(adata_log: ad.AnnData) -> Tuple[np.ndarray, np.ndarray]:
    """
    For a log1p-normalized AnnData, compute per-gene:
      det_rate = fraction of cells with raw counts > 0 (using X before log? Here we only have log X.)
    Because we already log1p, "detected" means log1p(x) > 0 => x > 0.
    Returns (det_rate, mean_expr) as numpy arrays aligned to adata_log.var_names.
    """
    X = adata_log.X
    if not isinstance(X, np.ndarray):
        X = X.toarray()
    det = (X > 0).mean(axis=0)
    mean = X.mean(axis=0)
    return det, mean

def build_patient_gene_table(
    adata: ad.AnnData,
    regions: List[Region],
    slide_name: str,
    outdir: str,
) -> pd.DataFrame:
    """
    Builds a long table:
      patient_id, set_name, gene, det_rate, mean_log1p, n_cells
    for sets: ALLIN, TUMOR, CONTROL, ALLIN_only, TUMOR_only, OVERLAP, ANY_ANNOTATED
    """
    patients = sorted(set(r.patient_id for r in regions))
    a_all = normalize_log1p(adata)  # normalize once

    records = []
    for pid in patients:
        g_allin   = union_geom(regions, patient=pid, labels={"ALLIN"})
        g_tumor   = union_geom(regions, patient=pid, labels={"TUMOR"})
        g_ctrl    = union_geom(regions, patient=pid, labels={"CONTROL"})
        g_any     = union_geom(regions, patient=pid, labels={"ALLIN","TUMOR","CONTROL"})

        # Derived geometries
        # ALLIN_only = ALLIN minus Tumor
        # Tumor_only = Tumor minus ALLIN
        # Overlap = intersection
        g_allin_only = None
        g_tumor_only = None
        g_overlap = None
        if g_allin is not None and g_tumor is not None:
            g_allin_only = g_allin.difference(g_tumor)
            g_tumor_only = g_tumor.difference(g_allin)
            g_overlap = g_allin.intersection(g_tumor)
        elif g_allin is not None and g_tumor is None:
            g_allin_only = g_allin
        elif g_tumor is not None and g_allin is None:
            g_tumor_only = g_tumor

        sets = [
            ("ALLIN", g_allin),
            ("TUMOR", g_tumor),
            ("CONTROL", g_ctrl),
            ("ALLIN_only", g_allin_only),
            ("TUMOR_only", g_tumor_only),
            ("OVERLAP", g_overlap),
            ("ANY_ANNOTATED", g_any),
        ]

        for set_name, geom in sets:
            sub = subset_adata_by_union(a_all, geom)  # NOTE: a_all already log1p normalized
            n = sub.n_obs
            if n == 0:
                continue
            det, mean = detection_and_mean(sub)
            genes = sub.var_names.to_numpy()

            # store long
            for g, d, m in zip(genes, det, mean):
                records.append({
                    "slide": slide_name,
                    "patient_id": pid,
                    "set": set_name,
                    "gene": g,
                    "det_rate": float(d),
                    "mean_log1p": float(m),
                    "n_cells": int(n),
                })

    df = pd.DataFrame.from_records(records)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, f"{slide_name}_patient_gene_detection_long.csv"), index=False)
    return df

def slidewide_detection(adata: ad.AnnData, slide_name: str, outdir: str) -> pd.DataFrame:
    """
    Compute slide-wide detection rate across ALL cells on slide (your "any region" requirement).
    """
    a = normalize_log1p(adata)
    det, mean = detection_and_mean(a)
    df = pd.DataFrame({
        "slide": slide_name,
        "gene": a.var_names.to_numpy(),
        "det_rate_all_cells": det,
        "mean_log1p_all_cells": mean
    })
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, f"{slide_name}_slidewide_detection.csv"), index=False)
    return df

# ----------------------------
# Consensus marker selection
# ----------------------------

def pick_consensus_markers(
    high_long: pd.DataFrame,
    low_long: pd.DataFrame,
    high_slidewide: pd.DataFrame,
    low_slidewide: pd.DataFrame,
    outdir: str
):
    """
    Create two lists:
      - high_specific_allin_genes.csv
      - low_specific_allin_genes.csv

    Rule:
      High-specific gene g if:
        expressed in ALLIN (or ALLIN_only) in >= K high patients
        AND not detected anywhere in low slide: det_rate_all_cells(low) <= NOT_DET_RATE
      Low-specific similarly.

    "Expressed in patient":
      det_rate >= EXP_DET_RATE AND mean_log1p >= EXP_MEAN_LOG1P
    """
    os.makedirs(outdir, exist_ok=True)

    target_set = "ALLIN_only" if USE_ALLIN_ONLY_FOR_SIGNATURE else "ALLIN"

    # Determine K automatically if not set
    high_patients = sorted(high_long["patient_id"].unique().tolist())
    low_patients  = sorted(low_long["patient_id"].unique().tolist())
    if MIN_PATIENTS_SUPPORT is None:
        K_high = int(np.ceil(0.7 * len(high_patients)))
        K_low  = int(np.ceil(0.7 * len(low_patients)))
    else:
        K_high = MIN_PATIENTS_SUPPORT
        K_low  = MIN_PATIENTS_SUPPORT

    # Slidewide "not detected anywhere"
    low_notdet = set(low_slidewide.loc[low_slidewide["det_rate_all_cells"] <= NOT_DET_RATE, "gene"].astype(str))
    high_notdet = set(high_slidewide.loc[high_slidewide["det_rate_all_cells"] <= NOT_DET_RATE, "gene"].astype(str))

    # Build patient-by-gene expressed boolean for ALLIN (or ALLIN_only)
    def expressed_patients(long_df: pd.DataFrame, set_name: str) -> Dict[str, Set[str]]:
        sub = long_df[long_df["set"] == set_name].copy()
        sub["is_expr"] = (sub["det_rate"] >= EXP_DET_RATE) & (sub["mean_log1p"] >= EXP_MEAN_LOG1P)
        # gene -> set(patient_id) where expressed
        out: Dict[str, Set[str]] = {}
        for (g, grp) in sub.groupby("gene"):
            pats = set(grp.loc[grp["is_expr"], "patient_id"].astype(str))
            if len(pats) > 0:
                out[str(g)] = pats
        return out

    high_expr = expressed_patients(high_long, target_set)
    low_expr  = expressed_patients(low_long,  target_set)

    # High-specific: expressed in high patients >=K_high AND gene ∈ low_notdet
    high_specific = []
    for g, pats in high_expr.items():
        if len(pats) >= K_high and g in low_notdet:
            high_specific.append((g, len(pats)))

    # Low-specific: expressed in low patients >=K_low AND gene ∈ high_notdet
    low_specific = []
    for g, pats in low_expr.items():
        if len(pats) >= K_low and g in high_notdet:
            low_specific.append((g, len(pats)))

    high_specific = sorted(high_specific, key=lambda x: (-x[1], x[0]))
    low_specific  = sorted(low_specific,  key=lambda x: (-x[1], x[0]))

    # Make output tables with extra info: slidewide det/mean and example patient list
    low_det_map = dict(zip(low_slidewide["gene"].astype(str), low_slidewide["det_rate_all_cells"]))
    low_mean_map = dict(zip(low_slidewide["gene"].astype(str), low_slidewide["mean_log1p_all_cells"]))
    high_det_map = dict(zip(high_slidewide["gene"].astype(str), high_slidewide["det_rate_all_cells"]))
    high_mean_map = dict(zip(high_slidewide["gene"].astype(str), high_slidewide["mean_log1p_all_cells"]))

    def build_table(items, expr_map, other_det_map, other_mean_map, tag: str) -> pd.DataFrame:
        rows = []
        for g, n_pats in items:
            pats = sorted(list(expr_map.get(g, set())))
            rows.append({
                "gene": g,
                "n_patients_support": n_pats,
                "patients_supporting": ",".join(pats),
                f"other_slide_det_rate_all_cells({tag})": float(other_det_map.get(g, np.nan)),
                f"other_slide_mean_log1p_all_cells({tag})": float(other_mean_map.get(g, np.nan)),
            })
        return pd.DataFrame(rows)

    high_tbl = build_table(high_specific, high_expr, low_det_map, low_mean_map, "LOW")
    low_tbl  = build_table(low_specific,  low_expr,  high_det_map, high_mean_map, "HIGH")

    high_tbl.to_csv(os.path.join(outdir, "HIGH_specific_ALLIN_genes.csv"), index=False)
    low_tbl.to_csv(os.path.join(outdir, "LOW_specific_ALLIN_genes.csv"), index=False)

    # Save thresholds and K
    meta = pd.DataFrame([{
        "USE_ALLIN_ONLY_FOR_SIGNATURE": USE_ALLIN_ONLY_FOR_SIGNATURE,
        "EXP_DET_RATE": EXP_DET_RATE,
        "EXP_MEAN_LOG1P": EXP_MEAN_LOG1P,
        "NOT_DET_RATE": NOT_DET_RATE,
        "K_high": K_high,
        "K_low": K_low,
        "n_high_patients": len(high_patients),
        "n_low_patients": len(low_patients),
    }])
    meta.to_csv(os.path.join(outdir, "consensus_marker_params.csv"), index=False)

    print(f"[OK] Wrote consensus marker lists to {outdir}")

# ----------------------------
# Your original comparisons (1–23) + extra overlap DE
# ----------------------------

def run_all_comparisons(slide_name: str, adata: ad.AnnData, regions: List[Region], outdir: str):
    """
    Runs within-slide comparisons and per-patient comparisons.
    Also runs overlap-aware DE (ALLIN_only, Tumor_only, Overlap).
    """
    slide_out = os.path.join(outdir, slide_name)
    os.makedirs(slide_out, exist_ok=True)

    # Slide-level unions
    g_allin   = union_geom(regions, labels={"ALLIN"})
    g_tumor   = union_geom(regions, labels={"TUMOR"})
    g_ctrl    = union_geom(regions, labels={"CONTROL"})
    g_allin_or_tumor = union_geom(regions, labels={"ALLIN", "TUMOR"})
    g_any_annotated  = union_geom(regions, labels={"ALLIN","TUMOR","CONTROL"})

    # (1) ALLIN vs Control
    run_de(subset_adata_by_union(adata, g_allin),
           subset_adata_by_union(adata, g_ctrl),
           "ALLIN", "CONTROL",
           os.path.join(slide_out, "1_ALLIN_vs_CONTROL.csv"))

    # (2) Tumor vs Control
    run_de(subset_adata_by_union(adata, g_tumor),
           subset_adata_by_union(adata, g_ctrl),
           "TUMOR", "CONTROL",
           os.path.join(slide_out, "2_TUMOR_vs_CONTROL.csv"))

    # (3) (ALLIN + Tumor) vs Control
    run_de(subset_adata_by_union(adata, g_allin_or_tumor),
           subset_adata_by_union(adata, g_ctrl),
           "ALLIN_OR_TUMOR", "CONTROL",
           os.path.join(slide_out, "3_ALLIN_OR_TUMOR_vs_CONTROL.csv"))

    # Per-patient
    patients = sorted(set(r.patient_id for r in regions))
    per_patient_dir = os.path.join(slide_out, "per_patient")
    os.makedirs(per_patient_dir, exist_ok=True)

    # Record cell counts + overlap fractions
    rows = []

    for pid in patients:
        p_allin = union_geom(regions, patient=pid, labels={"ALLIN"})
        p_tumor = union_geom(regions, patient=pid, labels={"TUMOR"})
        p_ctrl  = union_geom(regions, patient=pid, labels={"CONTROL"})
        p_union = union_geom(regions, patient=pid, labels={"ALLIN","TUMOR"})
        p_any   = union_geom(regions, patient=pid, labels={"ALLIN","TUMOR","CONTROL"})

        # Derived
        p_allin_only = None
        p_tumor_only = None
        p_overlap = None
        if p_allin is not None and p_tumor is not None:
            p_allin_only = p_allin.difference(p_tumor)
            p_tumor_only = p_tumor.difference(p_allin)
            p_overlap = p_allin.intersection(p_tumor)
        elif p_allin is not None and p_tumor is None:
            p_allin_only = p_allin
        elif p_tumor is not None and p_allin is None:
            p_tumor_only = p_tumor

        a_allin = subset_adata_by_union(adata, p_allin)
        a_tumor = subset_adata_by_union(adata, p_tumor)
        a_ctrl  = subset_adata_by_union(adata, p_ctrl)
        a_union = subset_adata_by_union(adata, p_union)
        a_any   = subset_adata_by_union(adata, p_any)

        a_allin_only = subset_adata_by_union(adata, p_allin_only)
        a_tumor_only = subset_adata_by_union(adata, p_tumor_only)
        a_overlap    = subset_adata_by_union(adata, p_overlap)

        # overlap fraction (ALLIN ∩ Tumor)/(ALLIN ∪ Tumor)
        inter = a_overlap.n_obs
        uni   = a_union.n_obs
        overlap_frac = float(inter / uni) if uni > 0 else np.nan

        rows.append({
            "patient_id": pid,
            "n_allin": a_allin.n_obs,
            "n_tumor": a_tumor.n_obs,
            "n_ctrl": a_ctrl.n_obs,
            "n_allin_or_tumor": a_union.n_obs,
            "n_overlap": a_overlap.n_obs,
            "overlap_frac": overlap_frac,
            "n_allin_only": a_allin_only.n_obs,
            "n_tumor_only": a_tumor_only.n_obs,
            "n_any_annotated": a_any.n_obs,
        })

        # (4) ALLIN per patient vs CTRL per patient
        run_de(a_allin, a_ctrl, f"{pid}_ALLIN", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"4_{pid}_ALLIN_vs_CONTROL.csv"))

        # (5) Tumor per patient vs CTRL per patient
        run_de(a_tumor, a_ctrl, f"{pid}_TUMOR", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"5_{pid}_TUMOR_vs_CONTROL.csv"))

        # (6) (ALLIN + Tumor) per patient vs CTRL per patient
        run_de(a_union, a_ctrl, f"{pid}_ALLIN_OR_TUMOR", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"6_{pid}_ALLIN_OR_TUMOR_vs_CONTROL.csv"))

        # Extra overlap-aware comparisons (per patient)
        run_de(a_allin_only, a_ctrl, f"{pid}_ALLIN_only", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"X1_{pid}_ALLIN_only_vs_CONTROL.csv"))

        run_de(a_tumor_only, a_ctrl, f"{pid}_TUMOR_only", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"X2_{pid}_TUMOR_only_vs_CONTROL.csv"))

        run_de(a_overlap, a_ctrl, f"{pid}_OVERLAP", f"{pid}_CONTROL",
               os.path.join(per_patient_dir, f"X3_{pid}_OVERLAP_vs_CONTROL.csv"))

        run_de(a_allin_only, a_tumor_only, f"{pid}_ALLIN_only", f"{pid}_TUMOR_only",
               os.path.join(per_patient_dir, f"X4_{pid}_ALLIN_only_vs_TUMOR_only.csv"))

    pd.DataFrame(rows).to_csv(os.path.join(per_patient_dir, "patient_cell_counts_with_overlap.csv"), index=False)

    # Save slide-level cell counts
    slide_counts = pd.DataFrame([{
        "slide": slide_name,
        "n_cells_total": int(adata.n_obs),
        "n_ALLIN": int(subset_adata_by_union(adata, g_allin).n_obs),
        "n_TUMOR": int(subset_adata_by_union(adata, g_tumor).n_obs),
        "n_CONTROL": int(subset_adata_by_union(adata, g_ctrl).n_obs),
        "n_ALLIN_OR_TUMOR": int(subset_adata_by_union(adata, g_allin_or_tumor).n_obs),
        "n_ANY_ANNOTATED": int(subset_adata_by_union(adata, g_any_annotated).n_obs),
    }])
    slide_counts.to_csv(os.path.join(slide_out, "cell_count_summary.csv"), index=False)

def main():
    os.makedirs(OUTDIR, exist_ok=True)

    print("Loading Xenium slides ...")
    adata_high = load_xenium_anndata(HIGH_SLIDE_DIR)
    adata_low  = load_xenium_anndata(LOW_SLIDE_DIR)

    print("Loading GeoJSON regions ...")
    regions_high = load_regions(HIGH_GEOJSON, PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)
    regions_low  = load_regions(LOW_GEOJSON,  PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)

    # 1) Run all within-slide comparisons (includes per-patient + overlap-aware DE)
    print("Running within-slide DE comparisons (plus overlap-aware per-patient DE) ...")
    run_all_comparisons("high_risk_slide", adata_high, regions_high, OUTDIR)
    run_all_comparisons("low_risk_slide",  adata_low,  regions_low,  OUTDIR)

    # 2) Cross-slide comparisons (7–10) + global (23)
    print("Running cross-slide DE comparisons (7–10, 23) ...")
    g_high_allin = union_geom(regions_high, labels={"ALLIN"})
    g_low_allin  = union_geom(regions_low,  labels={"ALLIN"})
    g_high_tumor = union_geom(regions_high, labels={"TUMOR"})
    g_low_tumor  = union_geom(regions_low,  labels={"TUMOR"})
    g_high_any   = union_geom(regions_high, labels={"ALLIN","TUMOR","CONTROL"})
    g_low_any    = union_geom(regions_low,  labels={"ALLIN","TUMOR","CONTROL"})

    run_de(subset_adata_by_union(adata_high, g_high_allin),
           subset_adata_by_union(adata_low,  g_low_allin),
           "HIGH_ALLIN", "LOW_ALLIN",
           os.path.join(OUTDIR, "7_HIGH_ALLIN_vs_LOW_ALLIN.csv"))

    run_de(subset_adata_by_union(adata_high, g_high_tumor),
           subset_adata_by_union(adata_low,  g_low_tumor),
           "HIGH_TUMOR", "LOW_TUMOR",
           os.path.join(OUTDIR, "8_HIGH_TUMOR_vs_LOW_TUMOR.csv"))

    run_de(subset_adata_by_union(adata_high, g_high_allin),
           subset_adata_by_union(adata_low,  g_low_tumor),
           "HIGH_ALLIN", "LOW_TUMOR",
           os.path.join(OUTDIR, "9_HIGH_ALLIN_vs_LOW_TUMOR.csv"))

    run_de(subset_adata_by_union(adata_high, g_high_tumor),
           subset_adata_by_union(adata_low,  g_low_allin),
           "HIGH_TUMOR", "LOW_ALLIN",
           os.path.join(OUTDIR, "10_HIGH_TUMOR_vs_LOW_ALLIN.csv"))

    run_de(subset_adata_by_union(adata_high, g_high_any),
           subset_adata_by_union(adata_low,  g_low_any),
           "HIGH_ANY_ANNOTATED", "LOW_ANY_ANNOTATED",
           os.path.join(OUTDIR, "23_HIGH_any_annotated_vs_LOW_any_annotated.csv"))

    # 3) Build detection/mean matrices per patient and slidewide
    print("Building patient-level detection/mean tables ...")
    det_dir = os.path.join(OUTDIR, "detection_tables")
    high_long = build_patient_gene_table(adata_high, regions_high, "high_risk_slide", det_dir)
    low_long  = build_patient_gene_table(adata_low,  regions_low,  "low_risk_slide",  det_dir)

    print("Computing slidewide detection (ALL cells on slide) ...")
    high_slidewide = slidewide_detection(adata_high, "high_risk_slide", det_dir)
    low_slidewide  = slidewide_detection(adata_low,  "low_risk_slide",  det_dir)

    # 4) Consensus marker lists with your "not detected in ANY region" definition
    print("Selecting consensus ALLIN markers with 'not detected anywhere on other slide' constraint ...")
    cons_dir = os.path.join(OUTDIR, "consensus_markers")
    pick_consensus_markers(high_long, low_long, high_slidewide, low_slidewide, cons_dir)

    print(f"\nDone. Outputs written to: {os.path.abspath(OUTDIR)}")

if __name__ == "__main__":
    main()
