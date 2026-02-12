#!/usr/bin/env python3
"""
Xenium ROI comparisons (ALLIN / Tumor / Control) across High/Low risk slides.

Outputs:
  - per-comparison DE tables (CSV) under ./xenium_roi_comparisons_out/
  - membership summary tables

Dependencies:
  pip install pandas numpy scipy anndata scanpy geopandas shapely pyarrow

Usage:
  python xenium_roi_compare.py
"""

from __future__ import annotations

import os
import re
import json
import math
import glob
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry import shape, Point
from shapely.ops import unary_union

import anndata as ad
import scanpy as sc

# ----------------------------
# USER CONFIG
# ----------------------------

HIGH_SLIDE_DIR = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_SLIDE_DIR  = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON = "/Users/puriaazadimoghadam/Downloads/high_annotation.geojson"
LOW_GEOJSON  = "/Users/puriaazadimoghadam/Downloads/Low_risk.geojson"

PIXEL_SIZE = 0.2125  # microns / pixel
ANNOTATIONS_ARE_PIXELS = True  # True if geojson coords are pixels -> convert to microns using PIXEL_SIZE

OUTDIR = "./xenium_roi_comparisons_out"
MIN_CELLS_PER_GROUP = 15  # skip comparisons if too few cells

# If a cell falls into multiple polygons of same class, that's fine.
# If a cell falls into multiple *classes* (e.g., ALLIN & Tumor overlap),
# we allow multi-membership so it can be included appropriately in union comparisons.
ALLOW_MULTI_CLASS_MEMBERSHIP = True

# ----------------------------
# Helpers: loading Xenium outputs
# ----------------------------

def _find_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

def load_xenium_anndata(slide_dir: str) -> ad.AnnData:
    """
    Tries common Xenium output layouts.
    We need:
      - expression matrix (cells x genes)
      - cell centroid coords (x, y) in microns
    """
    # 1) Cell metadata table (centroids)
    cells_csv = _find_first_existing([
        os.path.join(slide_dir, "cells.csv.gz"),
        os.path.join(slide_dir, "cells.csv"),
        os.path.join(slide_dir, "cell_metadata.csv.gz"),
        os.path.join(slide_dir, "cell_metadata.csv"),
    ])
    if cells_csv is None:
        raise FileNotFoundError(
            f"Could not find cells.csv(.gz) in {slide_dir}. "
            "Please locate the Xenium cell metadata CSV and update the paths list."
        )

    cells = pd.read_csv(cells_csv)
    # Common centroid columns: x_centroid, y_centroid (microns)
    # Some exports use 'x', 'y' or 'centroid_x', 'centroid_y'
    cand_x = ["x_centroid", "centroid_x", "x", "X", "x_location"]
    cand_y = ["y_centroid", "centroid_y", "y", "Y", "y_location"]

    xcol = next((c for c in cand_x if c in cells.columns), None)
    ycol = next((c for c in cand_y if c in cells.columns), None)
    if xcol is None or ycol is None:
        raise ValueError(
            f"Could not find centroid columns in {cells_csv}. "
            f"Columns are: {list(cells.columns)[:50]} ..."
        )

    # Need a stable cell id column to align with expression
    # Often: 'cell_id' or 'barcode' or 'cell'
    cand_id = ["cell_id", "barcode", "cell", "CellId", "cellID"]
    idcol = next((c for c in cand_id if c in cells.columns), None)
    if idcol is None:
        # fallback: first column if it looks like IDs
        idcol = cells.columns[0]

    cells = cells[[idcol, xcol, ycol]].copy()
    cells.columns = ["cell_id", "x", "y"]
    cells["cell_id"] = cells["cell_id"].astype(str)

    # 2) Expression matrix
    # Common: cell_feature_matrix.h5 or filtered_feature_bc_matrix.h5
    h5 = _find_first_existing([
        os.path.join(slide_dir, "cell_feature_matrix.h5"),
        os.path.join(slide_dir, "cell_feature_matrix", "filtered_feature_bc_matrix.h5"),
        os.path.join(slide_dir, "cell_feature_matrix", "raw_feature_bc_matrix.h5"),
    ])

    if h5 is not None:
        adata = sc.read_10x_h5(h5)
    else:
        # Try MTX layout
        mtx_dir = _find_first_existing([
            os.path.join(slide_dir, "cell_feature_matrix", "filtered_feature_bc_matrix"),
            os.path.join(slide_dir, "cell_feature_matrix"),
        ])
        if mtx_dir is None:
            raise FileNotFoundError(
                f"Could not find expression matrix under {slide_dir}.\n"
                "Expected e.g. cell_feature_matrix.h5 or cell_feature_matrix/filtered_feature_bc_matrix.h5 "
                "or MTX folder. Please update load_xenium_anndata()."
            )
        adata = sc.read_10x_mtx(mtx_dir, var_names="gene_symbols", make_unique=True)

    # Align cell metadata to expression barcodes/index
    # Sometimes adata.obs_names are barcodes that match cells.csv.gz; sometimes not.
    # We'll do an inner join.
    obs = pd.DataFrame(index=adata.obs_names.astype(str))
    obs["cell_id"] = obs.index.astype(str)

    merged = obs.merge(cells, on="cell_id", how="inner").set_index("cell_id")
    if merged.shape[0] < 0.5 * adata.n_obs:
        print(
            f"[WARN] Only matched {merged.shape[0]} / {adata.n_obs} cells between expression and cells.csv. "
            "If this is too low, check the ID columns."
        )

    # Subset adata to matched cells
    adata = adata[merged.index].copy()
    adata.obs["x"] = merged["x"].values
    adata.obs["y"] = merged["y"].values

    return adata

# ----------------------------
# Helpers: parsing GeoJSON region names
# ----------------------------

LABELS = {"ALLIN", "TUMOR", "CONTROL"}

@dataclass
class Region:
    patient_id: str
    label: str  # ALLIN / TUMOR / CONTROL
    region_name: str
    geometry: object  # shapely polygon

def parse_region_name(name: str) -> Tuple[str, str]:
    """
    Accepts names like:
      VS15-35430_ALLIN_2
      VS15-35430_ALLIN_1
      VS11-32932-ALLIN
      VS10-35884-Tumor_3
      VS10-35884_Control

    Returns (patient_id, label).
    """
    s = str(name).strip()

    # Normalize separators to underscores for parsing
    s_norm = s.replace("-", "_")

    # Find label token
    # Try exact tokens in the string
    label_found = None
    for lab in ["ALLIN", "Tumor", "TUMOR", "Control", "CONTROL"]:
        if re.search(rf"(^|_){re.escape(lab)}($|_)", s_norm, flags=re.IGNORECASE):
            label_found = lab.upper()
            break

    if label_found is None:
        # fallback: look for label at end without underscores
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

    # Patient id is everything before the first occurrence of the label token
    # Example: VS11_32932_ALLIN -> patient VS11_32932 (then convert back to original style if you want)
    m2 = re.search(rf"^(.*?)(?:_{label})(?:_|$)", s_norm, flags=re.IGNORECASE)
    if m2:
        patient = m2.group(1)
    else:
        # maybe label at end without underscore
        m3 = re.search(rf"^(.*?)(?:{label})$", s_norm, flags=re.IGNORECASE)
        if not m3:
            raise ValueError(f"Could not parse patient id from region name: {name}")
        patient = m3.group(1).rstrip("_")

    # Clean patient id: restore hyphen-ish style by using original prefix from s if possible
    patient = patient.strip("_")
    patient = patient.replace("__", "_")

    return patient, label

def load_regions(geojson_path: str, pixel_size: float, annotations_are_pixels: bool) -> List[Region]:
    gdf = gpd.read_file(geojson_path)
    if "name" not in gdf.columns:
        # Some exporters put name under properties.classification.name; but yours has properties.name -> "name"
        raise ValueError(f"GeoJSON {geojson_path} missing 'name' field. Columns: {list(gdf.columns)}")

    regions: List[Region] = []
    for _, row in gdf.iterrows():
        rname = row["name"]
        patient, label = parse_region_name(rname)

        geom = row.geometry
        if annotations_are_pixels:
            # Multiply coordinates by pixel_size to get microns
            # shapely affine scale:
            from shapely.affinity import scale as shp_scale
            geom = shp_scale(geom, xfact=pixel_size, yfact=pixel_size, origin=(0, 0))

        regions.append(Region(patient_id=patient, label=label, region_name=rname, geometry=geom))

    return regions

# ----------------------------
# Cell assignment to regions
# ----------------------------

def assign_cells_to_labels(
    adata: ad.AnnData,
    regions: List[Region],
) -> pd.DataFrame:
    """
    Returns a membership table with columns:
      cell_id, patient_id (optional), in_ALLIN, in_TUMOR, in_CONTROL
    NOTE: A cell can be in multiple labels if overlaps exist.
    """
    # Build per-label union geometries and also per-patient union geometries
    # For speed, use unary_union for each label and for each (patient,label).
    label_to_union = {}
    for lab in ["ALLIN", "TUMOR", "CONTROL"]:
        polys = [r.geometry for r in regions if r.label == lab]
        label_to_union[lab] = unary_union(polys) if len(polys) > 0 else None

    patient_label_to_union: Dict[Tuple[str, str], object] = {}
    patients = sorted(set(r.patient_id for r in regions))
    for pid in patients:
        for lab in ["ALLIN", "TUMOR", "CONTROL"]:
            polys = [r.geometry for r in regions if r.patient_id == pid and r.label == lab]
            patient_label_to_union[(pid, lab)] = unary_union(polys) if len(polys) > 0 else None

    cell_ids = adata.obs_names.astype(str).to_numpy()
    xs = adata.obs["x"].to_numpy()
    ys = adata.obs["y"].to_numpy()

    mem = pd.DataFrame({"cell_id": cell_ids, "x": xs, "y": ys})

    # Global (slide-level) membership flags
    for lab in ["ALLIN", "TUMOR", "CONTROL"]:
        union_geom = label_to_union[lab]
        if union_geom is None:
            mem[f"in_{lab}"] = False
            continue
        # point-in-polygon
        mem[f"in_{lab}"] = [union_geom.contains(Point(x, y)) for x, y in zip(xs, ys)]

    # Per-patient membership: we keep per-patient label membership as a dict-like column later,
    # but for DE we’ll build comparisons by subsetting using these unions.
    # We’ll store patient ids from annotation parsing:
    mem["patients_in_slide"] = None
    mem.attrs = {"patients": patients, "patient_label_to_union": patient_label_to_union}
    return mem

def subset_adata_by_union(adata: ad.AnnData, union_geom) -> ad.AnnData:
    if union_geom is None:
        return adata[:0].copy()
    mask = np.array([union_geom.contains(Point(x, y)) for x, y in zip(adata.obs["x"], adata.obs["y"])], dtype=bool)
    return adata[mask].copy()

# ----------------------------
# Differential expression runner
# ----------------------------

def prep_for_de(adata: ad.AnnData) -> ad.AnnData:
    a = adata.copy()
    # Basic normalization + log
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a

def run_de(
    adata_a: ad.AnnData,
    adata_b: ad.AnnData,
    label_a: str,
    label_b: str,
    out_csv: str,
) -> Optional[pd.DataFrame]:
    if adata_a.n_obs < MIN_CELLS_PER_GROUP or adata_b.n_obs < MIN_CELLS_PER_GROUP:
        print(f"[SKIP] {label_a} vs {label_b}: too few cells ({adata_a.n_obs}, {adata_b.n_obs})")
        return None

    # Combine and annotate group
    a = prep_for_de(adata_a)
    b = prep_for_de(adata_b)

    # Make same gene set (inner)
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

    res = sc.get.rank_genes_groups_df(comb, group=label_a)
    # scanpy returns columns: names, scores, logfoldchanges, pvals, pvals_adj
    res = res.rename(columns={"names": "gene"})
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    res.to_csv(out_csv, index=False)
    return res

# ----------------------------
# Comparison definitions (1–23)
# ----------------------------

def unions_for_slide(regions: List[Region]) -> Dict[str, object]:
    out = {}
    for lab in ["ALLIN", "TUMOR", "CONTROL"]:
        polys = [r.geometry for r in regions if r.label == lab]
        out[lab] = unary_union(polys) if len(polys) > 0 else None
    out["ALLIN_OR_TUMOR"] = unary_union(
        [r.geometry for r in regions if r.label in {"ALLIN", "TUMOR"}]
    ) if any(r.label in {"ALLIN", "TUMOR"} for r in regions) else None
    out["ALLIN_OR_TUMOR_OR_CONTROL"] = unary_union(
        [r.geometry for r in regions if r.label in {"ALLIN", "TUMOR", "CONTROL"}]
    ) if len(regions) > 0 else None
    return out

def unions_for_patient(regions: List[Region]) -> Dict[Tuple[str, str], object]:
    patients = sorted(set(r.patient_id for r in regions))
    out: Dict[Tuple[str, str], object] = {}
    for pid in patients:
        for lab in ["ALLIN", "TUMOR", "CONTROL", "ALLIN_OR_TUMOR"]:
            if lab == "ALLIN_OR_TUMOR":
                polys = [r.geometry for r in regions if r.patient_id == pid and r.label in {"ALLIN", "TUMOR"}]
            else:
                polys = [r.geometry for r in regions if r.patient_id == pid and r.label == lab]
            out[(pid, lab)] = unary_union(polys) if len(polys) > 0 else None
    return out

# ----------------------------
# Main
# ----------------------------

def main():
    os.makedirs(OUTDIR, exist_ok=True)

    # Load slides
    print("Loading Xenium outputs ...")
    adata_high = load_xenium_anndata(HIGH_SLIDE_DIR)
    adata_low  = load_xenium_anndata(LOW_SLIDE_DIR)

    # Load regions
    print("Loading GeoJSON annotations ...")
    regions_high = load_regions(HIGH_GEOJSON, PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)
    regions_low  = load_regions(LOW_GEOJSON,  PIXEL_SIZE, ANNOTATIONS_ARE_PIXELS)

    # Precompute unions
    u_high = unions_for_slide(regions_high)
    u_low  = unions_for_slide(regions_low)

    up_high = unions_for_patient(regions_high)
    up_low  = unions_for_patient(regions_low)

    # --- (1–6): within-slide, pooled and per-patient
    print("Running comparisons 1–6 (overall within each slide) ...")

    # We'll run these for BOTH slides, and store separately
    def run_within_slide(slide_name: str, adata: ad.AnnData, regions: List[Region], u: Dict[str, object], up: Dict[Tuple[str,str], object]):
        slide_out = os.path.join(OUTDIR, slide_name)
        os.makedirs(slide_out, exist_ok=True)

        # 1) ALLIN vs Control
        run_de(
            subset_adata_by_union(adata, u["ALLIN"]),
            subset_adata_by_union(adata, u["CONTROL"]),
            "ALLIN", "CONTROL",
            os.path.join(slide_out, "1_ALLIN_vs_CONTROL.csv")
        )
        # 2) Tumor vs Control
        run_de(
            subset_adata_by_union(adata, u["TUMOR"]),
            subset_adata_by_union(adata, u["CONTROL"]),
            "TUMOR", "CONTROL",
            os.path.join(slide_out, "2_TUMOR_vs_CONTROL.csv")
        )
        # 3) (ALLIN + Tumor) vs Control
        run_de(
            subset_adata_by_union(adata, u["ALLIN_OR_TUMOR"]),
            subset_adata_by_union(adata, u["CONTROL"]),
            "ALLIN_OR_TUMOR", "CONTROL",
            os.path.join(slide_out, "3_ALLIN_OR_TUMOR_vs_CONTROL.csv")
        )

        # 4–6) Per-patient vs that patient's control
        patients = sorted(set(r.patient_id for r in regions))
        per_patient_dir = os.path.join(slide_out, "per_patient")
        os.makedirs(per_patient_dir, exist_ok=True)

        rows = []
        for pid in patients:
            a_allin = subset_adata_by_union(adata, up[(pid, "ALLIN")])
            a_tumor = subset_adata_by_union(adata, up[(pid, "TUMOR")])
            a_ctrl  = subset_adata_by_union(adata, up[(pid, "CONTROL")])
            a_union = subset_adata_by_union(adata, up[(pid, "ALLIN_OR_TUMOR")])

            rows.append({
                "patient_id": pid,
                "n_allin": a_allin.n_obs,
                "n_tumor": a_tumor.n_obs,
                "n_ctrl": a_ctrl.n_obs,
                "n_allin_or_tumor": a_union.n_obs,
            })

            run_de(a_allin, a_ctrl, f"{pid}_ALLIN", f"{pid}_CONTROL",
                   os.path.join(per_patient_dir, f"4_{pid}_ALLIN_vs_CONTROL.csv"))
            run_de(a_tumor, a_ctrl, f"{pid}_TUMOR", f"{pid}_CONTROL",
                   os.path.join(per_patient_dir, f"5_{pid}_TUMOR_vs_CONTROL.csv"))
            run_de(a_union, a_ctrl, f"{pid}_ALLIN_OR_TUMOR", f"{pid}_CONTROL",
                   os.path.join(per_patient_dir, f"6_{pid}_ALLIN_OR_TUMOR_vs_CONTROL.csv"))

        pd.DataFrame(rows).to_csv(os.path.join(per_patient_dir, "patient_cell_counts.csv"), index=False)

    run_within_slide("high_risk_slide", adata_high, regions_high, u_high, up_high)
    run_within_slide("low_risk_slide",  adata_low,  regions_low,  u_low,  up_low)

    # --- (7–10): high vs low, label-specific
    print("Running comparisons 7–10 (high vs low label-specific) ...")
    run_de(
        subset_adata_by_union(adata_high, u_high["ALLIN"]),
        subset_adata_by_union(adata_low,  u_low["ALLIN"]),
        "HIGH_ALLIN", "LOW_ALLIN",
        os.path.join(OUTDIR, "7_HIGH_ALLIN_vs_LOW_ALLIN.csv")
    )
    run_de(
        subset_adata_by_union(adata_high, u_high["TUMOR"]),
        subset_adata_by_union(adata_low,  u_low["TUMOR"]),
        "HIGH_TUMOR", "LOW_TUMOR",
        os.path.join(OUTDIR, "8_HIGH_TUMOR_vs_LOW_TUMOR.csv")
    )
    run_de(
        subset_adata_by_union(adata_high, u_high["ALLIN"]),
        subset_adata_by_union(adata_low,  u_low["TUMOR"]),
        "HIGH_ALLIN", "LOW_TUMOR",
        os.path.join(OUTDIR, "9_HIGH_ALLIN_vs_LOW_TUMOR.csv")
    )
    run_de(
        subset_adata_by_union(adata_high, u_high["TUMOR"]),
        subset_adata_by_union(adata_low,  u_low["ALLIN"]),
        "HIGH_TUMOR", "LOW_ALLIN",
        os.path.join(OUTDIR, "10_HIGH_TUMOR_vs_LOW_ALLIN.csv")
    )

    # --- (11–16): high-only (already covered by running within_slide on high_risk_slide)
    # --- (17–22): low-only (already covered by running within_slide on low_risk_slide)
    # We add pointer CSVs for convenience
    pd.DataFrame([
        {"note": "Comparisons 11–16 are saved under ./xenium_roi_comparisons_out/high_risk_slide/"},
        {"note": "Comparisons 17–22 are saved under ./xenium_roi_comparisons_out/low_risk_slide/"},
    ]).to_csv(os.path.join(OUTDIR, "11_to_22_locations.csv"), index=False)

    # --- (23): all ALLIN + Tumor + Control of high risk vs low risk (combined tissue region coverage)
    print("Running comparison 23 (all labeled regions high vs low) ...")
    run_de(
        subset_adata_by_union(adata_high, u_high["ALLIN_OR_TUMOR_OR_CONTROL"]),
        subset_adata_by_union(adata_low,  u_low["ALLIN_OR_TUMOR_OR_CONTROL"]),
        "HIGH_ALL_LABELED", "LOW_ALL_LABELED",
        os.path.join(OUTDIR, "23_HIGH_all_labeled_vs_LOW_all_labeled.csv")
    )

    # Save a quick summary of how many cells fall into each global label for each slide
    def summarize(slide_name: str, adata: ad.AnnData, u: Dict[str, object]) -> Dict[str, object]:
        return {
            "slide": slide_name,
            "n_cells_total": adata.n_obs,
            "n_ALLIN": subset_adata_by_union(adata, u["ALLIN"]).n_obs,
            "n_TUMOR": subset_adata_by_union(adata, u["TUMOR"]).n_obs,
            "n_CONTROL": subset_adata_by_union(adata, u["CONTROL"]).n_obs,
            "n_ALLIN_OR_TUMOR": subset_adata_by_union(adata, u["ALLIN_OR_TUMOR"]).n_obs,
            "n_ALL_LABELED": subset_adata_by_union(adata, u["ALLIN_OR_TUMOR_OR_CONTROL"]).n_obs,
        }

    summary = pd.DataFrame([
        summarize("high_risk_slide", adata_high, u_high),
        summarize("low_risk_slide",  adata_low,  u_low),
    ])
    summary.to_csv(os.path.join(OUTDIR, "cell_count_summary.csv"), index=False)

    print(f"\nDone. Outputs written to: {os.path.abspath(OUTDIR)}")

if __name__ == "__main__":
    main()
