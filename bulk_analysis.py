#!/usr/bin/env python3
"""
Xenium pseudobulk high-vs-low risk analysis (patients as replicates)

Exports:
  1) cell_to_patient mapping (per slide)
  2) per-slide masks: ALLIN / TUMOR / CONTROL / ALLIN_OR_TUMOR / ALL_LABELED
  3) pseudobulk matrices per region-type: patients x genes (counts)
  4) final DE CSVs: HIGH vs LOW (per region-type)

Dependencies:
  pip install pandas numpy scipy statsmodels anndata scanpy geopandas shapely pyarrow

Usage example:
  python xenium_pseudobulk_high_low.py \
    --high_slide "/path/to/high/output-..." \
    --low_slide  "/path/to/low/output-..." \
    --high_geojson "/path/to/high_annotation.geojson" \
    --low_geojson  "/path/to/Low_risk.geojson" \
    --pixel_size 0.2125 \
    --annotations_are_pixels 1 \
    --outdir "./xenium_pseudobulk_out"
"""

from __future__ import annotations

import os
import re
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

from scipy import sparse
from scipy.stats import ttest_ind
import statsmodels.stats.multitest as smm

import anndata as ad
import scanpy as sc


# ----------------------------
# GeoJSON region parsing
# ----------------------------

@dataclass
class Region:
    patient_id: str
    label: str  # ALLIN / TUMOR / CONTROL
    region_name: str
    geometry: object  # shapely geometry


def parse_region_name(name: str) -> Tuple[str, str]:
    """
    Accepts names like:
      VS15-35430_ALLIN_2
      VS15-35430_ALLIN_1
      VS11-32932-ALLIN
      VS10-35884-Tumor_3
      VS10-35884_Control

    Returns: (patient_id, label in {ALLIN, TUMOR, CONTROL})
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

    # patient id is prefix before _LABEL
    m2 = re.search(rf"^(.*?)(?:_{label})(?:_|$)", s_norm, flags=re.IGNORECASE)
    if m2:
        patient = m2.group(1)
    else:
        # label at end without underscore
        m3 = re.search(rf"^(.*?)(?:{label})$", s_norm, flags=re.IGNORECASE)
        if not m3:
            raise ValueError(f"Could not parse patient id from region name: {name}")
        patient = m3.group(1).rstrip("_")

    patient = patient.strip("_").replace("__", "_")
    return patient, label


def load_regions(geojson_path: str, pixel_size: float, annotations_are_pixels: bool) -> List[Region]:
    gdf = gpd.read_file(geojson_path)
    if "name" not in gdf.columns:
        raise ValueError(f"GeoJSON missing 'name' field. Columns: {list(gdf.columns)}")

    regions: List[Region] = []
    for _, row in gdf.iterrows():
        rname = row["name"]
        pid, lab = parse_region_name(rname)
        geom = row.geometry
        if annotations_are_pixels:
            from shapely.affinity import scale as shp_scale
            geom = shp_scale(geom, xfact=pixel_size, yfact=pixel_size, origin=(0, 0))
        regions.append(Region(patient_id=pid, label=lab, region_name=rname, geometry=geom))
    return regions


def unions_for_patient(regions: List[Region]) -> Dict[Tuple[str, str], object]:
    patients = sorted(set(r.patient_id for r in regions))
    out: Dict[Tuple[str, str], object] = {}
    for pid in patients:
        for lab in ["ALLIN", "TUMOR", "CONTROL", "ALLIN_OR_TUMOR", "ALL_LABELED"]:
            if lab == "ALLIN_OR_TUMOR":
                polys = [r.geometry for r in regions if r.patient_id == pid and r.label in {"ALLIN", "TUMOR"}]
            elif lab == "ALL_LABELED":
                polys = [r.geometry for r in regions if r.patient_id == pid and r.label in {"ALLIN", "TUMOR", "CONTROL"}]
            else:
                polys = [r.geometry for r in regions if r.patient_id == pid and r.label == lab]
            out[(pid, lab)] = unary_union(polys) if len(polys) > 0 else None
    return out


def unions_for_slide(regions: List[Region]) -> Dict[str, object]:
    out = {}
    for lab in ["ALLIN", "TUMOR", "CONTROL"]:
        polys = [r.geometry for r in regions if r.label == lab]
        out[lab] = unary_union(polys) if len(polys) > 0 else None

    out["ALLIN_OR_TUMOR"] = unary_union([r.geometry for r in regions if r.label in {"ALLIN", "TUMOR"}]) \
        if any(r.label in {"ALLIN", "TUMOR"} for r in regions) else None

    out["ALL_LABELED"] = unary_union([r.geometry for r in regions if r.label in {"ALLIN", "TUMOR", "CONTROL"}]) \
        if len(regions) > 0 else None
    return out


# ----------------------------
# Xenium loader (robust-ish)
# ----------------------------

def _find_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def load_xenium_anndata(slide_dir: str) -> ad.AnnData:
    """
    Loads cell expression (raw counts) + centroid coordinates (microns).
    """
    slide_dir = str(slide_dir)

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
        raise ValueError(f"Could not find centroid columns in {cells_csv}. Columns: {list(cells.columns)[:50]}")

    cand_id = ["cell_id", "barcode", "cell", "CellId", "cellID"]
    idcol = next((c for c in cand_id if c in cells.columns), None)
    if idcol is None:
        idcol = cells.columns[0]

    cells = cells[[idcol, xcol, ycol]].copy()
    cells.columns = ["cell_id", "x", "y"]
    cells["cell_id"] = cells["cell_id"].astype(str)

    # Expression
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
            raise FileNotFoundError(
                f"Could not find expression matrix under {slide_dir}. "
                "Expected cell_feature_matrix.h5 or cell_feature_matrix/filtered_feature_bc_matrix.h5 or MTX."
            )
        adata = sc.read_10x_mtx(mtx_dir, var_names="gene_symbols", make_unique=True)

    # align IDs
    obs = pd.DataFrame(index=adata.obs_names.astype(str))
    obs["cell_id"] = obs.index.astype(str)
    merged = obs.merge(cells, on="cell_id", how="inner").set_index("cell_id")

    adata = adata[merged.index].copy()
    adata.obs["x"] = merged["x"].values
    adata.obs["y"] = merged["y"].values

    # Ensure counts are in X (should already be for 10x loaders)
    return adata


# ----------------------------
# Cell assignment: patient + masks
# ----------------------------

def assign_cells_patient_and_masks(
    adata: ad.AnnData,
    regions: List[Region],
    slide_union: Dict[str, object],
    patient_union: Dict[Tuple[str, str], object],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Returns:
      mapping_df: per-cell mapping with patient_id and slide-level mask flags
      masks: dict of boolean masks per region type for slide-level unions
    """
    cell_ids = adata.obs_names.astype(str).to_numpy()
    xs = adata.obs["x"].to_numpy()
    ys = adata.obs["y"].to_numpy()

    # slide-level masks
    masks: Dict[str, np.ndarray] = {}
    for key in ["ALLIN", "TUMOR", "CONTROL", "ALLIN_OR_TUMOR", "ALL_LABELED"]:
        geom = slide_union.get(key)
        if geom is None:
            masks[key] = np.zeros(len(cell_ids), dtype=bool)
        else:
            gprep = prep(geom)
            masks[key] = np.array([gprep.contains(Point(x, y)) for x, y in zip(xs, ys)], dtype=bool)

    # patient assignment: assign patient if cell is in ANY labeled region for that patient
    patients = sorted(set(r.patient_id for r in regions))
    patient_geom = {pid: patient_union[(pid, "ALL_LABELED")] for pid in patients}

    patient_id = np.array([""] * len(cell_ids), dtype=object)
    assigned = np.zeros(len(cell_ids), dtype=bool)

    # For speed, pre-prepare geometries
    prepared = {pid: prep(g) for pid, g in patient_geom.items() if g is not None}

    for i, (x, y) in enumerate(zip(xs, ys)):
        p = Point(x, y)
        hit_pid = None
        for pid, gprep in prepared.items():
            if gprep.contains(p):
                hit_pid = pid
                break
        if hit_pid is not None:
            patient_id[i] = hit_pid
            assigned[i] = True

    mapping_df = pd.DataFrame({
        "cell_id": cell_ids,
        "x": xs,
        "y": ys,
        "patient_id": patient_id,
        "assigned_to_patient": assigned,
        "in_ALLIN": masks["ALLIN"],
        "in_TUMOR": masks["TUMOR"],
        "in_CONTROL": masks["CONTROL"],
        "in_ALLIN_OR_TUMOR": masks["ALLIN_OR_TUMOR"],
        "in_ALL_LABELED": masks["ALL_LABELED"],
    })

    return mapping_df, masks


# ----------------------------
# Pseudobulk + DE
# ----------------------------

def pseudobulk_by_patient(adata: ad.AnnData, mapping_df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """
    Returns: patients x genes matrix of summed counts (raw counts)
    Only includes cells assigned to a patient and selected by mask.
    """
    keep = mask & mapping_df["assigned_to_patient"].to_numpy()
    if keep.sum() == 0:
        return pd.DataFrame(columns=adata.var_names)

    sub = adata[keep].copy()
    pats = mapping_df.loc[keep, "patient_id"].astype(str).to_numpy()

    X = sub.X
    if sparse.issparse(X):
        X = X.tocsr()

    uniq = pd.unique(pats)
    rows = []
    for pid in uniq:
        idx = np.where(pats == pid)[0]
        if len(idx) == 0:
            continue
        if sparse.issparse(sub.X):
            v = np.asarray(sub.X[idx].sum(axis=0)).ravel()
        else:
            v = sub.X[idx].sum(axis=0)
        rows.append(pd.Series(v, index=sub.var_names, name=pid))

    if not rows:
        return pd.DataFrame(columns=sub.var_names)
    out = pd.DataFrame(rows)
    out.index.name = "patient_id"
    return out


def log_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=1).replace(0, np.nan)
    cpm = counts.div(lib, axis=0) * 1e6
    return np.log1p(cpm)


def de_high_vs_low(pbulk: pd.DataFrame, high_patients: set, low_patients: set, min_patients=3) -> pd.DataFrame:
    """
    Pseudobulk DE: logCPM + Welch t-test + BH FDR
    """
    # Keep only valid patients
    keep = list((high_patients | low_patients) & set(pbulk.index))
    pbulk = pbulk.loc[keep].copy()

    grp = pd.Series(index=pbulk.index, dtype=str)
    grp.loc[list(high_patients & set(pbulk.index))] = "HIGH"
    grp.loc[list(low_patients & set(pbulk.index))] = "LOW"
    grp = grp.dropna()

    pbulk = pbulk.loc[grp.index]
    Y = log_cpm(pbulk).replace([np.inf, -np.inf], np.nan)

    high = Y.loc[grp[grp == "HIGH"].index]
    low  = Y.loc[grp[grp == "LOW"].index]

    if high.shape[0] < min_patients or low.shape[0] < min_patients:
        raise ValueError(f"Too few patients: HIGH={high.shape[0]} LOW={low.shape[0]} (min={min_patients})")

    t, p = ttest_ind(high.values, low.values, axis=0, equal_var=False, nan_policy="omit")
    lfc = high.mean(axis=0).values - low.mean(axis=0).values
    padj = smm.multipletests(p, method="fdr_bh")[1]

    res = pd.DataFrame({
        "gene": Y.columns,
        "logFC_high_minus_low": lfc,
        "pval": p,
        "padj": padj,
        "mean_logCPM_high": high.mean(axis=0).values,
        "mean_logCPM_low": low.mean(axis=0).values,
        "n_high_patients": high.shape[0],
        "n_low_patients": low.shape[0],
    }).sort_values(["padj", "pval"])

    return res


# ----------------------------
# Main
# ----------------------------

def save_masks_npz(masks: Dict[str, np.ndarray], outpath: Path):
    np.savez_compressed(outpath, **{k: v.astype(np.uint8) for k, v in masks.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high_slide", required=True)
    ap.add_argument("--low_slide", required=True)
    ap.add_argument("--high_geojson", required=True)
    ap.add_argument("--low_geojson", required=True)

    ap.add_argument("--pixel_size", type=float, default=0.2125)
    ap.add_argument("--annotations_are_pixels", type=int, default=1)

    ap.add_argument("--outdir", default="./xenium_pseudobulk_out")
    ap.add_argument("--min_patients", type=int, default=3)

    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    annotations_are_pixels = bool(args.annotations_are_pixels)

    print("Loading Xenium slides ...")
    adata_high = load_xenium_anndata(args.high_slide)
    adata_low  = load_xenium_anndata(args.low_slide)

    print("Loading regions ...")
    regions_high = load_regions(args.high_geojson, args.pixel_size, annotations_are_pixels)
    regions_low  = load_regions(args.low_geojson,  args.pixel_size, annotations_are_pixels)

    u_high = unions_for_slide(regions_high)
    u_low  = unions_for_slide(regions_low)
    up_high = unions_for_patient(regions_high)
    up_low  = unions_for_patient(regions_low)

    # Assign + export mapping/masks for each slide
    print("Assigning cells to patients + building masks (HIGH) ...")
    map_high, masks_high = assign_cells_patient_and_masks(adata_high, regions_high, u_high, up_high)
    high_dir = outdir / "high"
    high_dir.mkdir(exist_ok=True)

    map_high.to_csv(high_dir / "cell_to_patient_and_masks.csv", index=False)
    save_masks_npz(masks_high, high_dir / "masks_slidelevel.npz")

    print("Assigning cells to patients + building masks (LOW) ...")
    map_low, masks_low = assign_cells_patient_and_masks(adata_low, regions_low, u_low, up_low)
    low_dir = outdir / "low"
    low_dir.mkdir(exist_ok=True)

    map_low.to_csv(low_dir / "cell_to_patient_and_masks.csv", index=False)
    save_masks_npz(masks_low, low_dir / "masks_slidelevel.npz")

    # Build pseudobulk matrices for each region-type
    region_types = ["ALLIN", "TUMOR", "CONTROL", "ALLIN_OR_TUMOR", "ALL_LABELED"]

    print("Building pseudobulk matrices ...")
    pb_dir = outdir / "pseudobulk"
    pb_dir.mkdir(exist_ok=True)

    # patient sets
    high_patients = set(map_high.loc[map_high["assigned_to_patient"], "patient_id"].unique().tolist())
    low_patients  = set(map_low.loc[map_low["assigned_to_patient"], "patient_id"].unique().tolist())

    # Save patient list
    pd.DataFrame({"high_patients": sorted(high_patients)}).to_csv(outdir / "high_patients.csv", index=False)
    pd.DataFrame({"low_patients": sorted(low_patients)}).to_csv(outdir / "low_patients.csv", index=False)

    # Build PB + DE per region type
    de_dir = outdir / "DE_high_vs_low"
    de_dir.mkdir(exist_ok=True)

    for rt in region_types:
        print(f"  - {rt}")

        pb_high = pseudobulk_by_patient(adata_high, map_high, masks_high[rt])
        pb_low  = pseudobulk_by_patient(adata_low,  map_low,  masks_low[rt])

        # align genes
        all_genes = pb_high.columns.union(pb_low.columns)
        pb_high = pb_high.reindex(columns=all_genes, fill_value=0)
        pb_low  = pb_low.reindex(columns=all_genes, fill_value=0)

        pb = pd.concat([pb_high, pb_low], axis=0).fillna(0)

        # export pseudobulk counts
        pb.to_parquet(pb_dir / f"pseudobulk_{rt}.parquet")
        # also smaller CSV (optional): comment out if huge
        # pb.to_csv(pb_dir / f"pseudobulk_{rt}.csv")

        # DE
        try:
            res = de_high_vs_low(pb, high_patients=set(pb_high.index), low_patients=set(pb_low.index), min_patients=args.min_patients)
            res.to_csv(de_dir / f"DE_{rt}_HIGH_vs_LOW.csv", index=False)
        except Exception as e:
            print(f"[WARN] DE failed for {rt}: {e}")

    print("\nDone.")
    print(f"Outputs at: {outdir.resolve()}")


if __name__ == "__main__":
    main()
