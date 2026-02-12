#!/usr/bin/env python3
"""
Xenium Option B: Pseudo-bulk per patient (High vs Low) using patient ROIs (GeoJSON v4).

You have 7 high-risk + 7 low-risk patients.

This script:
1) Loads Xenium count matrix (H5/MTX/H5AD/ZARR; auto-detects outs/).
2) Loads cell centroids (cells.parquet/csv).
3) Loads GeoJSON ROIs and parses patient_id + class from your naming scheme.
4) Assigns each cell -> patient_id by point-in-polygon (Shapely 2.x compatible; you have 2.1.2).
   IMPORTANT: Forces ROI pixels->microns scaling using pixel_size=0.2125 (your bbox proves it’s needed).
5) Builds pseudo-bulk counts per patient (whole tissue preferred: AllTissue if available else ALLIN).
6) Runs DE (High vs Low) using PyDESeq2 and saves CSV.
7) Optional: clustering + tissue mapping (toggle RUN_CLUSTERING).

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

PIXEL_SIZE = 0.2125  # ROI pixels -> microns scale

# FORCE conversion (your ROI bbox ~ 5x cell bbox; 54000*0.2125 ~= 11475 matches cell scale)
FORCE_ROI_PIXELS_TO_MICRONS = True

OUT_DE_CSV = "DE_high_vs_low_pseudobulk_per_patient.csv"
RUN_CLUSTERING = True  # set True to run UMAP/Leiden + tissue plots after DE works
PLOTS_DIR = "./plots_v2"


# =============================
# Helpers
# =============================
def normalize_outdir(outdir: str) -> str:
    outdir = os.path.abspath(outdir)
    if os.path.isdir(os.path.join(outdir, "outs")):
        return os.path.join(outdir, "outs")
    return outdir

def find_any(outdir: str, patterns: list[str]) -> list[str]:
    hits: list[str] = []
    for pat in patterns:
        hits.extend(glob.glob(os.path.join(outdir, pat), recursive=True))
    hits = sorted(set(hits), key=lambda p: (p.count(os.sep), len(p), p))
    return hits

def harmonize_cell_ids(ids: pd.Index) -> pd.Index:
    return pd.Index([str(x).strip() for x in ids])


# =============================
# Load Xenium counts (robust)
# =============================
def load_xenium_counts(outdir: str) -> AnnData:
    outdir = normalize_outdir(outdir)

    # (A) 10x-style H5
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
            print(f"[OK] Loaded count matrix (10x H5): {h5}")
            return ad
        except Exception as e:
            print(f"[WARN] Failed sc.read_10x_h5 on {h5}: {e}")

    # (B) 10x-style MTX dir
    mtx_dirs = find_any(outdir, [
        "**/filtered_feature_bc_matrix",
        "**/raw_feature_bc_matrix",
        "**/*feature*bc_matrix*",
    ])
    for d in mtx_dirs:
        if not os.path.isdir(d):
            continue
        has_mtx = os.path.exists(os.path.join(d, "matrix.mtx")) or os.path.exists(os.path.join(d, "matrix.mtx.gz"))
        if not has_mtx:
            continue
        try:
            ad = sc.read_10x_mtx(d, var_names="gene_symbols", make_unique=True)
            print(f"[OK] Loaded count matrix (10x MTX dir): {d}")
            return ad
        except Exception as e:
            print(f"[WARN] Failed sc.read_10x_mtx on {d}: {e}")

    # (C) h5ad
    for p in find_any(outdir, ["**/*.h5ad"]):
        try:
            ad = sc.read_h5ad(p)
            print(f"[OK] Loaded count matrix (h5ad): {p}")
            return ad
        except Exception as e:
            print(f"[WARN] Failed sc.read_h5ad on {p}: {e}")

    # (D) zarr
    for p in find_any(outdir, ["**/*.zarr"]):
        try:
            ad = sc.read_zarr(p)
            print(f"[OK] Loaded count matrix (zarr): {p}")
            return ad
        except Exception as e:
            print(f"[WARN] Failed sc.read_zarr on {p}: {e}")

    raise FileNotFoundError(
        f"Could not find Xenium count matrix (h5/mtx/h5ad/zarr) under: {outdir}\n"
        f"Tip: confirm whether the true outputs are inside '{outdir}/outs/'."
    )


# =============================
# Load cell centroids (robust)
# =============================
def load_xenium_centroids(outdir: str) -> pd.DataFrame:
    outdir = normalize_outdir(outdir)

    candidates = []
    candidates += find_any(outdir, ["**/cells.parquet", "**/*cells*.parquet"])
    candidates += find_any(outdir, ["**/cells.csv", "**/cells.csv.gz", "**/*cells*.csv", "**/*cells*.csv.gz"])

    if not candidates:
        raise FileNotFoundError(f"Could not find cells.parquet/csv under: {outdir}")

    path = candidates[0]
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)

    xcol = next((c for c in ["x_centroid", "centroid_x", "x", "x_um", "x_coord", "x_coordinate"] if c in df.columns), None)
    ycol = next((c for c in ["y_centroid", "centroid_y", "y", "y_um", "y_coord", "y_coordinate"] if c in df.columns), None)
    if xcol is None or ycol is None:
        raise ValueError(f"Could not infer centroid columns in {path}. Columns: {list(df.columns)[:80]}")

    cell_id_col = next((c for c in ["cell_id", "CellID", "cell", "barcode", "cell_barcode"] if c in df.columns), None)
    if cell_id_col is None:
        raise ValueError(f"Could not infer cell id column in {path}. Columns: {list(df.columns)[:80]}")

    out = df[[cell_id_col, xcol, ycol]].copy()
    out.columns = ["cell_id", "x", "y"]
    out["cell_id"] = out["cell_id"].astype(str).str.strip()
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)

    # Optional: if your table has in-tissue flag, uncomment to reduce background Nones:
    # for col in ["in_tissue", "is_in_tissue", "in_tissue_flag"]:
    #     if col in df.columns:
    #         out = out[df[col].astype(bool)].copy()
    #         print(f"[INFO] Filtered to in-tissue cells using {col}: {len(out)}")
    #         break

    print(f"[OK] Loaded centroids: {path} (x={xcol}, y={ycol}, cell_id={cell_id_col})")
    return out


# =============================
# ROI parsing tailored to your v4
# =============================
PATIENT_ID_REGEX = re.compile(r"([A-Z]{2}\d{2}-\d{3,6})")  # VS12-33021, US08-2235, etc.

def parse_roi_name_and_class(roi_name: str, classification_name: str | None):
    """
    ROI name examples:
      'VS12-33021_ALLIN_2'
      ' VS12-33021_Control'
      'US08-2235_ALLIN_1'
      'VS11-32932-ALLIN'
    classification.name examples:
      'ALLIN', 'Tumor', 'Control', 'Unclassified', 'AllTissue'
    """
    s = (roi_name or "").strip()
    cls = (classification_name or "").strip()

    m = PATIENT_ID_REGEX.search(s)
    patient_id = m.group(1) if m else None

    s_norm = re.sub(r"[-]+", "_", s)  # only for tokenization
    parts = [p for p in s_norm.split("_") if p]

    region_idx = int(parts[-1]) if parts and parts[-1].isdigit() else None

    # prefer classification if meaningful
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


def load_polygons(geojson_path: str):
    with open(geojson_path, "r") as f:
        gj = json.load(f)

    polygons, labels = [], []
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

        patient_id, class_token, region_idx = parse_roi_name_and_class(roi_name, cls_name)

        polygons.append(g)
        labels.append({
            "patient_id": patient_id,
            "roi_name": roi_name,
            "roi_class": class_token,  # AllTissue/ALLIN/Tumor/Control/...
            "roi_region_idx": region_idx,
        })

    if not polygons:
        raise ValueError(f"No valid polygons found in {geojson_path}")

    classes = sorted({(l["roi_class"] or "") for l in labels})
    print(f"[OK] Loaded {len(polygons)} polygons from {geojson_path}. Classes: {classes}")
    return polygons, labels


# =============================
# Assignment (Shapely 2.x: STRtree.query returns indices)
# =============================
def class_priority(cls: str | None) -> int:
    if not cls:
        return 99
    c = str(cls).strip().lower()
    if c == "alltissue":
        return 0
    if c == "allin":
        return 1
    if c == "tumor":
        return 2
    if c == "control":
        return 3
    if c == "unclassified":
        return 50
    return 10

def assign_cells_to_patients(cells_df: pd.DataFrame, polygons, labels, pixel_size: float = 0.2125) -> pd.DataFrame:
    # Force ROI scaling to match centroid coordinate system
    convert_poly = FORCE_ROI_PIXELS_TO_MICRONS
    if convert_poly:
        polygons = [shp_scale(g, xfact=pixel_size, yfact=pixel_size, origin=(0, 0)) for g in polygons]
        print(f"[INFO] Forced ROI pixels->microns using pixel_size={pixel_size}")

    # QC: ROI bbox after conversion should match cell bbox scale
    minx = min(g.bounds[0] for g in polygons); maxx = max(g.bounds[2] for g in polygons)
    miny = min(g.bounds[1] for g in polygons); maxy = max(g.bounds[3] for g in polygons)
    print("[QC] ROI bbox AFTER conversion:", (minx, miny, maxx, maxy), "converted=", convert_poly)

    tree = STRtree(polygons)

    patient_ids, roi_names, roi_classes = [], [], []

    for x, y in cells_df[["x", "y"]].to_numpy():
        pt = Point(float(x), float(y))

        cand_idxs = tree.query(pt)  # shapely 2.x -> indices
        if len(cand_idxs) == 0:
            patient_ids.append(None); roi_names.append(None); roi_classes.append(None)
            continue

        hit_idxs = []
        for i in cand_idxs:
            i = int(i)
            if polygons[i].contains(pt):
                hit_idxs.append(i)

        if not hit_idxs:
            patient_ids.append(None); roi_names.append(None); roi_classes.append(None)
            continue

        best = min(hit_idxs, key=lambda i: class_priority(labels[i].get("roi_class")))
        patient_ids.append(labels[best].get("patient_id"))
        roi_names.append(labels[best].get("roi_name"))
        roi_classes.append(labels[best].get("roi_class"))

    out = cells_df.copy()
    out["patient_id"] = patient_ids
    out["roi_name"] = roi_names
    out["roi_class"] = roi_classes
    out["roi_unit_converted_pixels_to_microns"] = convert_poly
    return out


# =============================
# Pseudobulk
# =============================
def pseudobulk_counts(adata: AnnData, group_key: str) -> pd.DataFrame:
    if group_key not in adata.obs.columns:
        raise KeyError(f"{group_key} not in adata.obs")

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

    pb_df = pd.DataFrame(
        pb.toarray() if sp.issparse(pb) else pb,
        index=groups.cat.categories.astype(str),
        columns=ad.var_names.astype(str),
    )
    return pb_df


# =============================
# Slide loading wrapper
# =============================
def load_slide(outdir: str, geojson_path: str, risk_label: str) -> AnnData:
    ad = load_xenium_counts(outdir)
    cent = load_xenium_centroids(outdir)

    ad.obs_names = harmonize_cell_ids(ad.obs_names)
    ad.obs_names_make_unique()  # avoid duplicates inside each slide
    cent["cell_id"] = cent["cell_id"].astype(str).str.strip()

    polygons, labels = load_polygons(geojson_path)
    cent2 = assign_cells_to_patients(cent, polygons, labels, pixel_size=PIXEL_SIZE)

    # QC on assignment coverage
    print(f"[QC] {risk_label}: assigned patient_id fraction = {cent2['patient_id'].notna().mean():.3f}")
    print(f"[QC] {risk_label}: roi_class counts (top):\n{cent2['roi_class'].value_counts(dropna=False).head(10)}")
    print(f"[QC] {risk_label}: cell bbox: {(cent2['x'].min(), cent2['y'].min(), cent2['x'].max(), cent2['y'].max())}")

    cent2 = cent2.set_index("cell_id")
    shared = ad.obs_names.intersection(cent2.index)

    if len(shared) == 0:
        raise RuntimeError(
            f"No shared cell IDs between counts and centroids for {risk_label}.\n"
            f"Example count IDs: {list(ad.obs_names[:5])}\n"
            f"Example centroid IDs: {list(cent2.index[:5])}\n"
            f"You likely need a custom cell-id mapping."
        )

    if len(shared) < 0.5 * ad.n_obs:
        print(f"[WARN] {risk_label}: only {len(shared)}/{ad.n_obs} cells matched. Using intersection only.")

    ad = ad[shared].copy()
    meta_cols = ["x", "y", "patient_id", "roi_name", "roi_class", "roi_unit_converted_pixels_to_microns"]
    ad.obs = ad.obs.join(cent2.loc[shared, meta_cols])
    ad.obs["risk"] = risk_label

    # Ensure uniqueness before concatenation
    ad.obs_names_make_unique()
    return ad


# =============================
# Main
# =============================
def main():
    print("\n=== Loading slides ===")
    adata_high = load_slide(HIGH_OUTDIR, HIGH_GEOJSON, "high")
    adata_low  = load_slide(LOW_OUTDIR,  LOW_GEOJSON,  "low")

    print("\n=== Concatenating ===")
    # Make obs names unique across slides by adding suffix
    adata = adata_high.concatenate(
        adata_low,
        join="inner",
        batch_key="slide_batch",
        batch_categories=["high_slide", "low_slide"],
        index_unique="-",  # ensures unique obs_names across slides
    )
    adata.var_names_make_unique()
    print(adata)

    # keep patient-assigned cells
    assigned = adata.obs["patient_id"].notna()
    ad_assigned = adata[assigned].copy()
    print(f"[INFO] Patient-assigned cells: {ad_assigned.n_obs}/{adata.n_obs}")

    # prefer whole-tissue regions: AllTissue if exists else ALLIN
    roi_classes = ad_assigned.obs["roi_class"].astype(str).str.lower()
    if (roi_classes == "alltissue").any():
        ad_whole = ad_assigned[roi_classes == "alltissue"].copy()
        print(f"[INFO] Using AllTissue for pseudobulk: {ad_whole.n_obs}/{ad_assigned.n_obs}")
    else:
        ad_whole = ad_assigned[roi_classes == "allin"].copy()
        print(f"[INFO] Using ALLIN for pseudobulk: {ad_whole.n_obs}/{ad_assigned.n_obs}")

    # QC: ensure you really have 7+7 patients (14 total)
    print("[QC] unique patients per risk:")
    print(ad_whole.obs.groupby("risk")["patient_id"].nunique())
    print("[QC] total unique patients:", ad_whole.obs["patient_id"].nunique())
    print("[QC] top patient_id counts:")
    print(ad_whole.obs["patient_id"].value_counts().head(20))

    print("\n=== Pseudobulk per patient ===")
    pb = pseudobulk_counts(ad_whole, "patient_id")

    meta = (
        ad_whole.obs[["patient_id", "risk"]]
        .dropna()
        .groupby("patient_id")["risk"]
        .agg(lambda s: s.value_counts().index[0])
        .to_frame()
    )
    meta.index = meta.index.astype(str)

    # align rows
    pb = pb.loc[meta.index]

    # gene filter
    pb = pb.loc[:, (pb.sum(axis=0) >= 10)]
    print(f"[INFO] Pseudobulk matrix: {pb.shape} (patients x genes)")


    import anndata as ad

    pb_adata = ad.AnnData(
        X=pb.values,
        obs=meta.copy(),
        var=pd.DataFrame(index=pb.columns)
    )

    sc.pp.normalize_total(pb_adata, target_sum=1e6)
    sc.pp.log1p(pb_adata)
    sc.pp.pca(pb_adata)

    # ensure scanpy saves into your PLOTS_DIR
    sc.settings.figdir = PLOTS_DIR
    sc.pl.pca(pb_adata, color="risk", show=False, save="_pseudobulk_pca_risk.png")

    import scipy.spatial.distance as ssd
    import seaborn as sns
    import matplotlib.pyplot as plt

    X = np.asarray(pb_adata.X)  # make sure it is a dense array
    D = ssd.squareform(ssd.pdist(X, metric="correlation"))

    plt.figure(figsize=(6, 6))
    sns.heatmap(
        D,
        xticklabels=pb_adata.obs["risk"].values,
        yticklabels=pb_adata.obs["risk"].values
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pseudobulk_sample_distance.png"), dpi=300)
    plt.close()
    print(f"[OK] Saved plot: {os.path.join(PLOTS_DIR, 'pseudobulk_sample_distance.png')}")


    print("\n=== DE: High vs Low (reference=Low) ===")
    counts_df = pb.astype(int)
    metadata_df = meta.copy()
    metadata_df["risk"] = pd.Categorical(metadata_df["risk"], categories=["low", "high"])

    # pydeseq2 expects metadata= (not clinical=) in your environment
    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata_df,
        design_factors="risk",
        refit_cooks=True,
        n_cpus=8,
    )
    dds.deseq2()

    stats = DeseqStats(dds, contrast=("risk", "high", "low"), n_cpus=8)
    stats.summary()
    res = stats.results_df.sort_values("padj")

    res.to_csv(OUT_DE_CSV)
    print(f"[OK] Saved DE results: {OUT_DE_CSV}")
    print(res.head(30))

    # # Optional clustering
    # if RUN_CLUSTERING:
    #     print("\n=== Clustering (cell-level) + tissue mapping ===")
    #     ad_clust = ad_assigned.copy()

    #     sc.pp.filter_cells(ad_clust, min_counts=200)
    #     sc.pp.filter_genes(ad_clust, min_cells=20)
    #     sc.pp.normalize_total(ad_clust, target_sum=1e4)
    #     sc.pp.log1p(ad_clust)

    #     sc.pp.highly_variable_genes(ad_clust, n_top_genes=3000, flavor="seurat_v3")
    #     ad_clust = ad_clust[:, ad_clust.var["highly_variable"]].copy()

    #     sc.pp.scale(ad_clust, max_value=10)
    #     sc.tl.pca(ad_clust, svd_solver="arpack")
    #     sc.pp.neighbors(ad_clust, n_neighbors=15, n_pcs=30)
    #     sc.tl.leiden(ad_clust, resolution=0.6)
    #     sc.tl.umap(ad_clust)

    #     sc.pl.umap(ad_clust, color=["risk", "patient_id", "leiden"], wspace=0.4)

    #     import matplotlib.pyplot as plt

    #     def plot_tissue(adata_in: AnnData, title: str):
    #         df = adata_in.obs[["x", "y", "leiden"]].dropna()
    #         plt.figure(figsize=(7, 7))
    #         plt.scatter(df["x"], df["y"], s=1, c=pd.Categorical(df["leiden"]).codes)
    #         plt.gca().invert_yaxis()
    #         plt.title(title)
    #         plt.xlabel("x")
    #         plt.ylabel("y")
    #         plt.show()

    #     plot_tissue(ad_clust[ad_clust.obs["risk"] == "high"], "High-risk slide: clusters in tissue space")
    #     plot_tissue(ad_clust[ad_clust.obs["risk"] == "low"],  "Low-risk slide: clusters in tissue space")




    print("\n[DONE]")


if __name__ == "__main__":
    main()
