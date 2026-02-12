#!/usr/bin/env python3
import os, glob, re, json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
from anndata import AnnData

from shapely.geometry import Point, shape
from shapely.strtree import STRtree
from shapely.affinity import scale as shp_scale

# -----------------------------
# USER CONFIG
# -----------------------------
HIGH_OUTDIR = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_OUTDIR  = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON = "/Users/puriaazadimoghadam/Downloads/High_annotation_v4.geojson"
LOW_GEOJSON  = "/Users/puriaazadimoghadam/Downloads/Low_annotation_v4.geojson"

PIXEL_SIZE = 0.2125
FORCE_ROI_PIXELS_TO_MICRONS = True

EXPORT_DIR = "exports_for_interpretation"
os.makedirs(EXPORT_DIR, exist_ok=True)

SCENARIOS = {
    "1_ALLIN_high_vs_low":               {"type": "hvsl", "mode": "allin"},
    "2_Tumor_high_vs_low":               {"type": "hvsl", "mode": "tumor"},
    "3_Union_ALLIN_Tumor_high_vs_low":   {"type": "hvsl", "mode": "union_allin_tumor"},
    "4_Overlap_ALLIN_Tumor_high_vs_low": {"type": "hvsl", "mode": "overlap_allin_tumor"},
    "5_ALLIN_minus_Tumor_high_vs_low":   {"type": "hvsl", "mode": "allin_minus_tumor"},

    "6_High_ALLINminusTumor_vs_Tumor":   {"type": "within", "risk": "high", "mode_a": "allin_minus_tumor", "mode_b": "tumor"},
    "7_Low_ALLINminusTumor_vs_Tumor":    {"type": "within", "risk": "low",  "mode_a": "allin_minus_tumor", "mode_b": "tumor"},
    "8_High_ALLIN_vs_Tumor":             {"type": "within", "risk": "high", "mode_a": "allin", "mode_b": "tumor"},
    "9_Low_ALLIN_vs_Tumor":              {"type": "within", "risk": "low",  "mode_a": "allin", "mode_b": "tumor"},
}

# -----------------------------
# Helpers
# -----------------------------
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

PATIENT_ID_REGEX = re.compile(r"([A-Z]{2}\d{2}-\d{3,6})")

def parse_roi_name_and_class(roi_name: str, classification_name: str | None):
    s = (roi_name or "").strip()
    cls = (classification_name or "").strip()

    m = PATIENT_ID_REGEX.search(s)
    patient_id = m.group(1) if m else None

    s_norm = re.sub(r"[-]+", "_", s)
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

def load_xenium_counts(outdir: str) -> AnnData:
    outdir = normalize_outdir(outdir)
    for h5 in find_any(outdir, ["**/cell_feature_matrix.h5", "**/filtered_feature_bc_matrix.h5", "**/raw_feature_bc_matrix.h5"]):
        try:
            adata = sc.read_10x_h5(h5)
            adata.var_names_make_unique()
            return adata
        except Exception:
            pass
    for d in find_any(outdir, ["**/filtered_feature_bc_matrix", "**/raw_feature_bc_matrix"]):
        if not os.path.isdir(d):
            continue
        if not (os.path.exists(os.path.join(d, "matrix.mtx")) or os.path.exists(os.path.join(d, "matrix.mtx.gz"))):
            continue
        adata = sc.read_10x_mtx(d, var_names="gene_symbols", make_unique=True)
        return adata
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
        raise ValueError(f"Could not infer centroid columns in {path}")
    out = df[[cell_id_col, xcol, ycol]].copy()
    out.columns = ["cell_id", "x", "y"]
    out["cell_id"] = out["cell_id"].astype(str).str.strip()
    out["x"] = out["x"].astype(float)
    out["y"] = out["y"].astype(float)
    return out

def load_polygons_by_class(geojson_path: str):
    with open(geojson_path, "r") as f:
        gj = json.load(f)

    class_to_polys = {}
    class_to_patient = {}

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
            class_to_polys[c] = [shp_scale(g, xfact=PIXEL_SIZE, yfact=PIXEL_SIZE, origin=(0, 0))
                                 for g in class_to_polys[c]]

    return class_to_polys, class_to_patient

def compute_membership(cells_df: pd.DataFrame, class_to_polys: dict, class_to_patient: dict):
    out = cells_df.copy()
    pts = [Point(float(x), float(y)) for x, y in out[["x", "y"]].to_numpy()]

    for cls, polys in class_to_polys.items():
        tree = STRtree(polys)
        patients = class_to_patient[cls]
        in_cls = np.zeros(len(out), dtype=bool)
        pid_cls = np.array([None] * len(out), dtype=object)

        for i, pt in enumerate(pts):
            cand = tree.query(pt)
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

def load_slide(outdir: str, geojson_path: str, risk_label: str) -> AnnData:
    adata = load_xenium_counts(outdir)
    cent = load_xenium_centroids(outdir)

    adata.obs_names = harmonize_cell_ids(adata.obs_names)
    cent["cell_id"] = cent["cell_id"].astype(str).str.strip()

    class_to_polys, class_to_patient = load_polygons_by_class(geojson_path)
    cent2 = compute_membership(cent, class_to_polys, class_to_patient)
    cent2 = assign_patient_from_priority(cent2).set_index("cell_id")

    shared = adata.obs_names.intersection(cent2.index)
    if len(shared) == 0:
        raise RuntimeError(f"No shared cell IDs for {risk_label}")

    adata = adata[shared].copy()
    adata.obs = adata.obs.join(cent2.loc[shared, :])
    adata.obs["risk"] = risk_label
    adata.obs_names_make_unique()
    return adata

def region_mask(obs: pd.DataFrame, mode: str) -> np.ndarray:
    in_allin = obs.get("in_allin", pd.Series(False, index=obs.index)).to_numpy(dtype=bool)
    in_tumor = obs.get("in_tumor", pd.Series(False, index=obs.index)).to_numpy(dtype=bool)
    if mode == "allin":
        return in_allin
    if mode == "tumor":
        return in_tumor
    if mode == "union_allin_tumor":
        return in_allin | in_tumor
    if mode in ("overlap_allin_tumor", "overlapallin_tumor"):
        return in_allin & in_tumor
    if mode == "allin_minus_tumor":
        return in_allin & (~in_tumor)
    raise ValueError(f"Unknown mode: {mode}")

def pseudobulk_counts(adata: AnnData, group_key: str) -> pd.DataFrame:
    X = adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    groups = adata.obs[group_key]
    valid = groups.notna()
    adata = adata[valid].copy()
    groups = adata.obs[group_key].astype("category")

    codes = groups.cat.codes.to_numpy()
    n_cells = adata.n_obs
    n_groups = len(groups.cat.categories)

    G = sp.csr_matrix((np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), codes)),
                      shape=(n_cells, n_groups))
    pb = (G.T @ adata.X).astype(np.int64)
    return pd.DataFrame(pb.toarray(), index=groups.cat.categories.astype(str), columns=adata.var_names.astype(str))

def log1p_cpm(pb_counts: pd.DataFrame) -> pd.DataFrame:
    tot = pb_counts.sum(axis=1).replace(0, np.nan)
    cpm = (pb_counts.div(tot, axis=0) * 1e6).fillna(0.0)
    return np.log1p(cpm)


# -----------------------------
# FIXED EXPORT FUNCTION
# -----------------------------
def export_roi_cell_and_gene_counts(adata: AnnData):
    """
    Writes:
      exports_for_interpretation/roi_cell_counts_per_patient.csv
      exports_for_interpretation/roi_gene_counts_per_patient.csv
    """
    obs = adata.obs.copy()
    obs = obs[obs["patient_id"].notna()].copy()

    region_sets = {
        "AllTissue": obs.get("in_alltissue", pd.Series(False, index=obs.index)).to_numpy(dtype=bool),
        "ALLIN": obs.get("in_allin", pd.Series(False, index=obs.index)).to_numpy(dtype=bool),
        "Tumor": obs.get("in_tumor", pd.Series(False, index=obs.index)).to_numpy(dtype=bool),
        "Union_ALLIN_Tumor": region_mask(obs, "union_allin_tumor"),
        "Overlap_ALLIN_Tumor": region_mask(obs, "overlap_allin_tumor"),
        "ALLIN_minus_Tumor": region_mask(obs, "allin_minus_tumor"),
    }

    X = adata.X
    if not sp.issparse(X):
        X = sp.csr_matrix(X)

    rows_cells = []
    rows_genes = []

    # groups returns INDEX LABELS -> map to row positions via get_indexer
    grouped = obs.groupby(["patient_id", "risk"], sort=True).groups

    for (pid, risk), idx_labels in grouped.items():
        idx_labels = list(idx_labels)
        idx_pos = obs.index.get_indexer(idx_labels)
        idx_pos = idx_pos[idx_pos >= 0]  # safety
        if len(idx_pos) == 0:
            continue

        for rname, mask in region_sets.items():
            ridx = idx_pos[mask[idx_pos]]
            n_cells = int(len(ridx))

            rows_cells.append({
                "patient_id": str(pid),
                "risk": str(risk),
                "region_set": rname,
                "n_cells": n_cells,
            })

            if n_cells == 0:
                rows_genes.append({
                    "patient_id": str(pid),
                    "risk": str(risk),
                    "region_set": rname,
                    "n_cells": 0,
                    "n_genes_detected": 0,
                })
                continue

            sub = X[ridx, :]
            nnz_by_gene = np.asarray((sub > 0).sum(axis=0)).ravel()
            n_genes = int((nnz_by_gene > 0).sum())

            rows_genes.append({
                "patient_id": str(pid),
                "risk": str(risk),
                "region_set": rname,
                "n_cells": n_cells,
                "n_genes_detected": n_genes,
            })

    df_cells = pd.DataFrame(rows_cells).sort_values(["risk", "patient_id", "region_set"])
    df_genes = pd.DataFrame(rows_genes).sort_values(["risk", "patient_id", "region_set"])

    p1 = os.path.join(EXPORT_DIR, "roi_cell_counts_per_patient.csv")
    p2 = os.path.join(EXPORT_DIR, "roi_gene_counts_per_patient.csv")
    df_cells.to_csv(p1, index=False)
    df_genes.to_csv(p2, index=False)
    print("[OK] wrote:", p1)
    print("[OK] wrote:", p2)


def export_pseudobulk_per_scenario(adata: AnnData):
    for scenario, spec in SCENARIOS.items():
        print(f"[EXPORT] {scenario}")
        if spec["type"] == "hvsl":
            mask = region_mask(adata.obs, spec["mode"])
            ad_sub = adata[mask].copy()
            ad_sub = ad_sub[ad_sub.obs["patient_id"].notna()].copy()
            pb = pseudobulk_counts(ad_sub, "patient_id")
            pb_log = log1p_cpm(pb)
        else:
            risk = spec["risk"]
            ad_r = adata[adata.obs["risk"] == risk].copy()

            mA = region_mask(ad_r.obs, spec["mode_a"])
            mB = region_mask(ad_r.obs, spec["mode_b"])

            adA = ad_r[mA].copy()
            adB = ad_r[mB].copy()
            adA = adA[adA.obs["patient_id"].notna()].copy()
            adB = adB[adB.obs["patient_id"].notna()].copy()

            pbA = pseudobulk_counts(adA, "patient_id")
            pbB = pseudobulk_counts(adB, "patient_id")

            common = pbA.columns.intersection(pbB.columns)
            pbA = pbA[common]
            pbB = pbB[common]

            pbA.index = [f"{pid}__A" for pid in pbA.index]
            pbB.index = [f"{pid}__B" for pid in pbB.index]
            pb = pd.concat([pbA, pbB], axis=0)
            pb_log = log1p_cpm(pb)

        pb.to_csv(os.path.join(EXPORT_DIR, f"pseudobulk_counts__{scenario}.csv"))
        pb_log.to_csv(os.path.join(EXPORT_DIR, f"pseudobulk_logcpm__{scenario}.csv"))

    print("[OK] pseudobulk exports done under:", EXPORT_DIR)


def main():
    print("Loading slides...")
    ad_high = load_slide(HIGH_OUTDIR, HIGH_GEOJSON, "high")
    ad_low  = load_slide(LOW_OUTDIR,  LOW_GEOJSON,  "low")

    adata = ad.concat(
        {"high_slide": ad_high, "low_slide": ad_low},
        join="inner",
        label="slide_batch",
        index_unique="-",
    )
    adata.var_names_make_unique()
    print("[OK] combined AnnData:", adata.shape)

    export_roi_cell_and_gene_counts(adata)
    export_pseudobulk_per_scenario(adata)


if __name__ == "__main__":
    main()
