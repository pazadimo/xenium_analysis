#!/usr/bin/env python3
"""
Post-DE plotting + enrichment for EACH scenario CSV produced by Xenium pseudo-bulk pipeline.

Per scenario it generates:
1) Volcano plot
2) Heatmap of top DE genes (pseudo-bulk per patient), with:
   - High/Low patients grouped together
   - left-side annotation bar for group
   - separator line between groups
3) Optional enrichment (Enrichr) split by direction using gseapy

Run:
  python bulk_analysis_per_region_v3.py
(or rename it; it's a standalone postprocess script)

Dependencies:
  pip install scanpy anndata pandas numpy scipy shapely matplotlib
  pip install gseapy   # optional for enrichment
"""

import os, glob, re, json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
from anndata import AnnData

import matplotlib.pyplot as plt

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

DE_RESULTS_DIR = "de_results_roi_comparisons"          # where DE_*.csv files are
OUT_PLOTS_DIR  = "de_results_roi_comparisons_plots"    # plots + enrichment tables go here
os.makedirs(OUT_PLOTS_DIR, exist_ok=True)

TOP_N_LABEL_VOLCANO = 15
TOP_N_HEATMAP = 30
PSEUDOBULK_MIN_GENE_TOTAL = 10

HEATMAP_GROUP_ORDER = ("high", "low")  # change to ("low","high") if you prefer

ENRICHR_LIBS = [
    "GO_Biological_Process_2023",
    "KEGG_2021_Human",
    "MSigDB_Hallmark_2020",
]


# -----------------------------
# Helpers (minimal)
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


# -----------------------------
# Xenium IO
# -----------------------------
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
        try:
            adata = sc.read_10x_mtx(d, var_names="gene_symbols", make_unique=True)
            return adata
        except Exception:
            pass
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


# -----------------------------
# ROI loading + membership
# -----------------------------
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
            cand = tree.query(pt)  # indices in shapely 2.x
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
    cent2 = assign_patient_from_priority(cent2)

    cent2 = cent2.set_index("cell_id")
    shared = adata.obs_names.intersection(cent2.index)
    if len(shared) == 0:
        raise RuntimeError(f"No shared cell IDs for {risk_label}")
    adata = adata[shared].copy()
    adata.obs = adata.obs.join(cent2.loc[shared, :])
    adata.obs["risk"] = risk_label
    adata.obs_names_make_unique()
    return adata


# -----------------------------
# Region masks (add overlap alias)
# -----------------------------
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


# -----------------------------
# Pseudobulk builders
# -----------------------------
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


def build_pseudobulk_for_hvsl(adata: AnnData, mode: str):
    mask = region_mask(adata.obs, mode)
    ad_sub = adata[mask].copy()
    ad_sub = ad_sub[ad_sub.obs["patient_id"].notna()].copy()

    pb = pseudobulk_counts(ad_sub, "patient_id")

    meta = (
        ad_sub.obs[["patient_id", "risk"]]
        .dropna()
        .groupby("patient_id")["risk"]
        .agg(lambda s: s.value_counts().index[0])
        .to_frame()
    )
    # Important: avoid ambiguity by NOT keeping patient_id as both index and column
    meta.index = meta.index.astype(str)
    meta = meta.rename_axis("patient_id")  # index level name
    pb = pb.loc[meta.index]
    return pb, meta


def build_pseudobulk_for_within(adata: AnnData, risk: str, mode_a: str, mode_b: str):
    ad_r = adata[adata.obs["risk"] == risk].copy()

    mA = region_mask(ad_r.obs, mode_a)
    mB = region_mask(ad_r.obs, mode_b)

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

    metaA = pd.DataFrame({"patient_id": [i.split("__")[0] for i in pbA.index], "region_group": "A"}, index=pbA.index)
    metaB = pd.DataFrame({"patient_id": [i.split("__")[0] for i in pbB.index], "region_group": "B"}, index=pbB.index)
    meta = pd.concat([metaA, metaB], axis=0)

    return pb, meta


# -----------------------------
# Volcano + Heatmap + Enrichment
# -----------------------------
def safe_neglog10(p):
    p = np.asarray(p, dtype=float)
    p[p <= 0] = np.nan
    return -np.log10(p)

def volcano_plot(df: pd.DataFrame, title: str, out_png: str,
                 lfc_col="log2FoldChange", padj_col="padj",
                 label_top_n=15, padj_thresh=0.05, lfc_thresh=1.0):
    d = df.copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=[lfc_col, padj_col])
    d["neglog10_padj"] = safe_neglog10(d[padj_col].values)

    sig = (d[padj_col] < padj_thresh) & (np.abs(d[lfc_col]) >= lfc_thresh)

    plt.figure(figsize=(7.5, 6.5))
    plt.scatter(d.loc[~sig, lfc_col], d.loc[~sig, "neglog10_padj"], s=8, alpha=0.4)
    plt.scatter(d.loc[sig, lfc_col], d.loc[sig, "neglog10_padj"], s=10, alpha=0.8)

    plt.axvline(lfc_thresh, linestyle="--", linewidth=1)
    plt.axvline(-lfc_thresh, linestyle="--", linewidth=1)
    plt.axhline(-np.log10(padj_thresh), linestyle="--", linewidth=1)

    plt.title(title)
    plt.xlabel("log2 fold change")
    plt.ylabel("-log10(padj)")

    label_pool = d.loc[sig].copy()
    if label_pool.empty:
        label_pool = d.copy()
    label_pool = label_pool.sort_values(padj_col).head(label_top_n)

    for gene, row in label_pool.iterrows():
        plt.text(row[lfc_col], row["neglog10_padj"], str(gene), fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def heatmap_pseudobulk(pb: pd.DataFrame, meta: pd.DataFrame, genes: list[str], title: str, out_png: str,
                       group_order=("high", "low")):
    """
    FIXED: avoids pandas ambiguity by using a distinct 'patient_id_str' column for sorting.
    Also:
      - groups high/low together
      - adds side bar annotation
      - separator between groups
    """
    genes = [g for g in genes if g in pb.columns]
    if len(genes) == 0:
        print(f"[WARN] No requested genes present for heatmap: {title}")
        return

    X = np.log1p(pb[genes].astype(float))
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    meta2 = meta.copy()
    meta2 = meta2.loc[X.index].copy()

    side_codes = None
    side_title = None
    side_ticklabels = None

    if "risk" in meta2.columns:
        meta2["risk"] = pd.Categorical(meta2["risk"], categories=list(group_order), ordered=True)

        # CRITICAL FIX: avoid patient_id ambiguity by using a new sort key
        meta2["patient_id_str"] = meta2.index.astype(str)
        order = meta2.sort_values(["risk", "patient_id_str"]).index

        group_labels = meta2.loc[order, "risk"].astype(str).tolist()
        group_to_code = {group_order[0]: 0, group_order[1]: 1}
        side_codes = np.array([group_to_code.get(g, 2) for g in group_labels], dtype=int)

        side_title = "risk"
        side_ticklabels = list(group_order)

        row_labels = [f"{g.upper()}__{pid}" for g, pid in zip(group_labels, meta2.loc[order, "patient_id_str"].tolist())]

    elif "region_group" in meta2.columns:
        meta2["region_group"] = pd.Categorical(meta2["region_group"], categories=["A", "B"], ordered=True)
        if "patient_id" not in meta2.columns:
            meta2["patient_id"] = [i.split("__")[0] for i in meta2.index.astype(str)]

        meta2["patient_id_str"] = meta2["patient_id"].astype(str)
        order = meta2.sort_values(["region_group", "patient_id_str"]).index

        group_labels = meta2.loc[order, "region_group"].astype(str).tolist()
        group_to_code = {"A": 0, "B": 1}
        side_codes = np.array([group_to_code.get(g, 2) for g in group_labels], dtype=int)

        side_title = "region"
        side_ticklabels = ["A", "B"]

        row_labels = [f"{g}__{pid}" for g, pid in zip(group_labels, meta2.loc[order, "patient_id_str"].tolist())]
    else:
        order = meta2.index
        row_labels = list(order)

    Xo = X.loc[order]

    fig_w = min(22, 0.28 * len(genes) + 6)
    fig_h = min(24, 0.25 * len(row_labels) + 3)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[0.25, 6.0, 0.25], wspace=0.05)

    ax_side = fig.add_subplot(gs[0, 0])
    if side_codes is not None:
        ax_side.imshow(side_codes.reshape(-1, 1), aspect="auto", interpolation="nearest")
        ax_side.set_xticks([0])
        ax_side.set_xticklabels([side_title], fontsize=9, rotation=90)
        ax_side.set_yticks([])
        ax_side.set_title(f"{side_title}\n{side_ticklabels[0]}→0\n{side_ticklabels[1]}→1", fontsize=9)
    else:
        ax_side.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(Xo.values, aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("genes")
    ax.set_ylabel("patients")

    ax.set_xticks(np.arange(len(genes)))
    ax.set_xticklabels(genes, rotation=90, fontsize=7)

    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)

    if side_codes is not None and len(side_codes) > 1:
        changes = np.where(np.diff(side_codes) != 0)[0]
        for c in changes:
            ax.axhline(c + 0.5, linewidth=1)

    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("z-score (log1p pseudobulk)")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def try_enrichr(gene_list: list[str], libraries: list[str], out_prefix: str):
    if len(gene_list) == 0:
        return
    try:
        import gseapy as gp
    except Exception as e:
        print(f"[WARN] gseapy not available, skipping enrichment. ({e})")
        return

    for lib in libraries:
        try:
            enr = gp.enrichr(gene_list=gene_list, gene_sets=lib, organism="Human", outdir=None)
            res = enr.results
            if res is None or res.empty:
                continue
            out_csv = f"{out_prefix}__{lib.replace(' ', '_')}.csv"
            res.to_csv(out_csv, index=False)
        except Exception as e:
            print(f"[WARN] Enrichr failed for {lib}: {e}")


# -----------------------------
# DE reading + top genes
# -----------------------------
def read_de_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)

def top_genes_by_direction(de: pd.DataFrame, n: int = 30, padj_max: float = 0.05):
    d = de.copy()
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["log2FoldChange", "padj"])
    sig = d[d["padj"] <= padj_max].copy()
    if sig.empty:
        sig = d.copy()
    up_pos = sig[sig["log2FoldChange"] > 0].sort_values("padj").head(n).index.tolist()
    up_neg = sig[sig["log2FoldChange"] < 0].sort_values("padj").head(n).index.tolist()
    return up_pos, up_neg


# -----------------------------
# Scenario map (include your new 10/11)
# -----------------------------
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

    # Your extra ones (if produced)
    # Interpret: (ALLIN - Tumor) vs (ALLIN ∩ Tumor) within risk
    "10_High_ALLINminusTumor_vs_OverlapALLIN_Tumor": {"type": "within", "risk": "high", "mode_a": "allin_minus_tumor", "mode_b": "overlapallin_tumor"},
    "11_Low_ALLINminusTumor_vs_OverlapALLIN_Tumor":  {"type": "within", "risk": "low",  "mode_a": "allin_minus_tumor", "mode_b": "overlapallin_tumor"},
}


# -----------------------------
# Load data once (fixed concat)
# -----------------------------
def load_all_data():
    print("Loading slides once for heatmaps...")
    ad_high = load_slide(HIGH_OUTDIR, HIGH_GEOJSON, "high")
    ad_low  = load_slide(LOW_OUTDIR,  LOW_GEOJSON,  "low")

    # anndata.concat to avoid deprecation warning
    adata = ad.concat(
        {"high_slide": ad_high, "low_slide": ad_low},
        join="inner",
        label="slide_batch",
        index_unique="-",
    )
    adata.var_names_make_unique()
    print("Loaded combined AnnData:", adata.shape)
    return adata


# -----------------------------
# Main
# -----------------------------
def main():
    de_files = sorted(glob.glob(os.path.join(DE_RESULTS_DIR, "DE_*.csv")))
    if not de_files:
        raise FileNotFoundError(f"No DE_*.csv found under {DE_RESULTS_DIR}")

    adata = load_all_data()

    for f in de_files:
        scenario_name = os.path.basename(f).replace("DE_", "").replace(".csv", "")
        if scenario_name not in SCENARIOS:
            print(f"[SKIP] Unknown scenario (not in SCENARIOS map): {scenario_name}")
            continue

        spec = SCENARIOS[scenario_name]
        print(f"\n=== Scenario: {scenario_name} ===")
        de = read_de_csv(f)

        # Volcano
        volcano_png = os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__volcano.png")
        if spec["type"] == "hvsl":
            volc_title = f"{scenario_name} (log2FC>0: higher in High; log2FC<0: higher in Low/reference)"
        else:
            volc_title = f"{scenario_name} (log2FC>0: higher in A; log2FC<0: higher in B)"
        volcano_plot(de, volc_title, volcano_png, label_top_n=TOP_N_LABEL_VOLCANO)
        print(f"[OK] volcano: {volcano_png}")

        # Heatmap genes
        up_pos, up_neg = top_genes_by_direction(de, n=TOP_N_HEATMAP, padj_max=0.05)
        genes = up_pos + up_neg

        if spec["type"] == "hvsl":
            pb, meta = build_pseudobulk_for_hvsl(adata, spec["mode"])
            pb = pb.loc[:, (pb.sum(axis=0) >= PSEUDOBULK_MIN_GENE_TOTAL)]
            heat_png = os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__heatmap.png")
            heatmap_pseudobulk(pb, meta, genes, f"{scenario_name} pseudo-bulk heatmap", heat_png, group_order=HEATMAP_GROUP_ORDER)
            print(f"[OK] heatmap: {heat_png}")

            # Enrichment
            try_enrichr(up_pos, ENRICHR_LIBS, os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__enrich_high_up"))
            try_enrichr(up_neg, ENRICHR_LIBS, os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__enrich_low_up"))

        else:
            pb, meta = build_pseudobulk_for_within(adata, spec["risk"], spec["mode_a"], spec["mode_b"])
            pb = pb.loc[:, (pb.sum(axis=0) >= PSEUDOBULK_MIN_GENE_TOTAL)]
            heat_png = os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__heatmap.png")
            heatmap_pseudobulk(pb, meta, genes, f"{scenario_name} pseudo-bulk heatmap", heat_png, group_order=HEATMAP_GROUP_ORDER)
            print(f"[OK] heatmap: {heat_png}")

            # Enrichment: pos=A-up, neg=B-up
            try_enrichr(up_pos, ENRICHR_LIBS, os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__enrich_A_up"))
            try_enrichr(up_neg, ENRICHR_LIBS, os.path.join(OUT_PLOTS_DIR, f"{scenario_name}__enrich_B_up"))

    print(f"\n[DONE] All outputs written under: {OUT_PLOTS_DIR}")


if __name__ == "__main__":
    main()
