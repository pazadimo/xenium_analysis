#!/usr/bin/env python3
"""
Xenium patient-level validation utilities + PER-SCENARIO SUMMARY CSV

Adds 3 analyses per scenario:
1) Patient-level effect plots + consistency
2) LOPO stability (leave-one-patient-out) + core signature
3) Per-patient module score (signature score)

NEW: Writes ONE per-scenario summary CSV with:
- gene, direction (high_up/low_up or A_up/B_up)
- full_run log2FC, padj
- effect consistency (fraction_pairs_consistent or fraction_patients_consistent)
- LOPO pct_significant, pct_same_sign, core flag
- in_core_signature flag

Run:
  python patient_validation_v2.py
"""

import os, glob, re, json, warnings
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

from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats


# -----------------------------
# USER CONFIG
# -----------------------------
HIGH_OUTDIR = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093658__Slide_1__20260123__200614"
LOW_OUTDIR  = "/Users/puriaazadimoghadam/Downloads/Xenium/Xenium_scans/output-XETG00098__0093286__Slide_2__20260123__200614"

HIGH_GEOJSON = "/Users/puriaazadimoghadam/Downloads/High_annotation_v4.geojson"
LOW_GEOJSON  = "/Users/puriaazadimoghadam/Downloads/Low_annotation_v4.geojson"

PIXEL_SIZE = 0.2125
FORCE_ROI_PIXELS_TO_MICRONS = True

DE_RESULTS_DIR = "de_results_roi_comparisons"  # expects DE_<scenario>.csv here
OUT_DIR = "patient_validation_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

TOP_N_GENES_PER_DIRECTION = 30
MAX_GENE_PLOTS_PER_SCENARIO = 60

ALPHA = 0.05
STABILITY_THRESH = 0.75
MIN_TOTAL_COUNTS_PER_SAMPLE = 2000
MIN_GENES_TOTAL = 10

GROUP_ORDER = ("high", "low")  # for HVSL

warnings.simplefilter("ignore", FutureWarning)


# -----------------------------
# Scenario definitions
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

    "10_High_ALLINminusTumor_vs_OverlapALLIN_Tumor": {"type": "within", "risk": "high", "mode_a": "allin_minus_tumor", "mode_b": "overlap_allin_tumor"},
    "11_Low_ALLINminusTumor_vs_OverlapALLIN_Tumor":  {"type": "within", "risk": "low",  "mode_a": "allin_minus_tumor", "mode_b": "overlap_allin_tumor"},
}


# -----------------------------
# Helpers (pipeline core)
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
# Region masks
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
# Pseudobulk + CPM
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

def log1p_cpm(pb_counts: pd.DataFrame) -> pd.DataFrame:
    tot = pb_counts.sum(axis=1).replace(0, np.nan)
    cpm = (pb_counts.div(tot, axis=0) * 1e6).fillna(0.0)
    return np.log1p(cpm)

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
    meta.index = meta.index.astype(str)
    meta = meta.rename_axis("patient_id")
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
# Effect plots + consistency
# -----------------------------
def dotplot_gene(pb_logcpm: pd.DataFrame, meta: pd.DataFrame, gene: str, title: str, out_png: str,
                 group_col: str, group_order: tuple):
    if gene not in pb_logcpm.columns:
        return False

    df = pd.DataFrame({"value": pb_logcpm[gene].values}, index=pb_logcpm.index).join(meta, how="left")
    df = df.dropna(subset=[group_col])

    if df[group_col].nunique() < 2:
        return False

    df[group_col] = pd.Categorical(df[group_col], categories=list(group_order), ordered=True)
    df = df.sort_values(group_col)

    xs = np.arange(len(df))
    plt.figure(figsize=(7, 3.5))
    plt.scatter(xs, df["value"].values, s=28, alpha=0.85)

    for g in group_order:
        sub = df[df[group_col] == g]
        if len(sub) == 0:
            continue
        med = float(np.median(sub["value"].values))
        x_min = sub.index.get_loc(sub.index[0])
        x_max = sub.index.get_loc(sub.index[-1])
        plt.hlines(med, x_min - 0.3, x_max + 0.3, linewidth=2)

    plt.xticks(xs, df.index.astype(str), rotation=90, fontsize=7)
    plt.ylabel("log1p CPM")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return True

def fraction_consistent_hvsl(pb_logcpm: pd.DataFrame, meta: pd.DataFrame, gene: str, direction: str) -> float:
    if gene not in pb_logcpm.columns:
        return np.nan
    df = pd.DataFrame({"value": pb_logcpm[gene].values}, index=pb_logcpm.index).join(meta, how="left")
    df = df.dropna(subset=["risk"])
    high_vals = df[df["risk"] == "high"]["value"].values
    low_vals  = df[df["risk"] == "low"]["value"].values
    if len(high_vals) == 0 or len(low_vals) == 0:
        return np.nan
    H = high_vals.reshape(-1, 1)
    L = low_vals.reshape(1, -1)
    ok = (H > L) if direction == "high_up" else (L > H)
    return float(ok.mean())

def run_patient_effect_plots(scenario: str, spec: dict, de: pd.DataFrame, adata: AnnData):
    scen_dir = os.path.join(OUT_DIR, scenario, "patient_effect_plots")
    os.makedirs(scen_dir, exist_ok=True)

    d = de.copy().replace([np.inf,-np.inf], np.nan).dropna(subset=["log2FoldChange","padj"])
    sig = d[d["padj"] <= ALPHA].copy()
    if sig.empty:
        sig = d.copy()

    pos = sig[sig["log2FoldChange"] > 0].sort_values("padj").head(TOP_N_GENES_PER_DIRECTION).index.tolist()
    neg = sig[sig["log2FoldChange"] < 0].sort_values("padj").head(TOP_N_GENES_PER_DIRECTION).index.tolist()
    genes = (pos + neg)[:MAX_GENE_PLOTS_PER_SCENARIO]

    if spec["type"] == "hvsl":
        pb_counts, meta = build_pseudobulk_for_hvsl(adata, spec["mode"])
        pb_log = log1p_cpm(pb_counts)

        meta2 = meta.copy()
        meta2["risk"] = pd.Categorical(meta2["risk"], categories=list(GROUP_ORDER), ordered=True)
        meta2["patient_id_str"] = meta2.index.astype(str)
        order = meta2.sort_values(["risk","patient_id_str"]).index
        pb_log = pb_log.loc[order]
        meta2 = meta2.loc[order]

        rows = []
        for g in genes:
            direction = "high_up" if (g in pos) else "low_up"
            frac = fraction_consistent_hvsl(pb_log, meta2, g, direction=direction)
            rows.append({
                "gene": g,
                "direction": direction,
                "effect_consistency": frac,  # HVSL uses pairwise fraction
                "effect_consistency_type": "fraction_pairs_consistent",
            })
            out_png = os.path.join(scen_dir, f"{g}.png")
            dotplot_gene(
                pb_log, meta2, g,
                title=f"{scenario} | {g} | {direction} | frac_pairs={frac:.2f}",
                out_png=out_png,
                group_col="risk",
                group_order=GROUP_ORDER,
            )

        eff = pd.DataFrame(rows).to_csv(os.path.join(scen_dir, "gene_effect_consistency.csv"), index=False)
        return pd.read_csv(os.path.join(scen_dir, "gene_effect_consistency.csv"))

    else:
        pb_counts, meta = build_pseudobulk_for_within(adata, spec["risk"], spec["mode_a"], spec["mode_b"])
        pb_log = log1p_cpm(pb_counts)

        meta2 = meta.copy()
        meta2["region_group"] = pd.Categorical(meta2["region_group"], categories=["A","B"], ordered=True)
        meta2["patient_id_str"] = meta2["patient_id"].astype(str)
        order = meta2.sort_values(["region_group","patient_id_str"]).index
        pb_log = pb_log.loc[order]
        meta2 = meta2.loc[order]

        rows = []
        for g in genes:
            if g not in pb_log.columns:
                continue
            ok = []
            for pid in meta2["patient_id"].unique():
                a_idx = f"{pid}__A"
                b_idx = f"{pid}__B"
                if a_idx in pb_log.index and b_idx in pb_log.index:
                    if g in pos:
                        ok.append(float(pb_log.loc[a_idx, g] > pb_log.loc[b_idx, g]))
                    else:
                        ok.append(float(pb_log.loc[b_idx, g] > pb_log.loc[a_idx, g]))
            frac = float(np.mean(ok)) if len(ok) else np.nan
            rows.append({
                "gene": g,
                "direction": "A_up" if (g in pos) else "B_up",
                "effect_consistency": frac,
                "effect_consistency_type": "fraction_patients_consistent",
            })

            out_png = os.path.join(scen_dir, f"{g}.png")
            dotplot_gene(
                pb_log, meta2, g,
                title=f"{scenario} | {g} | {'A_up' if g in pos else 'B_up'} | frac_patients={frac:.2f}",
                out_png=out_png,
                group_col="region_group",
                group_order=("A","B"),
            )

        pd.DataFrame(rows).to_csv(os.path.join(scen_dir, "gene_effect_consistency.csv"), index=False)
        return pd.read_csv(os.path.join(scen_dir, "gene_effect_consistency.csv"))


# -----------------------------
# Module scores
# -----------------------------
def zscore_cols(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=0)) / (df.std(axis=0) + 1e-8)

def run_module_score_analysis(scenario: str, spec: dict, de: pd.DataFrame, adata: AnnData):
    scen_dir = os.path.join(OUT_DIR, scenario, "module_scores")
    os.makedirs(scen_dir, exist_ok=True)

    d = de.copy().replace([np.inf,-np.inf], np.nan).dropna(subset=["log2FoldChange","padj"])
    sig = d[d["padj"] <= ALPHA].copy()
    if sig.empty:
        sig = d.copy()
    pos = sig[sig["log2FoldChange"] > 0].sort_values("padj").head(TOP_N_GENES_PER_DIRECTION).index.tolist()
    neg = sig[sig["log2FoldChange"] < 0].sort_values("padj").head(TOP_N_GENES_PER_DIRECTION).index.tolist()

    if spec["type"] == "hvsl":
        pb_counts, meta = build_pseudobulk_for_hvsl(adata, spec["mode"])
        pb_log = log1p_cpm(pb_counts)

        meta2 = meta.copy()
        meta2["risk"] = pd.Categorical(meta2["risk"], categories=list(GROUP_ORDER), ordered=True)
        meta2["patient_id_str"] = meta2.index.astype(str)
        order = meta2.sort_values(["risk","patient_id_str"]).index
        pb_log = pb_log.loc[order]
        meta2 = meta2.loc[order]

        gpos = [g for g in pos if g in pb_log.columns]
        gneg = [g for g in neg if g in pb_log.columns]

        Z = zscore_cols(pb_log)
        score_high_up = Z[gpos].mean(axis=1) if len(gpos) else pd.Series(np.nan, index=pb_log.index)
        score_low_up  = Z[gneg].mean(axis=1) if len(gneg) else pd.Series(np.nan, index=pb_log.index)

        out = pd.DataFrame({
            "score_high_up": score_high_up,
            "score_low_up": score_low_up,
        }, index=pb_log.index).join(meta2)
        out.to_csv(os.path.join(scen_dir, "module_scores.csv"))

        # plot
        fig, ax = plt.subplots(figsize=(7, 3.8))
        d2 = out.copy().sort_values(["risk","patient_id_str"])
        x = np.arange(len(d2))
        ax.scatter(x, d2["score_high_up"], s=28, alpha=0.85)
        ax.scatter(x, d2["score_low_up"], s=28, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(d2.index.astype(str), rotation=90, fontsize=7)
        ax.set_ylabel("module score (mean z-score)")
        ax.set_title(f"{scenario} module scores (high-up vs low-up)")
        plt.tight_layout()
        plt.savefig(os.path.join(scen_dir, "module_scores.png"), dpi=200)
        plt.close()

        # gene sets used
        with open(os.path.join(scen_dir, "genes_high_up.txt"), "w") as f:
            f.write("\n".join(gpos) + "\n")
        with open(os.path.join(scen_dir, "genes_low_up.txt"), "w") as f:
            f.write("\n".join(gneg) + "\n")

        return {"pos_genes": gpos, "neg_genes": gneg}

    else:
        # within-risk
        pb_counts, meta = build_pseudobulk_for_within(adata, spec["risk"], spec["mode_a"], spec["mode_b"])
        pb_log = log1p_cpm(pb_counts)

        meta2 = meta.copy()
        meta2["region_group"] = pd.Categorical(meta2["region_group"], categories=["A","B"], ordered=True)
        meta2["patient_id_str"] = meta2["patient_id"].astype(str)
        order = meta2.sort_values(["region_group","patient_id_str"]).index
        pb_log = pb_log.loc[order]
        meta2 = meta2.loc[order]

        gpos = [g for g in pos if g in pb_log.columns]
        gneg = [g for g in neg if g in pb_log.columns]

        Z = zscore_cols(pb_log)
        score_A_up = Z[gpos].mean(axis=1) if len(gpos) else pd.Series(np.nan, index=pb_log.index)
        score_B_up = Z[gneg].mean(axis=1) if len(gneg) else pd.Series(np.nan, index=pb_log.index)

        out = pd.DataFrame({
            "score_pos(A_up)": score_A_up,
            "score_neg(B_up)": score_B_up,
        }, index=pb_log.index).join(meta2)
        out.to_csv(os.path.join(scen_dir, "module_scores_within.csv"))

        fig, ax = plt.subplots(figsize=(7, 3.8))
        d2 = out.copy().sort_values(["region_group","patient_id_str"])
        x = np.arange(len(d2))
        ax.scatter(x, d2["score_pos(A_up)"], s=28, alpha=0.85)
        ax.scatter(x, d2["score_neg(B_up)"], s=28, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(d2.index.astype(str), rotation=90, fontsize=7)
        ax.set_ylabel("module score (mean z-score)")
        ax.set_title(f"{scenario} module scores (A-up vs B-up within {spec['risk']})")
        plt.tight_layout()
        plt.savefig(os.path.join(scen_dir, "module_scores.png"), dpi=200)
        plt.close()

        with open(os.path.join(scen_dir, "genes_A_up.txt"), "w") as f:
            f.write("\n".join(gpos) + "\n")
        with open(os.path.join(scen_dir, "genes_B_up.txt"), "w") as f:
            f.write("\n".join(gneg) + "\n")

        return {"pos_genes": gpos, "neg_genes": gneg}


# -----------------------------
# LOPO stability
# -----------------------------
def run_deseq2(pb_counts: pd.DataFrame, meta: pd.DataFrame, design_col: str, ref_level: str, test_level: str) -> pd.DataFrame:
    keep_genes = pb_counts.columns[(pb_counts.sum(axis=0) >= MIN_GENES_TOTAL)]
    pb = pb_counts[keep_genes].copy()

    tot = pb.sum(axis=1)
    keep_samples = tot[tot >= MIN_TOTAL_COUNTS_PER_SAMPLE].index
    pb = pb.loc[keep_samples]
    meta2 = meta.loc[keep_samples].copy()

    if meta2[design_col].nunique() < 2:
        raise ValueError("Not enough groups for DE after filtering.")

    meta2[design_col] = pd.Categorical(meta2[design_col])
    cats = list(meta2[design_col].cat.categories)
    if ref_level in cats and test_level in cats:
        ordered = [ref_level, test_level] + [c for c in cats if c not in (ref_level, test_level)]
        meta2[design_col] = meta2[design_col].cat.reorder_categories(ordered, ordered=True)

    dds = DeseqDataSet(
        counts=pb,
        metadata=meta2,
        design=f"~ {design_col}",
        ref_level=[design_col, ref_level],
        n_cpus=1,
    )
    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=[design_col, test_level, ref_level])
    stat_res.summary()
    return stat_res.results_df.copy()

def lopo_stability_hvsl(pb_counts: pd.DataFrame, meta: pd.DataFrame, full_de: pd.DataFrame, scenario: str):
    scen_dir = os.path.join(OUT_DIR, scenario, "lopo")
    os.makedirs(scen_dir, exist_ok=True)

    full = full_de.copy().replace([np.inf,-np.inf], np.nan).dropna(subset=["log2FoldChange","padj"])
    full_sign = np.sign(full["log2FoldChange"]).replace(0, np.nan)

    patients = meta.index.astype(str).tolist()
    records = []

    for pid in patients:
        meta_lo = meta.drop(index=pid)
        pb_lo = pb_counts.drop(index=pid)
        if meta_lo["risk"].nunique() < 2:
            continue
        try:
            res = run_deseq2(pb_lo, meta_lo, "risk", ref_level="low", test_level="high")
        except Exception as e:
            print(f"[WARN] LOPO failed leaving out {pid}: {e}")
            continue

        res = res.reindex(full.index)
        sig = (res["padj"] < ALPHA)
        same_sign = (np.sign(res["log2FoldChange"]) == full_sign)

        records.append(pd.DataFrame({
            "gene": full.index,
            "left_out": pid,
            "significant": sig.values,
            "same_sign": same_sign.values,
        }))

    if not records:
        print(f"[WARN] No LOPO runs succeeded for {scenario}")
        return None

    df = pd.concat(records, axis=0)
    agg = df.groupby("gene").agg(
        pct_significant=("significant", "mean"),
        pct_same_sign=("same_sign", "mean"),
        n_runs=("significant", "size"),
    ).reset_index()

    agg = agg.merge(full[["log2FoldChange","padj"]], left_on="gene", right_index=True, how="left")
    agg["core"] = (agg["pct_significant"] >= STABILITY_THRESH) & (agg["pct_same_sign"] >= STABILITY_THRESH)

    agg.to_csv(os.path.join(scen_dir, "lopo_stability.csv"), index=False)
    agg[agg["core"]].sort_values(["pct_significant","pct_same_sign"], ascending=False).to_csv(
        os.path.join(scen_dir, "core_signature.csv"), index=False
    )
    return agg

def lopo_stability_within(pb_counts: pd.DataFrame, meta: pd.DataFrame, full_de: pd.DataFrame, scenario: str):
    scen_dir = os.path.join(OUT_DIR, scenario, "lopo")
    os.makedirs(scen_dir, exist_ok=True)

    full = full_de.copy().replace([np.inf,-np.inf], np.nan).dropna(subset=["log2FoldChange","padj"])
    full_sign = np.sign(full["log2FoldChange"]).replace(0, np.nan)

    patients = sorted(meta["patient_id"].astype(str).unique().tolist())
    records = []

    for pid in patients:
        drop_idx = [f"{pid}__A", f"{pid}__B"]
        meta_lo = meta.drop(index=[i for i in drop_idx if i in meta.index], errors="ignore")
        pb_lo = pb_counts.drop(index=[i for i in drop_idx if i in pb_counts.index], errors="ignore")
        if meta_lo["region_group"].nunique() < 2:
            continue
        try:
            res = run_deseq2(pb_lo, meta_lo, "region_group", ref_level="B", test_level="A")
        except Exception as e:
            print(f"[WARN] LOPO failed leaving out {pid}: {e}")
            continue

        res = res.reindex(full.index)
        sig = (res["padj"] < ALPHA)
        same_sign = (np.sign(res["log2FoldChange"]) == full_sign)

        records.append(pd.DataFrame({
            "gene": full.index,
            "left_out": pid,
            "significant": sig.values,
            "same_sign": same_sign.values,
        }))

    if not records:
        print(f"[WARN] No LOPO runs succeeded for {scenario}")
        return None

    df = pd.concat(records, axis=0)
    agg = df.groupby("gene").agg(
        pct_significant=("significant", "mean"),
        pct_same_sign=("same_sign", "mean"),
        n_runs=("significant", "size"),
    ).reset_index()

    agg = agg.merge(full[["log2FoldChange","padj"]], left_on="gene", right_index=True, how="left")
    agg["core"] = (agg["pct_significant"] >= STABILITY_THRESH) & (agg["pct_same_sign"] >= STABILITY_THRESH)

    agg.to_csv(os.path.join(scen_dir, "lopo_stability.csv"), index=False)
    agg[agg["core"]].sort_values(["pct_significant","pct_same_sign"], ascending=False).to_csv(
        os.path.join(scen_dir, "core_signature.csv"), index=False
    )
    return agg


# -----------------------------
# NEW: Per-scenario summary CSV
# -----------------------------
def make_scenario_summary(scenario: str,
                          de: pd.DataFrame,
                          effect_df: pd.DataFrame | None,
                          lopo_df: pd.DataFrame | None,
                          module_gene_sets: dict | None):
    """
    Produces one CSV with:
    - top genes (union of module gene sets + genes in effect_df)
    - direction
    - full-run log2FC, padj
    - effect consistency
    - LOPO stability metrics
    - in_core_signature flag
    """
    scen_dir = os.path.join(OUT_DIR, scenario)
    os.makedirs(scen_dir, exist_ok=True)

    # Start from DE
    d = de.copy().replace([np.inf,-np.inf], np.nan).dropna(subset=["log2FoldChange","padj"])
    d["gene"] = d.index.astype(str)
    d = d[["gene","log2FoldChange","padj"]].copy()

    # Determine direction per gene using full-run log2FC
    d["direction"] = np.where(d["log2FoldChange"] > 0, "pos", "neg")

    # Choose gene list
    genes = set()
    if effect_df is not None and "gene" in effect_df.columns:
        genes.update(effect_df["gene"].astype(str).tolist())
    if module_gene_sets is not None:
        genes.update([g for g in module_gene_sets.get("pos_genes", [])])
        genes.update([g for g in module_gene_sets.get("neg_genes", [])])

    # If still empty (unlikely), fall back to top by padj
    if not genes:
        genes = set(d.sort_values("padj").head(2 * TOP_N_GENES_PER_DIRECTION)["gene"].tolist())

    # Restrict base table
    base = d[d["gene"].isin(sorted(genes))].copy()

    # Merge effect consistency
    if effect_df is not None and not effect_df.empty:
        eff = effect_df.copy()
        eff["gene"] = eff["gene"].astype(str)
        base = base.merge(
            eff[["gene","direction","effect_consistency","effect_consistency_type"]],
            on="gene",
            how="left",
            suffixes=("","_eff")
        )
        # prefer the explicit direction from effect_df if present
        base["direction"] = base["direction_eff"].combine_first(base["direction"])
        base = base.drop(columns=["direction_eff"], errors="ignore")
    else:
        base["effect_consistency"] = np.nan
        base["effect_consistency_type"] = np.nan

    # Merge LOPO stability
    if lopo_df is not None and not lopo_df.empty:
        lp = lopo_df.copy()
        lp["gene"] = lp["gene"].astype(str)
        base = base.merge(
            lp[["gene","pct_significant","pct_same_sign","n_runs","core"]],
            on="gene",
            how="left"
        )
        base["in_core_signature"] = base["core"].fillna(False).astype(bool)
    else:
        base["pct_significant"] = np.nan
        base["pct_same_sign"] = np.nan
        base["n_runs"] = np.nan
        base["core"] = np.nan
        base["in_core_signature"] = False

    # Sort nicely
    base = base.sort_values(["padj","log2FoldChange"], ascending=[True, False])

    out_csv = os.path.join(scen_dir, "scenario_summary.csv")
    base.to_csv(out_csv, index=False)
    print(f"[OK] summary: {out_csv}")


# -----------------------------
# Load combined AnnData once
# -----------------------------
def load_all_data():
    print("Loading slides once for patient validation...")
    ad_high = load_slide(HIGH_OUTDIR, HIGH_GEOJSON, "high")
    ad_low  = load_slide(LOW_OUTDIR,  LOW_GEOJSON,  "low")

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
        scenario = os.path.basename(f).replace("DE_", "").replace(".csv", "")
        if scenario not in SCENARIOS:
            print(f"[SKIP] Unknown scenario (not in SCENARIOS map): {scenario}")
            continue

        spec = SCENARIOS[scenario]
        print(f"\n=== Scenario: {scenario} ===")
        de = pd.read_csv(f, index_col=0)

        # 1) Effect plots + consistency table
        effect_df = run_patient_effect_plots(scenario, spec, de, adata)

        # 3) Module gene sets + module score plots
        module_sets = run_module_score_analysis(scenario, spec, de, adata)

        # 2) LOPO stability
        lopo_df = None
        if spec["type"] == "hvsl":
            pb_counts, meta = build_pseudobulk_for_hvsl(adata, spec["mode"])
            meta = meta.dropna(subset=["risk"])
            pb_counts = pb_counts.loc[meta.index]
            lopo_df = lopo_stability_hvsl(pb_counts, meta, de, scenario)
        else:
            pb_counts, meta = build_pseudobulk_for_within(adata, spec["risk"], spec["mode_a"], spec["mode_b"])
            meta = meta.dropna(subset=["region_group","patient_id"])
            pb_counts = pb_counts.loc[meta.index]
            lopo_df = lopo_stability_within(pb_counts, meta, de, scenario)

        # NEW 4) Summary CSV per scenario
        make_scenario_summary(
            scenario=scenario,
            de=de,
            effect_df=effect_df,
            lopo_df=lopo_df,
            module_gene_sets=module_sets
        )

        print(f"[OK] Outputs for {scenario} written under: {os.path.join(OUT_DIR, scenario)}")

    print(f"\n[DONE] All scenarios processed. See: {OUT_DIR}")


if __name__ == "__main__":
    main()
