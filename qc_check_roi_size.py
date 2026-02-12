#!/usr/bin/env python3
"""
QC for pseudo-bulk DE:
- Extract DESeq2 size factors (PyDESeq2 if possible; else robust fallback)
- Plot cell count vs size factor (per patient)
- Flag outlier patients

Run:
  python qc_check_roi_size.py
"""

import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt

# PyDESeq2 is optional here; we will fall back if API differs.
try:
    from pydeseq2.dds import DeseqDataSet
    HAVE_PYDESEQ2 = True
except Exception:
    HAVE_PYDESEQ2 = False


# -----------------------------
# CONFIG
# -----------------------------
OUTDIR = "qc_size_factors"
os.makedirs(OUTDIR, exist_ok=True)

OUTLIER_Z_THRESH = 3.0
USE_IQR_RULE = True
PSEUDOBULK_MIN_GENE_TOTAL = 10


# -----------------------------
# Helpers (pseudobulk + masks)
# -----------------------------
def _to_csr(X):
    if sp.issparse(X):
        return X.tocsr()
    return sp.csr_matrix(X)

def pseudobulk_counts(adata, group_key: str) -> pd.DataFrame:
    X = _to_csr(adata.X)
    groups = adata.obs[group_key]
    valid = groups.notna()
    ad = adata[valid].copy()
    groups = ad.obs[group_key].astype("category")

    codes = groups.cat.codes.to_numpy()
    n_cells = ad.n_obs
    n_groups = len(groups.cat.categories)

    G = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), codes)),
        shape=(n_cells, n_groups),
    )
    pb = (G.T @ _to_csr(ad.X)).astype(np.int64)
    return pd.DataFrame(pb.toarray(), index=groups.cat.categories.astype(str), columns=ad.var_names.astype(str))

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

def build_pseudobulk_for_hvsl(adata, mode: str):
    """
    Returns:
      pb: patients x genes (raw counts)
      meta: index=patient_id with columns risk, n_cells, total_counts
    """
    mask = region_mask(adata.obs, mode)
    ad_sub = adata[mask].copy()
    ad_sub = ad_sub[ad_sub.obs["patient_id"].notna()].copy()

    cell_counts = ad_sub.obs.groupby("patient_id").size().rename("n_cells")
    pb = pseudobulk_counts(ad_sub, "patient_id")

    # filter very-low-total genes for stability
    pb = pb.loc[:, (pb.sum(axis=0) >= PSEUDOBULK_MIN_GENE_TOTAL)]

    total_counts = pb.sum(axis=1).rename("total_counts")

    risk = (
        ad_sub.obs[["patient_id", "risk"]]
        .dropna()
        .groupby("patient_id")["risk"]
        .agg(lambda s: s.value_counts().index[0])
        .rename("risk")
    )

    meta = pd.concat([risk, cell_counts, total_counts], axis=1).dropna()
    meta.index = meta.index.astype(str)
    meta = meta.rename_axis("patient_id")

    pb = pb.loc[meta.index]
    return pb, meta


# -----------------------------
# Size factor computation
# -----------------------------
def deseq2_median_of_ratios_size_factors(counts: pd.DataFrame) -> pd.Series:
    """
    DESeq2 median-of-ratios size factors (robust fallback).

    Steps:
    1) geometric mean per gene across samples (ignoring zeros)
    2) ratio = count / geom_mean
    3) size factor per sample = median(ratio over genes with geom_mean>0)
    """
    X = counts.to_numpy(dtype=float)

    # geometric mean per gene ignoring zeros:
    # gm = exp(mean(log(x))) over x>0
    with np.errstate(divide="ignore", invalid="ignore"):
        logX = np.where(X > 0, np.log(X), np.nan)
    gm = np.exp(np.nanmean(logX, axis=0))  # axis=0 because samples x genes

    valid_genes = np.isfinite(gm) & (gm > 0)
    if valid_genes.sum() < 10:
        # if too few genes, fall back to library-size scaling
        lib = X.sum(axis=1)
        sf = lib / np.median(lib[lib > 0])
        return pd.Series(sf, index=counts.index, name="size_factor")

    ratios = X[:, valid_genes] / gm[valid_genes][None, :]
    # median over genes
    sf = np.nanmedian(ratios, axis=1)
    # normalize so median sf = 1
    sf = sf / np.nanmedian(sf)
    return pd.Series(sf, index=counts.index, name="size_factor")


def _extract_size_factors_from_dds(dds, sample_index) -> pd.Series | None:
    """
    Try multiple attribute locations across PyDESeq2 versions.
    """
    # 1) direct attr
    if hasattr(dds, "size_factors"):
        v = getattr(dds, "size_factors")
        try:
            return pd.Series(np.asarray(v).ravel(), index=sample_index, name="size_factor")
        except Exception:
            pass

    # 2) obs column
    if hasattr(dds, "obs") and isinstance(dds.obs, pd.DataFrame):
        for col in ["size_factors", "size_factor", "sf", "sfs"]:
            if col in dds.obs.columns:
                return pd.Series(dds.obs[col].to_numpy(), index=sample_index, name="size_factor")

    # 3) obsm
    if hasattr(dds, "obsm") and isinstance(dds.obsm, dict):
        for key in ["size_factors", "size_factor", "sf", "sfs"]:
            if key in dds.obsm:
                v = dds.obsm[key]
                return pd.Series(np.asarray(v).ravel(), index=sample_index, name="size_factor")

    # 4) private attr
    for attr in ["_size_factors", "_size_factor", "_sf", "_sfs"]:
        if hasattr(dds, attr):
            v = getattr(dds, attr)
            try:
                return pd.Series(np.asarray(v).ravel(), index=sample_index, name="size_factor")
            except Exception:
                pass

    return None


def fit_size_factors_only(counts_df: pd.DataFrame, meta: pd.DataFrame, design_col: str = "risk") -> pd.Series:
    """
    Preferred: use PyDESeq2 if compatible, else fallback to DESeq2 median-of-ratios.
    """
    counts = counts_df.astype(np.int64)
    sample_index = counts.index

    # Fast + robust fallback
    fallback = deseq2_median_of_ratios_size_factors(counts)

    if not HAVE_PYDESEQ2:
        return fallback

    md = meta[[design_col]].copy()
    md[design_col] = md[design_col].astype("category")

    # Try both constructor signatures
    try:
        dds = DeseqDataSet(
            counts=counts,
            clinical=md,
            design_factors=design_col,
            refit_cooks=False,
            n_cpus=1,
        )
    except TypeError:
        try:
            dds = DeseqDataSet(
                counts=counts,
                metadata=md,
                design_factors=design_col,
                refit_cooks=False,
                n_cpus=1,
            )
        except Exception:
            return fallback

    # Fit size factors
    try:
        dds.fit_size_factors()
    except Exception:
        return fallback

    sf = _extract_size_factors_from_dds(dds, sample_index)
    if sf is None:
        # can't extract from this version; use fallback
        return fallback

    # normalize to median=1 (keep consistent)
    sf = sf / np.median(sf[sf > 0])
    sf.name = "size_factor"
    return sf


# -----------------------------
# Outlier flagging
# -----------------------------
def flag_outliers(series: pd.Series) -> pd.DataFrame:
    x = series.astype(float).replace(0, np.nan).dropna()
    lx = np.log(x)

    med = np.median(lx)
    mad = np.median(np.abs(lx - med)) + 1e-12
    rz = (lx - med) / (1.4826 * mad)

    z_flag = np.abs(rz) > OUTLIER_Z_THRESH

    if USE_IQR_RULE:
        q1, q3 = np.percentile(lx, [25, 75])
        iqr = (q3 - q1) + 1e-12
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        iqr_flag = (lx < lo) | (lx > hi)
    else:
        iqr_flag = pd.Series(False, index=lx.index)

    outlier = z_flag | iqr_flag

    out = pd.DataFrame(
        {
            "log_size_factor": lx,
            "robust_z_log_sf": rz,
            "z_flag": z_flag,
            "iqr_flag": iqr_flag,
            "outlier": outlier,
        },
        index=lx.index,
    )
    out = out.reindex(series.index)
    for c in ["z_flag", "iqr_flag", "outlier"]:
        out[c] = out[c].fillna(False)
    return out


# -----------------------------
# Plotting
# -----------------------------
def plot_cells_vs_sf(meta_sf: pd.DataFrame, title: str, out_png: str):
    df = meta_sf.dropna(subset=["n_cells", "size_factor"]).copy()

    plt.figure(figsize=(7.2, 5.6))
    if "risk" in df.columns:
        for grp, sub in df.groupby("risk"):
            plt.scatter(sub["n_cells"], sub["size_factor"], s=40, alpha=0.8, label=str(grp))
            for pid, row in sub[sub["outlier"]].iterrows():
                plt.text(row["n_cells"], row["size_factor"], str(pid), fontsize=8)
        plt.legend(title="risk", loc="best")
    else:
        plt.scatter(df["n_cells"], df["size_factor"], s=40, alpha=0.8)
        for pid, row in df[df["outlier"]].iterrows():
            plt.text(row["n_cells"], row["size_factor"], str(pid), fontsize=8)

    plt.yscale("log")
    plt.xlabel("Cells in ROI (per patient)")
    plt.ylabel("Size factor (log scale)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# -----------------------------
# Scenarios
# -----------------------------
HVSL_SCENARIOS = {
    "1_ALLIN_high_vs_low":               "allin",
    "2_Tumor_high_vs_low":               "tumor",
    "3_Union_ALLIN_Tumor_high_vs_low":   "union_allin_tumor",
    "4_Overlap_ALLIN_Tumor_high_vs_low": "overlap_allin_tumor",
    "5_ALLIN_minus_Tumor_high_vs_low":   "allin_minus_tumor",
}


# -----------------------------
# MAIN
# -----------------------------
def main():
    from bulk_analysis_per_region_v3 import load_all_data  # adjust if needed
    adata = load_all_data()

    all_rows = []

    for scen_name, mode in HVSL_SCENARIOS.items():
        print(f"\n=== QC scenario: {scen_name} ({mode}) ===")

        pb, meta = build_pseudobulk_for_hvsl(adata, mode)

        sf = fit_size_factors_only(pb, meta, design_col="risk")
        meta_sf = meta.join(sf)

        flags = flag_outliers(meta_sf["size_factor"])
        meta_sf = meta_sf.join(flags)

        out_csv = os.path.join(OUTDIR, f"{scen_name}__qc_size_factors.csv")
        meta_sf.to_csv(out_csv)
        print(f"[OK] wrote: {out_csv}")

        out_png = os.path.join(OUTDIR, f"{scen_name}__cells_vs_size_factor.png")
        plot_cells_vs_sf(meta_sf, f"{scen_name}: Cells in ROI vs size factor", out_png)
        print(f"[OK] plot: {out_png}")

        outliers = meta_sf.index[meta_sf["outlier"]].astype(str).tolist()
        all_rows.append({
            "scenario": scen_name,
            "mode": mode,
            "n_patients": int(meta_sf.shape[0]),
            "n_outliers": int(len(outliers)),
            "outliers": ";".join(outliers),
            "min_sf": float(meta_sf["size_factor"].min()),
            "max_sf": float(meta_sf["size_factor"].max()),
        })

    summary = pd.DataFrame(all_rows)
    summary_csv = os.path.join(OUTDIR, "qc_summary.csv")
    summary.to_csv(summary_csv, index=False)
    print(f"\n[DONE] Summary: {summary_csv}")


if __name__ == "__main__":
    main()
