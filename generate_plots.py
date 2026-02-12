#!/usr/bin/env python3
"""
generate_plots.py — ALLIN effectiveness report (ambiguity-proof)

Fixes:
- patient_id being both index + column causing pandas ambiguity
- robust ordering of patients (High first, then Low) and within-group by patient_id
- warnings for missing genes/patients instead of crashing

Run:
  python generate_plots.py \
    --exports_dir /Users/puriaazadimoghadam/work/Xenium_analysis/exports_for_interpretation \
    --validation_dir /Users/puriaazadimoghadam/work/Xenium_analysis/patient_validation_outputs \
    --analysis_dir /Users/puriaazadimoghadam/work/Xenium_analysis/de_results_roi_comparisons \
    --out_dir allin_effectiveness_report
"""

import os, zipfile, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCEN_1 = "1_ALLIN_high_vs_low"
SCEN_5 = "5_ALLIN_minus_Tumor_high_vs_low"
SCEN_6 = "6_High_ALLINminusTumor_vs_Tumor"
SCEN_8 = "8_High_ALLIN_vs_Tumor"

KEY_GENES = ["AMACR", "PCA3", "PRNCR1", "PENK", "LASP1", "BCORL1", "ABTB2"]


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def maybe_unzip(zip_path: str | None, out_dir: str) -> str | None:
    if zip_path is None:
        return None
    ensure_dir(out_dir)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    return out_dir

def find_file(root: str, filename: str) -> str | None:
    for dirpath, _, files in os.walk(root):
        if filename in files:
            return os.path.join(dirpath, filename)
    return None

def load_pseudobulk_logcpm(exports_root: str, scenario: str) -> pd.DataFrame:
    fname = f"pseudobulk_logcpm__{scenario}.csv"
    path = find_file(exports_root, fname)
    if path is None:
        raise FileNotFoundError(f"Could not find {fname} under {exports_root}")
    return pd.read_csv(path, index_col=0)

def load_scenario_summary(validation_root: str | None, scenario: str) -> pd.DataFrame | None:
    if validation_root is None:
        return None
    for dirpath, _, files in os.walk(validation_root):
        if os.path.basename(dirpath) == scenario and "scenario_summary.csv" in files:
            return pd.read_csv(os.path.join(dirpath, "scenario_summary.csv"))
    return None

def load_de_table(analysis_root: str | None, scenario: str) -> pd.DataFrame | None:
    if analysis_root is None:
        return None
    target = f"DE_{scenario}.csv"
    for dirpath, _, files in os.walk(analysis_root):
        if target in files:
            df = pd.read_csv(os.path.join(dirpath, target))
            if df.columns[0].lower() == "unnamed: 0":
                df = df.rename(columns={df.columns[0]: "gene"})
            return df
    return None


def compute_roi_stats(roi_cells: pd.DataFrame):
    wide = roi_cells.pivot_table(
        index=["patient_id", "risk"],
        columns="region_set",
        values="n_cells",
        aggfunc="sum",
        fill_value=0
    ).reset_index()

    if "Overlap_ALLIN_Tumor" in wide.columns and "ALLIN" in wide.columns:
        wide["overlap_frac"] = wide["Overlap_ALLIN_Tumor"] / wide["ALLIN"].replace(0, np.nan)
    else:
        wide["overlap_frac"] = np.nan

    stats = []
    metrics = [
        "ALLIN", "Tumor", "ALLIN_minus_Tumor",
        "Union_ALLIN_Tumor", "Overlap_ALLIN_Tumor", "overlap_frac"
    ]
    for risk, sub in wide.groupby("risk"):
        for col in metrics:
            if col not in sub.columns:
                continue
            vals = sub[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            if len(vals) == 0:
                continue
            stats.append({
                "risk": risk,
                "metric": col,
                "n_patients": int(len(vals)),
                "median": float(np.median(vals)),
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })
    stats_df = pd.DataFrame(stats).sort_values(["metric", "risk"])
    return wide, stats_df

def plot_overlap_fraction(wide: pd.DataFrame, out_png: str):
    df = wide.dropna(subset=["overlap_frac"]).copy()
    if df.empty:
        print("[WARN] No overlap_frac available; skipping overlap plot.")
        return

    df["risk"] = pd.Categorical(df["risk"], categories=["high", "low"], ordered=True)
    df = df.sort_values(["risk", "patient_id"])

    plt.figure(figsize=(6.5, 4))
    rng = np.random.default_rng(0)
    for i, risk in enumerate(["high", "low"]):
        sub = df[df["risk"] == risk]
        if sub.empty:
            continue
        x = np.full(len(sub), i, dtype=float) + (rng.random(len(sub)) - 0.5) * 0.18
        plt.scatter(x, sub["overlap_frac"].values, s=35, alpha=0.85)
        med = float(np.median(sub["overlap_frac"].values))
        plt.hlines(med, i - 0.25, i + 0.25, linewidth=2)

    plt.xticks([0, 1], ["High risk", "Low risk"])
    plt.ylabel("Overlap fraction = Overlap(ALLIN,Tumor) / ALLIN")
    plt.title("ALLIN overlaps Tumor much more in high-risk")
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _patient_order(meta: pd.DataFrame, patient_ids: pd.Index) -> pd.Index:
    """
    Returns patient order: high first then low, within each group by patient_id.
    Meta can have patient_id as column; we do not allow it as both index+column.
    """
    # meta expected columns: patient_id, risk
    meta2 = meta.drop_duplicates(subset=["patient_id"]).copy()
    meta2["risk"] = pd.Categorical(meta2["risk"], categories=["high", "low"], ordered=True)
    meta2 = meta2.set_index("patient_id", drop=True)

    # keep only present patient_ids
    common = [pid for pid in patient_ids if pid in meta2.index]
    meta2 = meta2.loc[common]

    # sort by risk then by index (patient_id) without ambiguity
    meta2 = meta2.sort_values(["risk"], kind="mergesort")
    # within each risk: sort by index
    ordered = []
    for r in ["high", "low"]:
        sub = meta2[meta2["risk"].astype(str) == r]
        ordered.extend(sorted(sub.index.astype(str)))
    return pd.Index(ordered)


def dotplot_hvsl_with_meta(pb: pd.DataFrame, meta: pd.DataFrame, genes: list[str], out_png: str, title: str):
    keep_genes = [g for g in genes if g in pb.columns]
    if not keep_genes:
        print(f"[WARN] {title}: none of requested genes in pseudobulk columns.")
        return

    order = _patient_order(meta, pb.index)
    if len(order) == 0:
        print(f"[WARN] {title}: no patients in common between meta and pseudobulk.")
        return

    pb2 = pb.loc[order, keep_genes]

    # build aligned risk vector
    meta2 = meta.drop_duplicates(subset=["patient_id"]).set_index("patient_id")
    risks = meta2.loc[order, "risk"].astype(str).values

    n = len(keep_genes)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    x = np.arange(len(order))
    xticks = [str(pid) for pid in order]

    for ax, g in zip(axes, keep_genes):
        ax.scatter(x, pb2[g].values, s=30, alpha=0.85)

        for risk in ["high", "low"]:
            idx = np.where(risks == risk)[0]
            if len(idx) == 0:
                continue
            med = float(np.median(pb2.iloc[idx][g].values))
            ax.hlines(med, idx.min() - 0.3, idx.max() + 0.3, linewidth=2)

        ax.set_title(g)
        ax.set_xticks(x)
        ax.set_xticklabels(xticks, rotation=90, fontsize=7)
        ax.set_ylabel("log1p CPM")

    fig.suptitle(title, y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def paired_plot_within(pb_ab: pd.DataFrame, genes: list[str], out_png: str, title: str, label_A: str, label_B: str):
    keep_genes = [g for g in genes if g in pb_ab.columns]
    if not keep_genes:
        print(f"[WARN] {title}: requested genes missing.")
        return

    patients = sorted({idx.split("__")[0] for idx in pb_ab.index if "__" in idx})
    paired = []
    for pid in patients:
        if f"{pid}__A" in pb_ab.index and f"{pid}__B" in pb_ab.index:
            paired.append(pid)
    if not paired:
        print(f"[WARN] {title}: no paired rows found.")
        return

    n = len(keep_genes)
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, g in zip(axes, keep_genes):
        for pid in paired:
            a = float(pb_ab.loc[f"{pid}__A", g])
            b = float(pb_ab.loc[f"{pid}__B", g])
            ax.plot([0, 1], [a, b], marker="o", linewidth=1, alpha=0.75)

        ax.set_xticks([0, 1])
        ax.set_xticklabels([label_A, label_B])
        ax.set_title(g)
        ax.set_ylabel("log1p CPM")

    fig.suptitle(title, y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def build_top_genes_table(analysis_root: str | None, validation_root: str | None, scenario_list: list[str], top_k: int = 15) -> pd.DataFrame:
    rows = []
    for scen in scenario_list:
        summ = load_scenario_summary(validation_root, scen)
        if summ is not None and {"padj", "log2FoldChange"}.issubset(summ.columns):
            df = summ.replace([np.inf, -np.inf], np.nan).dropna(subset=["padj", "log2FoldChange"]).copy()
            df = df.sort_values("padj").head(top_k)
            for _, r in df.iterrows():
                rows.append({
                    "scenario": scen,
                    "gene": r.get("gene"),
                    "log2FoldChange": r.get("log2FoldChange"),
                    "padj": r.get("padj"),
                    "direction": r.get("direction"),
                    "effect_consistency": r.get("effect_consistency"),
                    "pct_significant_LOPO": r.get("pct_significant"),
                    "pct_same_sign_LOPO": r.get("pct_same_sign"),
                    "core_signature": r.get("in_core_signature"),
                })
            continue

        de = load_de_table(analysis_root, scen)
        if de is not None and {"gene", "padj", "log2FoldChange"}.issubset(de.columns):
            de2 = de.replace([np.inf, -np.inf], np.nan).dropna(subset=["padj", "log2FoldChange"])
            de2 = de2.sort_values("padj").head(top_k)
            for _, r in de2.iterrows():
                rows.append({
                    "scenario": scen,
                    "gene": r["gene"],
                    "log2FoldChange": r["log2FoldChange"],
                    "padj": r["padj"],
                    "direction": "pos" if r["log2FoldChange"] > 0 else "neg",
                    "effect_consistency": np.nan,
                    "pct_significant_LOPO": np.nan,
                    "pct_same_sign_LOPO": np.nan,
                    "core_signature": np.nan,
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports_zip", default=None)
    ap.add_argument("--validation_zip", default=None)
    ap.add_argument("--analysis_zip", default=None)

    ap.add_argument("--exports_dir", default=None)
    ap.add_argument("--validation_dir", default=None)
    ap.add_argument("--analysis_dir", default=None)

    ap.add_argument("--out_dir", default="allin_effectiveness_report")
    args = ap.parse_args()

    OUT = args.out_dir
    PLOTS = os.path.join(OUT, "plots")
    TABLES = os.path.join(OUT, "tables")
    ensure_dir(OUT); ensure_dir(PLOTS); ensure_dir(TABLES)

    exports_root = args.exports_dir or maybe_unzip(args.exports_zip, os.path.join(OUT, "_unzipped_exports"))
    validation_root = args.validation_dir or maybe_unzip(args.validation_zip, os.path.join(OUT, "_unzipped_validation"))
    analysis_root = args.analysis_dir or maybe_unzip(args.analysis_zip, os.path.join(OUT, "_unzipped_analysis"))

    if exports_root is None:
        raise ValueError("Need --exports_dir or --exports_zip")

    roi_path = find_file(exports_root, "roi_cell_counts_per_patient.csv")
    if roi_path is None:
        raise FileNotFoundError("Could not find roi_cell_counts_per_patient.csv under exports root.")
    roi_cells = pd.read_csv(roi_path)

    wide, stats_df = compute_roi_stats(roi_cells)
    wide.to_csv(os.path.join(TABLES, "overlap_fraction_by_patient.csv"), index=False)
    stats_df.to_csv(os.path.join(TABLES, "roi_stats_by_risk.csv"), index=False)
    print("[OK] wrote ROI tables")

    plot_overlap_fraction(wide, os.path.join(PLOTS, "overlap_fraction_high_vs_low.png"))
    print("[OK] wrote overlap plot")

    meta = wide[["patient_id", "risk"]].copy()

    pb1 = load_pseudobulk_logcpm(exports_root, SCEN_1)
    pb5 = load_pseudobulk_logcpm(exports_root, SCEN_5)

    dotplot_hvsl_with_meta(
        pb1, meta, KEY_GENES,
        out_png=os.path.join(PLOTS, "allin_high_vs_low__dotplots__AMACR_PCA3_PRNCR1_PENK.png"),
        title=f"{SCEN_1}: per-patient log1p CPM"
    )
    dotplot_hvsl_with_meta(
        pb5, meta, KEY_GENES,
        out_png=os.path.join(PLOTS, "allin_minus_tumor_high_vs_low__dotplots__AMACR_PCA3_PRNCR1_PENK.png"),
        title=f"{SCEN_5}: per-patient log1p CPM (ALLIN minus Tumor)"
    )
    print("[OK] wrote HVSL dotplots")

    pb8 = load_pseudobulk_logcpm(exports_root, SCEN_8)
    paired_plot_within(
        pb8, genes=["AMACR", "PCA3"],
        out_png=os.path.join(PLOTS, "highrisk_paired__ALLIN_vs_Tumor__AMACR_PCA3.png"),
        title=f"{SCEN_8} (High risk): paired per patient",
        label_A="ALLIN (A)",
        label_B="Tumor (B)"
    )

    pb6 = load_pseudobulk_logcpm(exports_root, SCEN_6)
    paired_plot_within(
        pb6, genes=["AMACR", "PCA3"],
        out_png=os.path.join(PLOTS, "highrisk_paired__ALLINminusTumor_vs_Tumor__AMACR_PCA3.png"),
        title=f"{SCEN_6} (High risk): paired per patient",
        label_A="ALLIN−Tumor (A)",
        label_B="Tumor (B)"
    )
    print("[OK] wrote within-high paired plots")

    scenario_list = [SCEN_1, SCEN_5, SCEN_6, SCEN_8]
    top_table = build_top_genes_table(analysis_root, validation_root, scenario_list, top_k=150)
    top_table.to_csv(os.path.join(TABLES, "scenario_top_genes_table.csv"), index=False)
    print("[OK] wrote scenario_top_genes_table.csv")

    print("\n[DONE] Outputs in:", OUT)


if __name__ == "__main__":
    main()
