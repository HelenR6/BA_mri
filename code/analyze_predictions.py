#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json

def fit_line(x, y):
    # y = a*x + b
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)

def pearsonr_only(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def pearsonr_with_p(x, y):
    """
    Returns (r, p). Uses scipy if available; otherwise returns (r, nan).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return pearsonr_only(x, y), float("nan")

    try:
        from scipy.stats import pearsonr as sp_pearsonr
        r, p = sp_pearsonr(x, y)
        return float(r), float(p)
    except Exception:
        # scipy 不可用：退化为只有 r
        return pearsonr_only(x, y), float("nan")

def format_p(p):
    if p is None or np.isnan(p):
        return "nan"
    # 更易读：很小就用阈值
    if p < 1e-10:
        return "<1e-10"
    return f"{p:.3g}"

DB_TO_valDB = {
    "hcp_aging": "quanta_40_70",
    "quanta": "hcp_aging_40_70",
    # "quanta_40_70": "hcp_aging",
    
}
def with_db_prefix(db: str, filename: str) -> str:
    """Return '{db}_{filename}' unless filename already starts with '{db}_'."""
    base = os.path.basename(filename)
    if base.startswith(f"{db}_"):
        return filename
    return f"{db}_{filename}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, required=True, help="database/dataset name, used to build all paths")
    ap.add_argument("--csv", required=True, help="prediction csv with y_true_year, y_pred_year")
    ap.add_argument("--out_csv", default=None, help="optional: write corrected predictions csv")
    ap.add_argument(
        "--stats_path",
        type=str,
        required=True,
    )

    ap.add_argument("--a", type=float, default=None, help="optional: use provided slope for correction")
    ap.add_argument("--b", type=float, default=None, help="optional: use provided intercept for correction")
    ap.add_argument("--out_png", default=None, help="save figure to this path (e.g., analysis.png)")
    ap.add_argument("--title", default=None, help="optional title for the plot")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "y_true_year" not in df.columns or "y_pred_year" not in df.columns:
        raise ValueError(f"CSV must contain y_true_year and y_pred_year. Got: {list(df.columns)}")

    y = df["y_true_year"].to_numpy(dtype=float)
    p = df["y_pred_year"].to_numpy(dtype=float)

    # basic stats
    mae = float(np.mean(np.abs(p - y)))
    r, pval = pearsonr_with_p(y, p)
    a_fit, b_fit = fit_line(y, p)

    print(f"[INFO] N={len(df)}")
    print(f"[INFO] MAE (years): {mae:.3f}")
    print(f"[INFO] Pearson r(true, pred): {r:.3f} (p={format_p(pval)})")
    print(f"[INFO] Fit pred = a*true + b: a={a_fit:.3f}, b={b_fit:.3f}")

    # residual trend
    resid = p - y
    a_resid, b_resid = fit_line(y, resid)
    r_resid, pval_resid = pearsonr_with_p(y, resid)
    print(f"[INFO] Fit resid = a*true + b: a={a_resid:.3f} (negative => low ages overestimated, high ages underestimated)")
    print(f"[INFO] Pearson r(true, resid): {r_resid:.3f} (p={format_p(pval_resid)})")

    # Cole correction (diagnostic unless you pass HCP-val a,b)
    val_bias_json = os.path.join(args.stats_path, with_db_prefix(args.db, "val_bias.json"))

    with open(val_bias_json, "r") as f:
        data = json.load(f)

    a = data["a"]
    b = data["b"]
    a_use, b_use = a, b
    # if args.a is not None and args.b is not None:
    #     a_use, b_use = float(args.a), float(args.b)
    #     tag = "provided (paper-safe if from HCP-val)"
    # else:
    #     a_use, b_use = a_fit, b_fit
    #     tag = "quanta_fit (NOT paper-clean)"

    p_corr = (p - b_use) / (a_use + 1e-12)
    mae_corr = float(np.mean(np.abs(p_corr - y)))
    r_corr, pval_corr = pearsonr_with_p(y, p_corr)

    print(f"[INFO] Cole correction using: a={a_use:.3f}, b={b_use:.3f}")
    print(f"[RESULT] Corrected MAE (years): {mae_corr:.3f}")
    print(f"[RESULT] Corrected Pearson r: {r_corr:.3f} (p={format_p(pval_corr)})")

    if args.out_csv:
        df["y_pred_year_corrected"] = p_corr
        df["abs_err_year_corrected"] = np.abs(p_corr - y)
        df.to_csv(args.out_csv, index=False)
        print(f"[INFO] Wrote: {args.out_csv}")

    # ---------- Plot ----------
    if args.out_png:
        # ranges for lines
        lo = float(min(y.min(), p.min()))
        hi = float(max(y.max(), p.max()))
        pad = 0.05 * (hi - lo + 1e-9)
        lo2, hi2 = lo - pad, hi + pad

        xs = np.linspace(lo2, hi2, 200)
        fit_pred = a_fit * xs + b_fit
        fit_resid = a_resid * xs + b_resid

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # (1) pred vs true
        ax = axes[0]
        ax.scatter(y, p, s=18, alpha=0.8)
        ax.plot([lo2, hi2], [lo2, hi2], linestyle="--")  # y=x
        ax.plot(xs, fit_pred)  # fitted line
        ax.set_xlabel("True age (years)")
        ax.set_ylabel("Predicted age (years)")
        ax.set_xlim(lo2, hi2)
        ax.set_ylim(lo2, hi2)
        ax.set_title("Pred vs True")

        # 左图保留你原来的信息（不改动你的习惯）
        txt_left = (
            f"N={len(df)}\n"
            f"MAE={mae:.2f}\n"
            f"r={r:.3f} (p={format_p(pval)})\n"
            f"fit: pred={a_fit:.3f}*true+{b_fit:.2f}\n"
            f"resid slope={a_resid:.3f}\n"
            f"corr MAE={mae_corr:.2f}\n"
            f"corr r={r_corr:.3f} (p={format_p(pval_corr)})\n"
            # f"Cole: {tag}"
        )
        ax.text(
            0.03, 0.97, txt_left,
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
        )

        # (2) residual vs true
        ax = axes[1]
        ax.scatter(y, resid, s=18, alpha=0.8)
        ax.axhline(0.0, linestyle="--")
        ax.plot(xs, fit_resid)  # residual trend
        ax.set_xlabel("True age (years)")
        ax.set_ylabel("Residual (pred - true)")
        ax.set_title("Residual vs True")

        # ✅ 右图右上角：只保留两个最有用的数（slope + p）
        # p 用 resid vs age 的 Pearson 检验（等价于检验 slope=0 的显著性）
        if np.isnan(pval_resid):
            print("[WARN] p-value is nan. If you want p-values, install scipy: pip install scipy")

        txt_right = (
            "Residual vs age:\n"
            f"slope={a_resid:.3f}\n"
            f"p={format_p(pval_resid)}"
        )
        ax.text(
            0.97, 0.97, txt_right,
            transform=ax.transAxes,
            va="top", ha="right",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
        )

        if args.title:
            fig.suptitle(args.title)

        fig.tight_layout()
        fig.savefig(args.out_png, dpi=200)
        print(f"[INFO] Saved plot to {args.out_png}")

if __name__ == "__main__":
    main()
