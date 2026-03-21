#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from monai.data import CacheDataset, Dataset
from torch.utils.data import DataLoader

from new_train_densenet169_BA_fmri import (
    CFG,
    DB_CFG,
    build_model,
    evaluate_and_save_val,
    make_transforms,
    read_labels_csv,
    with_db_prefix,
)


@dataclass
class AgeStandardizer:
    mean: float
    std: float

    def norm(self, x: float) -> float:
        return (x - self.mean) / (self.std + 1e-8)

    def denorm(self, x):
        return x * self.std + self.mean


def ensure_db_dir(base_path: str, db: str) -> str:
    base_path = os.path.abspath(os.path.expanduser(base_path))
    if os.path.basename(base_path.rstrip("/")) == db:
        return base_path
    return os.path.join(base_path, db)


def resolve_model_dir(db: str, model_root: str = None) -> Tuple[str, List[str]]:
    roots = [model_root] if model_root else ["./analysis", "./analysis_paper_aligned"]
    tried = []
    for root in roots:
        model_dir = ensure_db_dir(root, db)
        tried.append(model_dir)
        if os.path.isdir(model_dir):
            return model_dir, tried
    raise FileNotFoundError(f"Could not find model directory for db='{db}'. Tried: {tried}")


def resolve_ckpt_path(db: str, model_dir: str, ckpt_arg: str) -> Tuple[str, List[str]]:
    if os.path.isabs(ckpt_arg) or os.path.sep in ckpt_arg:
        candidates = [os.path.abspath(os.path.expanduser(ckpt_arg))]
    else:
        candidates = [
            os.path.join(model_dir, with_db_prefix(db, ckpt_arg)),
            os.path.join(model_dir, ckpt_arg),
        ]

    for path in candidates:
        if os.path.exists(path):
            return path, candidates
    raise FileNotFoundError(f"Checkpoint not found. Tried: {candidates}")


def load_age_standardizer(db: str, model_dir: str, ckpt, age_std_arg: str = None) -> Tuple[AgeStandardizer, str]:
    if age_std_arg:
        candidates = [os.path.abspath(os.path.expanduser(age_std_arg))]
    else:
        candidates = [
            os.path.join(model_dir, with_db_prefix(db, "age_standardizer.json")),
            os.path.join(model_dir, "age_standardizer.json"),
        ]

    for path in candidates:
        if os.path.exists(path):
            with open(path, "r") as f:
                js = json.load(f)
            if "mean" in js and "std" in js:
                return AgeStandardizer(mean=float(js["mean"]), std=float(js["std"])), path
            raise ValueError(f"Age standardizer file missing mean/std: {path}")

    if isinstance(ckpt, dict) and "age_mean" in ckpt and "age_std" in ckpt:
        return AgeStandardizer(mean=float(ckpt["age_mean"]), std=float(ckpt["age_std"])), "checkpoint(age_mean/age_std)"

    raise FileNotFoundError(
        "Could not load age standardizer from json or checkpoint. "
        "Expected file like '{db}_age_standardizer.json' or ckpt keys age_mean/age_std."
    )


def resolve_test_labels_and_format(test_db: str) -> Tuple[str, str]:
    if test_db not in DB_CFG:
        raise KeyError(f"Unknown test_db='{test_db}'. Please add it to DB_CFG.")

    test_cfg = DB_CFG[test_db]
    split_mode = test_cfg.get("split", "auto")
    data_format = test_cfg.get("format", "nifti")

    if split_mode == "predefined":
        labels_csv = test_cfg.get("val_csv")
        if not labels_csv:
            raise KeyError(f"DB_CFG['{test_db}'] has split=predefined but no val_csv.")
    else:
        labels_csv = test_cfg.get("labels_csv")
        if not labels_csv:
            raise KeyError(f"DB_CFG['{test_db}'] has no labels_csv.")

    return labels_csv, data_format


def fit_line(x, y) -> Tuple[float, float]:
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)


def pearsonr_only(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pearsonr_with_p(x, y) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return pearsonr_only(x, y), float("nan")
    try:
        from scipy.stats import pearsonr as sp_pearsonr

        r, p = sp_pearsonr(x, y)
        return float(r), float(p)
    except Exception:
        return pearsonr_only(x, y), float("nan")


def format_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "nan"
    if p < 1e-10:
        return "<1e-10"
    return f"{p:.3g}"


def save_analysis_png(pred_csv: str, bias_json: str, out_png: str, title: str = None) -> None:
    y_true, y_pred = [], []
    with open(pred_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_true.append(float(row["y_true_year"]))
            y_pred.append(float(row["y_pred_year"]))

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)

    mae = float(np.mean(np.abs(p - y)))
    r, pval = pearsonr_with_p(y, p)
    a_fit, b_fit = fit_line(y, p)

    resid = p - y
    a_resid, b_resid = fit_line(y, resid)
    _, pval_resid = pearsonr_with_p(y, resid)

    with open(bias_json, "r") as f:
        bias = json.load(f)
    a_use = float(bias["a"])
    b_use = float(bias["b"])

    p_corr = (p - b_use) / (a_use + 1e-12)
    mae_corr = float(np.mean(np.abs(p_corr - y)))
    r_corr, pval_corr = pearsonr_with_p(y, p_corr)

    lo = float(min(y.min(), p.min()))
    hi = float(max(y.max(), p.max()))
    pad = 0.05 * (hi - lo + 1e-9)
    lo2, hi2 = lo - pad, hi + pad
    xs = np.linspace(lo2, hi2, 200)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(y, p, s=18, alpha=0.8)
    ax.plot([lo2, hi2], [lo2, hi2], linestyle="--")
    ax.plot(xs, a_fit * xs + b_fit)
    ax.set_xlabel("True age (years)")
    ax.set_ylabel("Predicted age (years)")
    ax.set_xlim(lo2, hi2)
    ax.set_ylim(lo2, hi2)
    ax.set_title("Pred vs True")

    txt_left = (
        f"N={len(y)}\n"
        f"MAE={mae:.2f}\n"
        f"r={r:.3f} (p={format_p(pval)})\n"
        f"fit: pred={a_fit:.3f}*true+{b_fit:.2f}\n"
        f"resid slope={a_resid:.3f}\n"
        f"corr MAE={mae_corr:.2f}\n"
        f"corr r={r_corr:.3f} (p={format_p(pval_corr)})\n"
    )
    ax.text(
        0.03,
        0.97,
        txt_left,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    ax = axes[1]
    ax.scatter(y, resid, s=18, alpha=0.8)
    ax.axhline(0.0, linestyle="--")
    ax.plot(xs, a_resid * xs + b_resid)
    ax.set_xlabel("True age (years)")
    ax.set_ylabel("Residual (pred - true)")
    ax.set_title("Residual vs True")

    txt_right = (
        "Residual vs age:\n"
        f"slope={a_resid:.3f}\n"
        f"p={format_p(pval_resid)}"
    )
    ax.text(
        0.97,
        0.97,
        txt_right,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    if title:
        fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved analysis plot to: {out_png}")


def main():
    parser = argparse.ArgumentParser(
        description="Test DenseNet169 brain-age model on a test DB defined in DB_CFG."
    )
    parser.add_argument("--db", type=str, required=True, choices=sorted(DB_CFG.keys()))
    parser.add_argument("--test_db", type=str, required=True, choices=sorted(DB_CFG.keys()))
    parser.add_argument("--model_root", type=str, default=None, help="Root folder containing {db}/... outputs")
    parser.add_argument("--out_dir", type=str, default=None, help="Default: same folder as checkpoint")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint name or full path")
    parser.add_argument("--age_std", type=str, default=None, help="Optional age standardizer json path")
    parser.add_argument("--test_data_format", type=str, default=None, choices=["npy_vol", "npy", "nifti", "mgz"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_cache", action="store_true")
    parser.add_argument("--cache_rate", type=float, default=1.0)
    parser.add_argument("--max_age", type=float, default=95.0)
    parser.add_argument("--out_png", type=str, default=None, help="Default: {db}_aging_analysis_{test_db}.png in out_dir")
    args = parser.parse_args()

    labels_csv, db_data_format = resolve_test_labels_and_format(args.test_db)
    test_data_format = args.test_data_format or db_data_format

    print(f"[INFO] db={args.db}")
    print(f"[INFO] test_db={args.test_db}")
    print(f"[INFO] labels_csv={labels_csv}")
    print(f"[INFO] test_data_format={test_data_format}")
    print(f"[INFO] model_root={args.model_root if args.model_root else 'auto(analysis, analysis_paper_aligned)'}")

    model_dir, tried_dirs = resolve_model_dir(args.db, args.model_root)
    print(f"[INFO] model_dir={model_dir}")
    print(f"[INFO] tried_model_dirs={tried_dirs}")

    ckpt_path, tried_ckpts = resolve_ckpt_path(args.db, model_dir, args.ckpt)
    print(f"[INFO] ckpt={ckpt_path}")
    print(f"[INFO] tried_ckpt_paths={tried_ckpts}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    age_std, age_std_source = load_age_standardizer(args.db, model_dir, ckpt, args.age_std)
    print(f"[INFO] age_std_source={age_std_source}")
    print(f"[INFO] age_mean={age_std.mean:.6f}, age_std={age_std.std:.6f}")

    cfg = CFG()
    cfg.num_workers = args.num_workers

    items = read_labels_csv(labels_csv, max_age=args.max_age)
    for it in items:
        it["age"] = float(age_std.norm(it["age"]))
    print(f"[INFO] test_N={len(items)}")

    tfm = make_transforms(cfg, train=False, data_format=test_data_format)

    if args.use_cache:
        ds = CacheDataset(
            data=items,
            transform=tfm,
            cache_rate=args.cache_rate,
            num_workers=args.num_workers,
        )
    else:
        ds = Dataset(data=items, transform=tfm)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=(args.num_workers > 0),
    )

    dropout = 0.0
    if isinstance(ckpt, dict) and isinstance(ckpt.get("cfg"), dict):
        dropout = float(ckpt["cfg"].get("dropout", 0.0))
    cfg.dropout = dropout

    model = build_model(cfg).to(device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir)) if args.out_dir else model_dir
    os.makedirs(out_dir, exist_ok=True)

    out_csv = os.path.join(out_dir, with_db_prefix(args.db, f"val_predictions_{args.test_db}.csv"))
    out_json = os.path.join(out_dir, with_db_prefix(args.db, f"val_bias_{args.test_db}.json"))
    out_png = args.out_png or os.path.join(out_dir, with_db_prefix(args.db, f"aging_analysis_{args.test_db}.png"))

    mae, stats = evaluate_and_save_val(
        model=model,
        loader=loader,
        device=device,
        age_std=age_std,
        out_csv=out_csv,
        out_json=out_json,
        verbose=True,
    )

    print(f"[RESULT] test MAE (years) = {mae:.4f}")
    print(f"[RESULT] N = {stats['N']}, corr = {stats['corr']:.4f}, slope = {stats['a']:.4f}, bias_slope = {stats['resid_slope']:.4f}")
    save_analysis_png(
        pred_csv=out_csv,
        bias_json=out_json,
        out_png=out_png,
        title=f"{args.db} (test: {args.test_db})",
    )
    print("[INFO] outputs:")
    print(f"  {out_csv}")
    print(f"  {out_json}")
    print(f"  {out_png}")


if __name__ == "__main__":
    main()
