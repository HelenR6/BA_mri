#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Join val predictions with labels (subject/path), then select low-error subjects per age bin."
    )
    parser.add_argument("--pred_csv", type=str, required=True,
                        help="CSV with columns: y_true_year, y_pred_year, resid_year")
    parser.add_argument("--labels_csv", type=str, required=True,
                        help="CSV with columns: path, age")
    parser.add_argument("--out_joined", type=str, default="val_predictions_with_subject.csv")
    parser.add_argument("--out_selected", type=str, default="guided_bp_selected_subjects.csv")
    parser.add_argument("--n_bins", type=int, default=6,
                        help="Number of age bins (quantile bins).")
    parser.add_argument("--k_per_bin", type=int, default=5,
                        help="Pick top-k lowest abs error in each age bin.")
    parser.add_argument("--true_age_tol", type=float, default=0.25,
                        help="Tolerance to check y_true_year vs labels age.")
    args = parser.parse_args()

    pred = pd.read_csv(args.pred_csv)
    labels = pd.read_csv(args.labels_csv)

    required_pred = {"y_true_year", "y_pred_year", "resid_year"}
    required_labels = {"path", "age"}
    if not required_pred.issubset(pred.columns):
        raise ValueError(f"pred_csv missing required columns {required_pred}, got {list(pred.columns)}")
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"labels_csv missing required columns {required_labels}, got {list(labels.columns)}")

    if len(pred) != len(labels):
        raise ValueError(
            f"Row count mismatch: pred={len(pred)}, labels={len(labels)}. "
            "Cannot safely join by row index."
        )

    joined = pred.copy().reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    joined["path"] = labels["path"].astype(str)
    joined["age_label"] = labels["age"].astype(float)
    joined["subject"] = joined["path"].map(lambda p: os.path.basename(p))
    joined["abs_error"] = joined["resid_year"].abs()

    # Sanity check: true age in prediction file should match labels age (approximately)
    max_abs_diff = float(np.max(np.abs(joined["y_true_year"].values - joined["age_label"].values)))
    if max_abs_diff > args.true_age_tol:
        print(
            f"[WARN] max |y_true_year - age_label| = {max_abs_diff:.3f} > tol={args.true_age_tol}. "
            "Please verify ordering/split."
        )
    else:
        print(f"[INFO] age alignment check passed (max abs diff={max_abs_diff:.3f})")

    # Quantile bins give better coverage than fixed-width when ages are imbalanced.
    joined["age_bin"] = pd.qcut(joined["y_true_year"], q=args.n_bins, duplicates="drop")

    picked = []
    for _, g in joined.groupby("age_bin", observed=True):
        g_sorted = g.sort_values("abs_error", ascending=True)
        picked.append(g_sorted.head(args.k_per_bin))
    selected = pd.concat(picked, axis=0).sort_values(["y_true_year", "abs_error"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(args.out_joined) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_selected) or ".", exist_ok=True)
    joined.to_csv(args.out_joined, index=False)
    selected.to_csv(args.out_selected, index=False)

    print(f"[INFO] joined saved: {args.out_joined} (N={len(joined)})")
    print(f"[INFO] selected saved: {args.out_selected} (N={len(selected)})")
    print("[INFO] selected age-bin counts:")
    print(selected["age_bin"].value_counts().sort_index())


if __name__ == "__main__":
    main()

