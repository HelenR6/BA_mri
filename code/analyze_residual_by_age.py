#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--bin_width", type=int, default=5)
    parser.add_argument("--out_png", type=str, default="residual_by_age.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    y = df["y_true_year"].values.astype(float)
    y_pred = df["y_pred_year"].values.astype(float)
    resid = y_pred - y

    # define bins
    min_age = np.floor(y.min() / args.bin_width) * args.bin_width
    max_age = np.ceil(y.max() / args.bin_width) * args.bin_width
    bins = np.arange(min_age, max_age + args.bin_width, args.bin_width)

    bin_centers = []
    bin_means = []
    bin_counts = []

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y >= lo) & (y < hi)
        if mask.sum() < 3:  # too few samples → skip
            continue
        bin_centers.append((lo + hi) / 2)
        bin_means.append(resid[mask].mean())
        bin_counts.append(mask.sum())

    # print table
    print("Age_bin_center | mean_residual | N")
    for c, m, n in zip(bin_centers, bin_means, bin_counts):
        print(f"{c:6.1f}          {m:8.3f}       {n}")

    # plot
    plt.figure(figsize=(6, 4))
    plt.axhline(0, color="k", lw=1, ls="--")
    plt.plot(bin_centers, bin_means, "o-", lw=2)
    plt.xlabel("True age (bin center)")
    plt.ylabel("Mean residual (pred - true)")
    plt.title("Residual vs age (binned)")
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"[INFO] Saved plot to {args.out_png}")


if __name__ == "__main__":
    main()
