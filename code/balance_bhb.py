#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# python balance_bhb.py --min_age 6 --max_age 70 --num_bins 10  --input_csv /home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv --output_csv /home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all.csv
import argparse
import math
import numpy as np
import pandas as pd


def balance_left_segment(
    df: pd.DataFrame,
    age_col: str,
    min_age: float,
    cut_age: float,
    num_bins: int,
    max_age: float = None,
    seed: int = 42,
    target_per_bin=None,
    target_mode: str = "min_nonzero",
):
    """
    只对 [min_age, upper_age) 区间做“每个bin最多target_per_bin”的下采样抹平。
    upper_age 及以上的样本全部保留。
    - max_age 未提供: upper_age = cut_age
    - max_age 提供:   upper_age = max_age（忽略 cut_age）

    当 target_per_bin=None 时:
      - max_age 提供: 使用左侧非空 bin 计数的“底部 5%”对应值
      - max_age 未提供:
          - min_nonzero: 使用左侧非空 bin 最小计数
          - cut_bin: 使用最靠近 upper_age 左侧那个 bin 的计数
    """
    rng = np.random.default_rng(seed)

    df = df.dropna(subset=[age_col]).copy()

    upper_age = max_age if max_age is not None else cut_age

    left = df[(df[age_col] >= min_age) & (df[age_col] < upper_age)].copy()
    right = df[df[age_col] >= upper_age].copy()

    # bins 只覆盖左半段，确保和“黄线左边抹平”的直觉一致
    bins = np.linspace(min_age, upper_age, num_bins + 1)

    ages_left = left[age_col].to_numpy()
    if len(ages_left) == 0:
        # 左侧没有样本：直接返回原df
        return df.reset_index(drop=True), {
            "min_age": min_age,
            "cut_age": cut_age,
            "max_age": max_age,
            "upper_age": upper_age,
            "num_bins": num_bins,
            "target_per_bin": 0,
            "left_original": 0,
            "left_balanced": 0,
            "right_kept": len(right),
        }

    bin_id = np.digitize(ages_left, bins) - 1  # 0..num_bins-1
    counts = np.bincount(bin_id, minlength=num_bins)

    nonzero = counts[counts > 0]
    auto_target_min = int(nonzero.min()) if len(nonzero) > 0 else 0
    auto_target_cut_bin = int(counts[-1]) if len(counts) > 0 else 0
    auto_target_bottom_5pct = 0
    if len(nonzero) > 0:
        sorted_nonzero = np.sort(nonzero)
        # Nearest-rank definition: bottom 5% among non-empty bins.
        rank = max(1, math.ceil(0.05 * len(sorted_nonzero)))
        auto_target_bottom_5pct = int(sorted_nonzero[rank - 1])

    if target_per_bin is None:
        if max_age is not None:
            target = auto_target_bottom_5pct
        elif target_mode == "min_nonzero":
            target = auto_target_min
        elif target_mode == "cut_bin":
            target = auto_target_cut_bin
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")
    else:
        target = int(target_per_bin)

    keep_idx = []
    for b in range(num_bins):
        idx = np.where(bin_id == b)[0]
        if len(idx) == 0:
            continue
        if len(idx) <= target:
            keep_idx.extend(idx.tolist())
        else:
            keep_idx.extend(rng.choice(idx, size=target, replace=False).tolist())

    left_bal = left.iloc[keep_idx].copy()

    # 合并：左边balanced + 右边全保留
    out = pd.concat([left_bal, right], axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    stats = {
        "min_age": min_age,
        "cut_age": cut_age,
        "max_age": max_age,
        "upper_age": upper_age,
        "num_bins": num_bins,
        "target_per_bin": target,
        "target_mode": target_mode,
        "cut_bin_count_before": auto_target_cut_bin,
        "min_nonzero_count_before": auto_target_min,
        "bottom_5pct_count_before": auto_target_bottom_5pct,
        "left_original": len(left),
        "left_balanced": len(left_bal),
        "right_kept": len(right),
        "left_counts": counts.tolist(),
    }
    return out, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", required=True)
    p.add_argument("--output_csv", required=True)

    p.add_argument("--age_col", default="age")
    p.add_argument("--min_age", type=float, default=18.0)
    p.add_argument("--cut_age", type=float, default=35.0)     # 黄线
    p.add_argument("--max_age", type=float, default=None)     # 提供时忽略 cut_age
    p.add_argument("--num_bins", type=int, default=10)        # 只作用于左侧区间

    # 可选：不填则用“左侧非空bin最小count”来自动抹平
    p.add_argument("--target_per_bin", type=int, default=None)
    p.add_argument(
        "--target_mode",
        type=str,
        choices=["min_nonzero", "cut_bin"],
        default="min_nonzero",
        help="Used only when --target_per_bin is not set and --max_age is not provided",
    )

    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)

    out, stats = balance_left_segment(
        df=df,
        age_col=args.age_col,
        min_age=args.min_age,
        cut_age=args.cut_age,
        max_age=args.max_age,
        num_bins=args.num_bins,
        seed=args.seed,
        target_per_bin=args.target_per_bin,
        target_mode=args.target_mode,
    )

    print("=== Balance stats ===")
    for k, v in stats.items():
        if k != "left_counts":
            print(f"{k}: {v}")
    print(f"left_counts_per_bin(before): {stats['left_counts']}")

    print(f"\nOriginal N={len(df)}")
    print(f"Output   N={len(out)}")

    out.to_csv(args.output_csv, index=False)
