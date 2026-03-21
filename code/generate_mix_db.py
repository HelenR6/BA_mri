#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser(
        description="Mix two CSV files (same schema) and shuffle rows"
    )
    parser.add_argument(
        "--csv1",
        required=True,
        help="First input CSV (must contain 'path' and 'age')"
    )
    parser.add_argument(
        "--csv2",
        required=True,
        help="Second input CSV (must contain 'path' and 'age')"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="output csv directory"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42)"
    )

    args = parser.parse_args()

    # ---------- load ----------
    df1 = pd.read_csv(args.csv1)
    df2 = pd.read_csv(args.csv2)

    required_cols = {"path", "age"}
    if not required_cols.issubset(df1.columns):
        raise ValueError(f"{args.csv1} must contain columns: {required_cols}")
    if not required_cols.issubset(df2.columns):
        raise ValueError(f"{args.csv2} must contain columns: {required_cols}")

    # ---------- concat ----------
    df_mix = pd.concat([df1, df2], axis=0, ignore_index=True)

    # ---------- shuffle ----------
    df_mix = df_mix.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # ---------- output name ----------
    base1 = os.path.splitext(os.path.basename(args.csv1))[0]
    base2 = os.path.splitext(os.path.basename(args.csv2))[0]
    out_csv = os.path.join(args.output_dir, f"mix_{base1}_{base2}.csv")

    # ---------- save ----------
    df_mix.to_csv(out_csv, index=False)

    # ---------- log ----------
    print(f"[INFO] CSV1: {args.csv1} ({len(df1)} rows)")
    print(f"[INFO] CSV2: {args.csv2} ({len(df2)} rows)")
    print(f"[INFO] Mixed total: {len(df_mix)} rows")
    print(f"[INFO] Shuffled with seed={args.seed}")
    print(f"[INFO] Saved to: {out_csv}")

if __name__ == "__main__":
    main()
