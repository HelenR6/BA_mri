#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# python generate_db_by_age.py --csv /home/yren/data/BA_fmri/hcp_aging/labels.csv --min_age 40 --max_age 80
import argparse
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser(
        description="Filter CSV rows by age range"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Input CSV file path (must contain 'path' and 'age' columns)"
    )
    parser.add_argument(
        "--min_age",
        type=float,
        required=True,
        help="Minimum age (inclusive)"
    )
    parser.add_argument(
        "--max_age",
        type=float,
        required=True,
        help="Maximum age (inclusive)"
    )

    args = parser.parse_args()

    # ---------- load ----------
    df = pd.read_csv(args.csv)

    if "age" not in df.columns:
        raise ValueError("CSV must contain an 'age' column")

    # ---------- filter ----------
    mask = (df["age"] >= args.min_age) & (df["age"] <= args.max_age)
    df_filtered = df[mask].reset_index(drop=True)

    # ---------- output name ----------
    base, ext = os.path.splitext(args.csv)
    out_csv = f"{base}_{int(args.min_age)}_{int(args.max_age)}{ext}"

    # ---------- save ----------
    df_filtered.to_csv(out_csv, index=False)

    # ---------- log ----------
    print(f"[INFO] Input CSV: {args.csv}")
    print(f"[INFO] Age range: {args.min_age}–{args.max_age}")
    print(f"[INFO] Kept {len(df_filtered)} / {len(df)} rows")
    print(f"[INFO] Saved to: {out_csv}")

if __name__ == "__main__":
    main()
