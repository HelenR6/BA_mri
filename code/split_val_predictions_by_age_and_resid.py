#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_INPUT = (
    "/home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/"
    "bhb_quasiraw_balanced_all_val_predictions_original.csv"
)


def _tag_number(x: float) -> str:
    s = f"{float(x):g}"
    return s.replace("-", "m").replace(".", "p")


def _default_prefix(input_csv: str) -> str:
    stem = os.path.splitext(os.path.basename(input_csv))[0]
    if stem.endswith("_predictions_original"):
        return stem[: -len("_predictions_original")]
    if stem.endswith("_predictions"):
        return stem[: -len("_predictions")]
    return stem


def load_input_df(input_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv).reset_index(drop=True)

    required_cols = {"path", "y_true_year", "y_pred_year", "resid_year"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{input_csv} missing columns: {required_cols}")

    if "subject" in df.columns:
        subject_col = "subject"
    elif "subject_id" in df.columns:
        subject_col = "subject_id"
    else:
        raise ValueError(f"{input_csv} must contain either 'subject' or 'subject_id' column")

    out = pd.DataFrame()
    out["path"] = df["path"].astype(str)
    out["subject"] = df[subject_col].astype(str)
    if "age_label" in df.columns:
        out["age_label"] = pd.to_numeric(df["age_label"], errors="coerce")
    else:
        out["age_label"] = pd.to_numeric(df["y_true_year"], errors="coerce")

    out["y_true_year"] = pd.to_numeric(df["y_true_year"], errors="coerce")
    out["y_pred_year"] = pd.to_numeric(df["y_pred_year"], errors="coerce")
    out["resid_year"] = pd.to_numeric(df["resid_year"], errors="coerce")
    out["abs_error"] = out["resid_year"].abs()

    if out[["age_label", "y_true_year", "y_pred_year", "resid_year"]].isna().any().any():
        raise ValueError(f"{input_csv} contains non-numeric values in required numeric columns")

    return out


def build_output_paths(
    output_dir: str,
    prefix: str,
    age_min: float,
    age_max: float,
    gap_threshold: float,
) -> Dict[str, str]:
    age_tag = f"age{_tag_number(age_min)}_{_tag_number(age_max)}"
    thr_tag = _tag_number(gap_threshold)

    return {
        "within": os.path.join(output_dir, f"{prefix}_{age_tag}_gapwithin{thr_tag}.csv"),
        "below": os.path.join(output_dir, f"{prefix}_{age_tag}_gapbelow{thr_tag}.csv"),
        "above": os.path.join(output_dir, f"{prefix}_{age_tag}_gapabove{thr_tag}.csv"),
    }


def make_age_bins(age_min: float, age_max: float, age_step: float) -> Tuple[List[float], List[str]]:
    if age_step <= 0:
        raise ValueError("age_step must be > 0")
    if age_max <= age_min:
        raise ValueError("age_max must be > age_min")

    edges = list(np.arange(age_min, age_max + age_step, age_step))
    if edges[-1] < age_max:
        edges.append(age_max)
    if edges[-1] > age_max:
        edges[-1] = age_max
    labels = [f"{int(edges[i])}-{int(edges[i + 1])}" for i in range(len(edges) - 1)]
    return edges, labels


def select_by_bins(
    df: pd.DataFrame,
    age_min: float,
    age_max: float,
    age_step: float,
    k_per_bin: int,
    mae_rank: str,
) -> pd.DataFrame:
    if k_per_bin <= 0:
        raise ValueError("k_per_bin must be > 0")

    edges, labels_txt = make_age_bins(age_min, age_max, age_step)
    out = df.copy()
    out["age_bin"] = pd.cut(
        out["y_true_year"],
        bins=edges,
        labels=labels_txt,
        right=True,
        include_lowest=True,
    )

    ascending = (str(mae_rank).lower() != "bottom")
    selected = []
    for b in labels_txt:
        group = out[out["age_bin"] == b].sort_values("abs_error", ascending=ascending)
        picked = group.head(k_per_bin)
        if len(picked) < k_per_bin:
            print(f"[WARN] age bin {b}: only {len(picked)} samples (requested {k_per_bin})")
        selected.append(picked)

    if not selected:
        return out.iloc[0:0].copy()
    return pd.concat(selected, axis=0).reset_index(drop=True)


def build_bins_output_path(
    output_dir: str,
    prefix: str,
    age_min: float,
    age_max: float,
    age_step: float,
    mae_rank: str,
    k_per_bin: int,
) -> str:
    return os.path.join(
        output_dir,
        f"{prefix}_bins_{_tag_number(age_min)}_{_tag_number(age_max)}_step{_tag_number(age_step)}_{mae_rank}{int(k_per_bin)}.csv",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter val predictions by age range and residual threshold, "
            "then export CSV(s) in guided_bp-style columns."
        )
    )
    parser.add_argument("--input_csv", type=str, default=DEFAULT_INPUT)
    parser.add_argument("--age_min", type=float, required=True)
    parser.add_argument("--age_max", type=float, required=True)
    parser.add_argument("--gap_threshold", type=float, default=5.0)
    parser.add_argument("--age_step", type=float, default=None)
    parser.add_argument("--k_per_bin", type=int, default=3)
    parser.add_argument("--mae_rank", type=str, default="top", choices=["top", "bottom"])
    parser.add_argument(
        "--group",
        type=str,
        choices=["within", "below", "above"],
        default=None,
        help="Optional group selector. If set, export only this one group.",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--prefix", type=str, default=None)
    args = parser.parse_args()

    if args.age_max < args.age_min:
        raise ValueError("age_max must be >= age_min")
    if args.gap_threshold < 0:
        raise ValueError("gap_threshold must be >= 0")
    if args.age_step is not None and args.group is not None:
        raise ValueError("--group is only for gap-threshold mode, not bin-selection mode")

    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.input_csv))
    os.makedirs(output_dir, exist_ok=True)

    prefix = args.prefix or _default_prefix(args.input_csv)
    df = load_input_df(args.input_csv)

    cols = [
        "path",
        "subject",
        "age_label",
        "y_true_year",
        "y_pred_year",
        "resid_year",
        "abs_error",
        "age_bin",
    ]
    print(f"[INFO] input rows: {len(df)}")

    if args.age_step is not None:
        selected = select_by_bins(
            df=df,
            age_min=args.age_min,
            age_max=args.age_max,
            age_step=args.age_step,
            k_per_bin=args.k_per_bin,
            mae_rank=args.mae_rank,
        )
        selected = selected[cols]
        out_csv = build_bins_output_path(
            output_dir=output_dir,
            prefix=prefix,
            age_min=args.age_min,
            age_max=args.age_max,
            age_step=args.age_step,
            mae_rank=args.mae_rank,
            k_per_bin=args.k_per_bin,
        )
        selected.to_csv(out_csv, index=False)
        print(
            f"[INFO] bins mode: age[{args.age_min:g},{args.age_max:g}] "
            f"step={args.age_step:g} rank={args.mae_rank} k={args.k_per_bin} -> {len(selected)} rows"
        )
        print(f"[INFO] output: {out_csv}")
    else:
        age_bin_txt = f"{args.age_min:g}-{args.age_max:g}"
        age_mask = (df["y_true_year"] >= args.age_min) & (df["y_true_year"] <= args.age_max)
        age_df = df.loc[age_mask].copy()
        age_df["age_bin"] = age_bin_txt

        thr = float(args.gap_threshold)
        group_to_df = {
            "within": age_df.loc[age_df["resid_year"].abs() <= thr].copy(),
            "below": age_df.loc[age_df["resid_year"] < -thr].copy(),
            "above": age_df.loc[age_df["resid_year"] > thr].copy(),
        }
        for key in list(group_to_df.keys()):
            group_to_df[key] = group_to_df[key][cols]

        output_paths = build_output_paths(
            output_dir=output_dir,
            prefix=prefix,
            age_min=args.age_min,
            age_max=args.age_max,
            gap_threshold=args.gap_threshold,
        )

        print(f"[INFO] in age range [{args.age_min:g}, {args.age_max:g}]: {len(age_df)}")
        if args.group is None:
            for g in ("within", "below", "above"):
                out_csv = output_paths[g]
                out_df = group_to_df[g]
                out_df.to_csv(out_csv, index=False)
                if g == "within":
                    desc = f"|resid_year| <= {thr:g}"
                elif g == "below":
                    desc = f"resid_year < -{thr:g}"
                else:
                    desc = f"resid_year > {thr:g}"
                print(f"[INFO] {desc}: {len(out_df)} -> {out_csv}")
        else:
            out_csv = output_paths[args.group]
            out_df = group_to_df[args.group]
            out_df.to_csv(out_csv, index=False)
            print(f"[INFO] group={args.group}: {len(out_df)} -> {out_csv}")


if __name__ == "__main__":
    main()
