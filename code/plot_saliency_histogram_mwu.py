#!/usr/bin/env python3
"""Plot histogram distributions for two labels and run Mann-Whitney U test."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


ROI_MAP = {
    "wm": "WM",
    "gm": "GM",
    "csf": "CSF",
    "center_box40": "center_box40",
    "ventricle": "ventricle",
    "ventricular": "ventricle",
    "periventricular_plus_ventricle": "peri_vent",
    "peri_vent": "peri_vent",
}

METRIC_MAP = {
    "density": ("density", "saliency density"),
    "sum": ("saliency_sum", "saliency sum"),
    "nvoxels": ("n_voxels", "n voxels"),
    "relative_density": ("relative_density", "relative density"),
}


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())


def infer_age(row: pd.Series, csv_path: Path) -> float | None:
    age_val = pd.to_numeric(row.get("age"), errors="coerce")
    if pd.notna(age_val):
        return float(age_val)
    m = re.search(r"age-(\d+(?:p\d+)?)", csv_path.name)
    if not m:
        return None
    return float(m.group(1).replace("p", "."))


def age_in_range(age: float, min_age: float | None, max_age: float | None) -> bool:
    if min_age is not None and age < min_age:
        return False
    if max_age is not None and age > max_age:
        return False
    return True


def age_range_tag(min_age: float | None, max_age: float | None) -> str:
    if min_age is None and max_age is None:
        return ""
    min_txt = "min" if min_age is None else f"{min_age:g}".replace(".", "p")
    max_txt = "max" if max_age is None else f"{max_age:g}".replace(".", "p")
    return f"_age{min_txt}_{max_txt}"


def age_range_title(min_age: float | None, max_age: float | None) -> str:
    if min_age is None and max_age is None:
        return "all ages"
    if min_age is None:
        return f"age <= {max_age:g}"
    if max_age is None:
        return f"age >= {min_age:g}"
    return f"age {min_age:g}-{max_age:g}"


def compute_cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    x_std = float(np.std(x, ddof=1))
    y_std = float(np.std(y, ddof=1))
    pooled_var = ((x.size - 1) * (x_std ** 2) + (y.size - 1) * (y_std ** 2)) / (x.size + y.size - 2)
    pooled_std = float(np.sqrt(pooled_var))
    if pooled_std == 0.0:
        return float("nan")
    return float((np.mean(x) - np.mean(y)) / pooled_std)


def load_group_values(
    group_dir: Path,
    roi_name: str,
    value_col: str,
    min_age: float | None,
    max_age: float | None,
) -> np.ndarray:
    if not group_dir.exists():
        raise FileNotFoundError(f"group directory does not exist: {group_dir}")

    values: list[float] = []
    for csv_path in sorted(group_dir.glob("*_roi_saliency_density.csv")):
        df = pd.read_csv(csv_path)
        required_cols = {"roi", value_col}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"{csv_path} missing required columns: {required_cols - set(df.columns)}")

        picked = df[df["roi"].astype(str).str.lower() == roi_name.lower()]
        if picked.empty:
            continue

        row = picked.iloc[0]
        age = infer_age(row, csv_path)
        value = pd.to_numeric(row[value_col], errors="coerce")
        if age is None or pd.isna(value):
            continue
        if not age_in_range(age, min_age, max_age):
            continue
        values.append(float(value))

    return np.asarray(values, dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_root",
        type=Path,
        default=Path("analysis_saliency_density/bhb_quasiraw_balanced_all/BHB"),
        help="Directory containing label subfolders with ROI density CSV files.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs=2,
        metavar=("BLUE_LABEL", "RED_LABEL"),
        default=("top3", "bottom3"),
        help="Two subfolder labels under input_root. First is blue histogram, second is red histogram.",
    )
    parser.add_argument(
        "--y",
        type=str,
        choices=sorted(ROI_MAP.keys()),
        default="wm",
        help="ROI key (wm/gm/csf/center_box40/ventricular/periventricular_plus_ventricle).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=sorted(METRIC_MAP.keys()),
        default="density",
        help="X-axis metric.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=14,
        help="Histogram bins.",
    )
    parser.add_argument(
        "--density_norm",
        action="store_true",
        help="If set, show density-normalized histogram instead of counts.",
    )
    parser.add_argument(
        "--alternative",
        type=str,
        choices=["two-sided", "less", "greater"],
        default="two-sided",
        help="Alternative hypothesis for Mann-Whitney U.",
    )
    parser.add_argument(
        "--output_png",
        type=Path,
        default=None,
        help="Output png path.",
    )
    parser.add_argument(
        "--stats_json",
        type=Path,
        default=None,
        help="Optional JSON file to save test statistics.",
    )
    parser.add_argument("--min_age", type=float, default=None, help="Optional minimum age (inclusive).")
    parser.add_argument("--max_age", type=float, default=None, help="Optional maximum age (inclusive).")
    parser.add_argument("--dpi", type=int, default=180, help="Figure dpi.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    roi_name = ROI_MAP[args.y]
    roi_label = (
        "ventricular"
        if roi_name == "ventricle"
        else ("periventricular_plus_ventricle" if roi_name == "peri_vent" else roi_name)
    )
    value_col, metric_label = METRIC_MAP[args.metric]

    blue_label, red_label = args.labels
    blue_vals = load_group_values(args.input_root / blue_label, roi_name, value_col, args.min_age, args.max_age)
    red_vals = load_group_values(args.input_root / red_label, roi_name, value_col, args.min_age, args.max_age)
    if blue_vals.size == 0 or red_vals.size == 0:
        raise RuntimeError(
            f"Need non-empty values for both groups. got {blue_label}={blue_vals.size}, {red_label}={red_vals.size}"
        )

    u_stat, p_value = mannwhitneyu(blue_vals, red_vals, alternative=args.alternative, method="auto")
    cohens_d = compute_cohens_d(blue_vals, red_vals)

    output_png = args.output_png
    if output_png is None:
        range_tag = age_range_tag(args.min_age, args.max_age)
        output_png = args.input_root / (
            f"hist_{args.y}_saliency_{args.metric}_{slugify(blue_label)}_{slugify(red_label)}{range_tag}.png"
        )
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    combined = np.concatenate([blue_vals, red_vals])
    bins = np.histogram_bin_edges(combined, bins=args.bins)

    ax.hist(
        blue_vals,
        bins=bins,
        color="#1f77b4",
        alpha=0.55,
        density=args.density_norm,
        label=f"{blue_label} (n={blue_vals.size})",
    )
    ax.hist(
        red_vals,
        bins=bins,
        color="#d62728",
        alpha=0.55,
        density=args.density_norm,
        label=f"{red_label} (n={red_vals.size})",
    )

    ax.set_xlabel(f"{roi_label} {metric_label}")
    ax.set_ylabel("Density" if args.density_norm else "Count")
    ax.set_title(
        f"Distribution: {roi_label} {metric_label}\n({age_range_title(args.min_age, args.max_age)})"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    p_text = f"Mann-Whitney U={u_stat:.3f}, p={p_value:.6g}\nCohen's d={cohens_d:.4f}"
    ax.text(
        0.02,
        0.98,
        p_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )

    fig.tight_layout()
    fig.savefig(output_png, dpi=args.dpi)
    plt.close(fig)

    stats = {
        "roi": roi_name,
        "metric_column": value_col,
        "metric_label": metric_label,
        "labels": [blue_label, red_label],
        "alternative": args.alternative,
        "n": {blue_label: int(blue_vals.size), red_label: int(red_vals.size)},
        "median": {blue_label: float(np.median(blue_vals)), red_label: float(np.median(red_vals))},
        "mean": {blue_label: float(np.mean(blue_vals)), red_label: float(np.mean(red_vals))},
        "mannwhitney_u": float(u_stat),
        "p_value": float(p_value),
        "cohens_d": float(cohens_d),
        "cohens_d_order": [blue_label, red_label],
        "output_png": str(output_png),
    }

    stats_json = args.stats_json
    if stats_json is None:
        range_tag = age_range_tag(args.min_age, args.max_age)
        stats_json = args.input_root / (
            f"hist_{args.y}_saliency_{args.metric}_{slugify(blue_label)}_{slugify(red_label)}{range_tag}_mwu.json"
        )
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"ROI: {roi_name}")
    print(f"Metric: {value_col}")
    print(f"Age filter: min={args.min_age}, max={args.max_age}")
    print(f"{blue_label}: n={blue_vals.size}, mean={np.mean(blue_vals):.6g}, median={np.median(blue_vals):.6g}")
    print(f"{red_label}: n={red_vals.size}, mean={np.mean(red_vals):.6g}, median={np.median(red_vals):.6g}")
    print(f"Mann-Whitney U: {u_stat:.6g}")
    print(f"p-value ({args.alternative}): {p_value:.6g}")
    print(f"Cohen's d ({blue_label} - {red_label}): {cohens_d:.6g}")
    print(f"Saved histogram: {output_png}")
    print(f"Saved stats json: {stats_json}")


if __name__ == "__main__":
    main()
