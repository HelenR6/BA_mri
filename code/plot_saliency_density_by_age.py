#!/usr/bin/env python3
"""Plot age vs ROI saliency metric for two label groups."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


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


def parse_subject_id(text: str) -> str:
    match = re.search(r"(sub-[A-Za-z0-9]+)", text)
    return match.group(1) if match else "unknown_subject"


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


def load_group_points(
    group_dir: Path,
    group_name: str,
    roi_name: str,
    value_col: str,
    min_age: float | None,
    max_age: float | None,
) -> pd.DataFrame:
    if not group_dir.exists():
        raise FileNotFoundError(f"group directory does not exist: {group_dir}")

    points: list[dict[str, object]] = []
    for csv_path in sorted(group_dir.glob("*_roi_saliency_density.csv")):
        df = pd.read_csv(csv_path)
        required_cols = {"age", "roi", value_col}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"{csv_path} missing required columns: {required_cols - set(df.columns)}")

        picked = df[df["roi"].astype(str).str.lower() == roi_name.lower()]
        if picked.empty:
            continue

        row = picked.iloc[0]
        age = infer_age(row, csv_path)
        y_value = pd.to_numeric(row[value_col], errors="coerce")
        if age is None or pd.isna(y_value):
            continue
        if not age_in_range(age, min_age, max_age):
            continue

        subject_id = row.get("subject_id", "")
        if pd.isna(subject_id) or str(subject_id).strip() == "":
            subject_id = parse_subject_id(csv_path.name)

        points.append(
            {
                "age": float(age),
                "y_value": float(y_value),
                "subject_id": str(subject_id),
                "group": group_name,
            }
        )

    return pd.DataFrame(points)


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
        help="Two subfolder labels under input_root. First is blue points, second is red points.",
    )
    parser.add_argument(
        "--y",
        type=str,
        choices=sorted(ROI_MAP.keys()),
        default="wm",
        help="Which ROI to show on Y axis (wm/gm/csf/center_box40/ventricular/periventricular_plus_ventricle).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["density", "sum", "nvoxels", "relative_density"],
        default="density",
        help="Y-axis metric: density, sum, nvoxels, or relative_density.",
    )
    parser.add_argument(
        "--output_png",
        type=Path,
        default=None,
        help="Output png path. Defaults to <input_root>/age_vs_<y>_saliency_<metric>_<label1>_<label2>.png",
    )
    parser.add_argument("--min_age", type=float, default=None, help="Optional minimum age (inclusive).")
    parser.add_argument("--max_age", type=float, default=None, help="Optional maximum age (inclusive).")
    parser.add_argument("--dpi", type=int, default=180, help="Figure dpi.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    roi_name = ROI_MAP[args.y]
    if roi_name == "ventricle":
        roi_label = "ventricular"
    elif roi_name == "peri_vent":
        roi_label = "periventricular_plus_ventricle"
    else:
        roi_label = roi_name
    if args.metric == "density":
        value_col = "density"
        metric_label = "saliency density"
    elif args.metric == "sum":
        value_col = "saliency_sum"
        metric_label = "saliency sum"
    elif args.metric == "relative_density":
        value_col = "relative_density"
        metric_label = "relative density"
    else:
        value_col = "n_voxels"
        metric_label = "n voxels"

    blue_label, red_label = args.labels
    blue_df = load_group_points(
        args.input_root / blue_label,
        blue_label,
        roi_name,
        value_col,
        args.min_age,
        args.max_age,
    )
    red_df = load_group_points(
        args.input_root / red_label,
        red_label,
        roi_name,
        value_col,
        args.min_age,
        args.max_age,
    )

    if blue_df.empty and red_df.empty:
        raise RuntimeError(f"No valid points found for ROI={roi_name} under {args.input_root}")

    output_png = args.output_png
    if output_png is None:
        range_tag = age_range_tag(args.min_age, args.max_age)
        output_png = args.input_root / (
            f"age_vs_{args.y}_saliency_{args.metric}_{slugify(blue_label)}_{slugify(red_label)}{range_tag}.png"
        )
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    if not blue_df.empty:
        ax.scatter(
            blue_df["age"],
            blue_df["y_value"],
            c="#1f77b4",
            alpha=0.9,
            s=46,
            edgecolors="white",
            linewidths=0.5,
            label=f"{blue_label} (n={len(blue_df)})",
        )
    if not red_df.empty:
        ax.scatter(
            red_df["age"],
            red_df["y_value"],
            c="#d62728",
            alpha=0.9,
            s=46,
            edgecolors="white",
            linewidths=0.5,
            label=f"{red_label} (n={len(red_df)})",
        )

    ax.set_xlabel("Age")
    ax.set_ylabel(f"{roi_label} {metric_label}")
    ax.set_title(f"Age vs {roi_label} {metric_label} ({age_range_title(args.min_age, args.max_age)})")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_png, dpi=args.dpi)
    plt.close(fig)

    print(f"ROI: {roi_name}")
    print(f"Metric: {value_col}")
    print(f"Age filter: min={args.min_age}, max={args.max_age}")
    print(f"{blue_label} points: {len(blue_df)}")
    print(f"{red_label} points: {len(red_df)}")
    print(f"Saved plot: {output_png}")


if __name__ == "__main__":
    main()
