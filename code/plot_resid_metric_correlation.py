#!/usr/bin/env python3
"""Correlate residual year with saliency metric and plot scatter + regression line."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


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
    "saliency": ("density", "saliency density"),
    "density": ("density", "saliency density"),
    "sum": ("saliency_sum", "saliency sum"),
    "nvoxels": ("n_voxels", "n voxels"),
    "relative_density": ("relative_density", "relative density"),
}

RESID_CANDIDATES = ("resid_year", "residual_year", "residual", "resid")


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())


def roi_display_label(roi_name: str) -> str:
    if roi_name == "ventricle":
        return "ventricular"
    if roi_name == "peri_vent":
        return "periventricular_plus_ventricle"
    return roi_name


def parse_subject_id(row: pd.Series, csv_name: str) -> str:
    sid = row.get("subject_id", "")
    if pd.notna(sid) and str(sid).strip():
        return str(sid)
    match = re.search(r"(sub-[A-Za-z0-9]+)", csv_name)
    return match.group(1) if match else "unknown_subject"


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


def extract_resid_year(row: pd.Series) -> float | None:
    for col in RESID_CANDIDATES:
        if col in row.index:
            v = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(v):
                return float(v)

    age = pd.to_numeric(row.get("age"), errors="coerce")
    pred_age = pd.to_numeric(row.get("pred_age"), errors="coerce")
    if pd.notna(age) and pd.notna(pred_age):
        return float(pred_age - age)
    return None


def load_points(
    group_dir: Path,
    group_label: str,
    roi_name: str,
    value_col: str,
    min_age: float | None,
    max_age: float | None,
) -> pd.DataFrame:
    if not group_dir.exists():
        raise FileNotFoundError(f"group directory does not exist: {group_dir}")

    rows: list[dict[str, object]] = []
    for csv_path in sorted(group_dir.glob("*_roi_saliency_density.csv")):
        df = pd.read_csv(csv_path)
        required = {"roi", value_col}
        if not required.issubset(df.columns):
            raise ValueError(f"{csv_path} missing required columns: {required - set(df.columns)}")

        picked = df[df["roi"].astype(str).str.lower() == roi_name.lower()]
        if picked.empty:
            continue
        row = picked.iloc[0]
        age = infer_age(row, csv_path)
        if age is None:
            continue
        if not age_in_range(age, min_age, max_age):
            continue

        resid_year = extract_resid_year(row)
        y_val = pd.to_numeric(row[value_col], errors="coerce")
        if resid_year is None or pd.isna(y_val):
            continue

        rows.append(
            {
                "subject_id": parse_subject_id(row, csv_path.name),
                "group": group_label,
                "resid_year": float(resid_year),
                "metric_value": float(y_val),
            }
        )

    return pd.DataFrame(rows)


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
        nargs="+",
        default=["top3", "bottom3"],
        help="One or more label subfolders under input_root.",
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
        default="saliency",
        help="Metric on y-axis.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Figure dpi.")
    parser.add_argument("--min_age", type=float, default=None, help="Optional minimum age (inclusive).")
    parser.add_argument("--max_age", type=float, default=None, help="Optional maximum age (inclusive).")
    parser.add_argument("--output_png", type=Path, default=None, help="Output scatter png path.")
    parser.add_argument("--stats_json", type=Path, default=None, help="Output stats json path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    roi_name = ROI_MAP[args.y]
    roi_label = roi_display_label(roi_name)
    metric_col, metric_label = METRIC_MAP[args.metric]

    all_parts: list[pd.DataFrame] = []
    for label in args.labels:
        part = load_points(args.input_root / label, label, roi_name, metric_col, args.min_age, args.max_age)
        if part.empty:
            print(f"[WARN] no valid points for label={label}")
            continue
        all_parts.append(part)

    if not all_parts:
        raise RuntimeError("No valid points found for requested settings.")

    data = pd.concat(all_parts, ignore_index=True)

    x = data["resid_year"].to_numpy(dtype=np.float64)
    y = data["metric_value"].to_numpy(dtype=np.float64)
    if x.size < 2:
        raise RuntimeError("Need at least 2 points for correlation.")

    pear_r, pear_p = pearsonr(x, y)
    spear_rho, spear_p = spearmanr(x, y)

    output_png = args.output_png
    if output_png is None:
        labels_slug = "_".join(slugify(x) for x in args.labels)
        range_tag = age_range_tag(args.min_age, args.max_age)
        output_png = args.input_root / f"corr_resid_{args.y}_{args.metric}_{labels_slug}{range_tag}.png"
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    cmap = plt.get_cmap("tab10")
    groups = list(dict.fromkeys(data["group"].tolist()))
    for i, grp in enumerate(groups):
        d = data[data["group"] == grp]
        ax.scatter(
            d["resid_year"],
            d["metric_value"],
            label=f"{grp} (n={len(d)})",
            s=42,
            alpha=0.85,
            color=cmap(i % 10),
            edgecolors="white",
            linewidths=0.45,
        )

    if np.unique(x).size >= 2:
        slope, intercept = np.polyfit(x, y, deg=1)
        xline = np.linspace(np.min(x), np.max(x), 100)
        yline = slope * xline + intercept
        ax.plot(xline, yline, color="#111111", linewidth=1.5, label="linear fit")
    else:
        slope, intercept = float("nan"), float("nan")

    ax.set_xlabel("Residual year")
    ax.set_ylabel(f"{roi_label} {metric_label}")
    ax.set_title(
        f"Residual year vs {roi_label} {metric_label} ({age_range_title(args.min_age, args.max_age)})\n"
        f"Pearson r={pear_r:.4f}, p={pear_p:.4g}"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_png, dpi=args.dpi)
    plt.close(fig)

    stats = {
        "roi": roi_name,
        "metric_column": metric_col,
        "metric_label": metric_label,
        "labels": groups,
        "n_total": int(len(data)),
        "n_by_label": {g: int((data["group"] == g).sum()) for g in groups},
        "pearson_r": float(pear_r),
        "pearson_p": float(pear_p),
        "spearman_rho": float(spear_rho),
        "spearman_p": float(spear_p),
        "fit_slope": float(slope),
        "fit_intercept": float(intercept),
        "output_png": str(output_png),
    }

    stats_json = args.stats_json
    if stats_json is None:
        labels_slug = "_".join(slugify(x) for x in args.labels)
        range_tag = age_range_tag(args.min_age, args.max_age)
        stats_json = args.input_root / f"corr_resid_{args.y}_{args.metric}_{labels_slug}{range_tag}.json"
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"ROI: {roi_name}")
    print(f"Metric: {metric_col}")
    print(f"Age filter: min={args.min_age}, max={args.max_age}")
    for g in groups:
        d = data[data['group'] == g]
        print(f"{g}: n={len(d)}")
    print(f"Pearson r={pear_r:.6g}, p={pear_p:.6g}")
    print(f"Spearman rho={spear_rho:.6g}, p={spear_p:.6g}")
    print(f"Saved scatter: {output_png}")
    print(f"Saved stats: {stats_json}")


if __name__ == "__main__":
    main()
