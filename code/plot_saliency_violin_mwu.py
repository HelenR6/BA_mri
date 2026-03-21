#!/usr/bin/env python3
"""Plot violin distributions for label groups, with optional Mann-Whitney U test."""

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


def roi_display_label(roi_name: str) -> str:
    if roi_name == "ventricle":
        return "ventricular"
    if roi_name == "peri_vent":
        return "periventricular_plus_ventricle"
    return roi_name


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
        nargs="+",
        default=["top3", "bottom3"],
        help="One or more subfolder labels under input_root.",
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
        help="Y-axis metric.",
    )
    parser.add_argument(
        "--show_points",
        action="store_true",
        help="Overlay jittered points on top of violins.",
    )
    parser.add_argument(
        "--alternative",
        type=str,
        choices=["two-sided", "less", "greater"],
        default="two-sided",
        help="Alternative hypothesis for Mann-Whitney U (used only when exactly 2 labels).",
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
        help="Optional JSON file to save summary and test statistics.",
    )
    parser.add_argument("--min_age", type=float, default=None, help="Optional minimum age (inclusive).")
    parser.add_argument("--max_age", type=float, default=None, help="Optional maximum age (inclusive).")
    parser.add_argument("--dpi", type=int, default=180, help="Figure dpi.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if len(args.labels) < 1:
        raise ValueError("Need at least one label in --labels.")

    roi_name = ROI_MAP[args.y]
    roi_label = roi_display_label(roi_name)
    value_col, metric_label = METRIC_MAP[args.metric]

    label_to_values: dict[str, np.ndarray] = {}
    for label in args.labels:
        vals = load_group_values(args.input_root / label, roi_name, value_col, args.min_age, args.max_age)
        if vals.size == 0:
            print(f"[WARN] no valid values for label={label} under {args.input_root / label}")
        label_to_values[label] = vals

    # Keep only non-empty labels for plotting.
    plot_labels = [k for k, v in label_to_values.items() if v.size > 0]
    if not plot_labels:
        raise RuntimeError(f"No valid values found for ROI={roi_name}, metric={value_col}")

    plot_values = [label_to_values[label] for label in plot_labels]
    positions = np.arange(1, len(plot_labels) + 1)

    output_png = args.output_png
    if output_png is None:
        labels_slug = "_".join(slugify(x) for x in plot_labels)
        range_tag = age_range_tag(args.min_age, args.max_age)
        output_png = args.input_root / f"violin_{args.y}_saliency_{args.metric}_{labels_slug}{range_tag}.png"
    output_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(plot_labels) + 4.0), 5.8))
    violin = ax.violinplot(
        plot_values,
        positions=positions,
        widths=0.85,
        showmeans=False,
        showmedians=True,
        showextrema=True,
    )

    cmap = plt.get_cmap("tab10")
    for i, body in enumerate(violin["bodies"]):
        color = cmap(i % 10)
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.35)

    for key in ("cmedians", "cbars", "cmins", "cmaxes"):
        if key in violin:
            violin[key].set_color("#333333")
            violin[key].set_linewidth(1.0)

    if args.show_points:
        rng = np.random.default_rng(12345)
        for i, vals in enumerate(plot_values, start=1):
            jitter = rng.uniform(-0.09, 0.09, size=vals.size)
            ax.scatter(
                np.full(vals.size, i, dtype=float) + jitter,
                vals,
                s=20,
                alpha=0.75,
                color=cmap((i - 1) % 10),
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{label}\n(n={label_to_values[label].size})" for label in plot_labels])
    ax.set_ylabel(f"{roi_label} {metric_label}")
    ax.set_title(f"Violin: {roi_label} {metric_label}\n({age_range_title(args.min_age, args.max_age)})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    stats: dict[str, object] = {
        "roi": roi_name,
        "metric_column": value_col,
        "metric_label": metric_label,
        "labels": plot_labels,
        "n": {label: int(label_to_values[label].size) for label in plot_labels},
        "mean": {label: float(np.mean(label_to_values[label])) for label in plot_labels},
        "median": {label: float(np.median(label_to_values[label])) for label in plot_labels},
        "output_png": str(output_png),
    }

    if len(plot_labels) == 2:
        a, b = plot_labels
        u_stat, p_value = mannwhitneyu(
            label_to_values[a],
            label_to_values[b],
            alternative=args.alternative,
            method="auto",
        )
        cohens_d = compute_cohens_d(label_to_values[a], label_to_values[b])
        stats["mannwhitney_u"] = float(u_stat)
        stats["p_value"] = float(p_value)
        stats["cohens_d"] = float(cohens_d)
        stats["cohens_d_order"] = [a, b]
        stats["alternative"] = args.alternative
        ax.text(
            0.02,
            0.98,
            f"Mann-Whitney U={u_stat:.3f}, p={p_value:.6g}\nCohen's d={cohens_d:.4f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )

    fig.tight_layout()
    fig.savefig(output_png, dpi=args.dpi)
    plt.close(fig)

    stats_json = args.stats_json
    if stats_json is None:
        labels_slug = "_".join(slugify(x) for x in plot_labels)
        range_tag = age_range_tag(args.min_age, args.max_age)
        stats_json = args.input_root / f"violin_{args.y}_saliency_{args.metric}_{labels_slug}{range_tag}_stats.json"
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"ROI: {roi_name}")
    print(f"Metric: {value_col}")
    print(f"Age filter: min={args.min_age}, max={args.max_age}")
    for label in plot_labels:
        vals = label_to_values[label]
        print(f"{label}: n={vals.size}, mean={np.mean(vals):.6g}, median={np.median(vals):.6g}")
    if "p_value" in stats:
        print(f"Mann-Whitney U: {stats['mannwhitney_u']:.6g}")
        print(f"p-value ({stats['alternative']}): {stats['p_value']:.6g}")
        print(f"Cohen's d ({plot_labels[0]} - {plot_labels[1]}): {stats['cohens_d']:.6g}")
    print(f"Saved violin plot: {output_png}")
    print(f"Saved stats json: {stats_json}")


if __name__ == "__main__":
    main()
