#!/usr/bin/env python3
"""Backfill relative_density for existing ROI saliency density CSV files."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np


def normalize01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(x.min()), float(x.max())
    return (x - mn) / (mx - mn + eps)


def extract_subject_id(csv_path: Path) -> str:
    m = re.search(r"(sub-\d+)", csv_path.name)
    if not m:
        raise ValueError(f"Cannot extract subject id from filename: {csv_path.name}")
    return m.group(1)


def load_brain_ref(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim != 3:
        raise ValueError(f"brain reference must be 3D after squeeze, got {arr.shape}, path={path}")
    return arr


def resolve_t1_path(roi_dir: Path) -> Path:
    cands = [roi_dir / "t1.npy", roi_dir / "t1.nii.gz", roi_dir / "t1.nii"]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"No t1 reference found in {roi_dir}")


def compute_brain_mean_saliency(subject_roi_dir: Path, brain_mask_thr: float) -> tuple[int, float]:
    sal_path = subject_roi_dir / "saliency.npy"
    if not sal_path.exists():
        raise FileNotFoundError(f"Missing saliency file: {sal_path}")
    saliency = np.asarray(np.load(sal_path), dtype=np.float64).squeeze()
    if saliency.ndim != 3:
        raise ValueError(f"saliency must be 3D after squeeze, got {saliency.shape}, path={sal_path}")

    t1_path = resolve_t1_path(subject_roi_dir)
    t1 = load_brain_ref(t1_path)
    if t1.shape != saliency.shape:
        raise ValueError(f"shape mismatch: t1={t1.shape}, saliency={saliency.shape}, dir={subject_roi_dir}")

    brain_mask = normalize01(t1) > brain_mask_thr
    n = int(brain_mask.sum())
    if n == 0:
        raise ValueError(f"brain mask has 0 voxels: {subject_roi_dir}")
    mean_val = float(saliency[brain_mask].mean())
    return n, mean_val


def update_one_csv(
    csv_path: Path,
    subject_roi_dir: Path,
    brain_mask_thr: float,
    dry_run: bool,
    backup_suffix: str,
) -> None:
    n_vox, brain_mean = compute_brain_mean_saliency(subject_roi_dir, brain_mask_thr=brain_mask_thr)

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        if "density" not in reader.fieldnames:
            raise ValueError(f"CSV missing 'density' column: {csv_path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    if "relative_density" not in fieldnames:
        fieldnames.append("relative_density")

    for row in rows:
        density = float(row["density"])
        rel = float("nan") if brain_mean == 0.0 else float(density / brain_mean)
        row["relative_density"] = f"{rel:.12g}"

    print(
        f"[OK] {csv_path} | brain_vox={n_vox} brain_mean={brain_mean:.8e} "
        f"rows={len(rows)} dry_run={dry_run}"
    )

    if dry_run:
        return

    backup_path = csv_path.with_suffix(csv_path.suffix + backup_suffix)
    if backup_suffix:
        csv_path.replace(backup_path)
        out_path = csv_path
    else:
        out_path = csv_path

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--csv_root",
        type=Path,
        default=Path("/home/yren/code/BA_fmri/analysis_saliency_density/bhb_quasiraw_balanced_all/BHB"),
        help="Root directory containing existing *_roi_saliency_density.csv files.",
    )
    ap.add_argument(
        "--roi_root",
        type=Path,
        default=Path("/space_lin1/BHB/BHB_val/val_quasiraw_roi"),
        help="Root directory containing subject ROI folders (sub-XXXX...).",
    )
    ap.add_argument(
        "--brain_mask_thr",
        type=float,
        default=0.05,
        help="Brain-mask threshold used on normalize01(t1).",
    )
    ap.add_argument(
        "--glob",
        type=str,
        default="**/*_roi_saliency_density.csv",
        help="Glob pattern under csv_root.",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Only report planned updates, do not write files.",
    )
    ap.add_argument(
        "--backup_suffix",
        type=str,
        default="",
        help="Optional backup suffix before rewrite. Default empty means overwrite in place.",
    )
    args = ap.parse_args()

    csv_root = args.csv_root.resolve()
    roi_root = args.roi_root.resolve()
    files = sorted(csv_root.glob(args.glob))
    if not files:
        raise FileNotFoundError(f"No CSV files matched under {csv_root} with glob={args.glob}")

    print(f"Found {len(files)} CSV files under {csv_root}")
    cache: dict[str, tuple[int, float]] = {}
    for fp in files:
        subject_id = extract_subject_id(fp)
        subject_roi_dir = roi_root / subject_id
        if subject_id not in cache:
            cache[subject_id] = compute_brain_mean_saliency(
                subject_roi_dir=subject_roi_dir,
                brain_mask_thr=args.brain_mask_thr,
            )
        n_vox, brain_mean = cache[subject_id]

        with fp.open(newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        if "density" not in fieldnames:
            raise ValueError(f"CSV missing density column: {fp}")

        for row in rows:
            density = float(row["density"])
            rel = float("nan") if brain_mean == 0.0 else float(density / brain_mean)
            row["relative_density"] = f"{rel:.12g}"

        out_fieldnames = list(fieldnames)
        if "relative_density" not in out_fieldnames:
            out_fieldnames.append("relative_density")

        print(
            f"[OK] {fp} | subject={subject_id} brain_vox={n_vox} "
            f"brain_mean={brain_mean:.8e} rows={len(rows)} dry_run={args.dry_run}"
        )

        if args.dry_run:
            continue

        if args.backup_suffix:
            backup_path = fp.with_suffix(fp.suffix + args.backup_suffix)
            fp.replace(backup_path)
            write_path = fp
        else:
            write_path = fp

        with write_path.open("w", newline="") as wf:
            writer = csv.DictWriter(wf, fieldnames=out_fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
