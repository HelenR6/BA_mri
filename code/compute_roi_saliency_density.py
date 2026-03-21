#!/usr/bin/env python3
"""Compute ROI saliency density (mean saliency within each mask)."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

INPUT_PREFIXES = ("/space_lin1", "/home/yren/data")
DEFAULT_INPUT_ROOT = Path("/space_lin1/BHB/BHB_val/val_quasiraw_roi")
CODE_ROOT = Path(__file__).resolve().parent
SPLIT_SCRIPT_DEFAULT = CODE_ROOT / "split_val_predictions_by_age_and_resid.py"


def load_saliency(path: Path) -> np.ndarray:
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float64).squeeze()
    if arr.ndim != 3:
        raise ValueError(f"saliency must be 3D after squeeze, got shape={arr.shape}")
    return arr


def load_mask(path: Path, threshold: float) -> np.ndarray:
    data = nib.load(str(path)).get_fdata(dtype=np.float32)
    data = np.asarray(data).squeeze()
    if data.ndim != 3:
        raise ValueError(f"mask must be 3D after squeeze, got shape={data.shape}, path={path}")
    return data > threshold


def load_brain_ref(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        data = np.load(path)
    else:
        data = nib.load(str(path)).get_fdata(dtype=np.float32)
    data = np.asarray(data, dtype=np.float32).squeeze()
    if data.ndim != 3:
        raise ValueError(f"brain reference must be 3D after squeeze, got shape={data.shape}, path={path}")
    return data


def normalize01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(x.min()), float(x.max())
    return (x - mn) / (mx - mn + eps)


def compute_density(saliency: np.ndarray, mask: np.ndarray) -> tuple[int, float, float]:
    if saliency.shape != mask.shape:
        raise ValueError(f"shape mismatch: saliency={saliency.shape}, mask={mask.shape}")
    n_vox = int(mask.sum())
    if n_vox == 0:
        return 0, float("nan"), float("nan")
    vals = saliency[mask]
    return n_vox, float(vals.sum()), float(vals.mean())


def center_box_mask(shape: tuple[int, int, int], frac: float) -> np.ndarray:
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"center_frac must be in (0, 1], got {frac}")
    x, y, z = shape
    cx0, cx1 = int(x * (0.5 - frac / 2)), int(x * (0.5 + frac / 2))
    cy0, cy1 = int(y * (0.5 - frac / 2)), int(y * (0.5 + frac / 2))
    cz0, cz1 = int(z * (0.5 - frac / 2)), int(z * (0.5 + frac / 2))
    m = np.zeros(shape, dtype=bool)
    m[cx0:cx1, cy0:cy1, cz0:cz1] = True
    return m


def infer_age_from_text(text: str) -> float | None:
    m = re.search(r"age-(\d+(?:p\d+)?)", text)
    if not m:
        return None
    return float(m.group(1).replace("p", "."))


def infer_input_dataset(input_path: Path) -> str:
    norm_path = input_path.resolve()
    for prefix in INPUT_PREFIXES:
        pref = Path(prefix).resolve()
        try:
            rel = norm_path.relative_to(pref)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) > 0 and parts[0]:
            return parts[0]
    return "unknown_input_dataset"


def infer_train_dataset_from_saliency_dir(input_dir: Path) -> str | None:
    parts = input_dir.resolve().parts
    for i, p in enumerate(parts):
        if p == "analysis_saliency" and i + 1 < len(parts):
            return parts[i + 1]
    return None


def format_age_tag(age: float | None) -> str:
    if age is None:
        return "age-unknown"
    return f"age-{age:.1f}".replace(".", "p")


def _extract_subject_from_text(text: str) -> str | None:
    token = Path(text).name
    token = re.sub(r"\.nii(\.gz)?$|\.npy$", "", token)
    if "_preproc-quasiraw" in token:
        token = token.split("_preproc-quasiraw", 1)[0]
    m = re.search(r"(sub-[A-Za-z0-9]+)", token)
    if m:
        return m.group(1)
    return None


def extract_subject_id(row: dict[str, str], fallback_text: str) -> str:
    for key in ("subject", "path"):
        val = str(row.get(key, ""))
        sid = _extract_subject_from_text(val)
        if sid:
            return sid
    sid = _extract_subject_from_text(fallback_text)
    if sid:
        return sid
    raise ValueError(f"Cannot extract subject id from row={row}")


def _tag_number(x: float) -> str:
    s = f"{float(x):g}"
    return s.replace("-", "m").replace(".", "p")


def _default_split_prefix(input_csv: Path) -> str:
    stem = input_csv.stem
    if stem.endswith("_predictions_original"):
        return stem[: -len("_predictions_original")]
    if stem.endswith("_predictions"):
        return stem[: -len("_predictions")]
    return stem


def _split_bins_output_path(
    output_dir: Path,
    prefix: str,
    age_min: float,
    age_max: float,
    age_step: float,
    mae_rank: str,
    k_per_bin: int,
) -> Path:
    return output_dir / (
        f"{prefix}_bins_{_tag_number(age_min)}_{_tag_number(age_max)}_"
        f"step{_tag_number(age_step)}_{mae_rank}{int(k_per_bin)}.csv"
    )


def _split_gap_output_paths(
    output_dir: Path,
    prefix: str,
    age_min: float,
    age_max: float,
    gap_threshold: float,
) -> dict[str, Path]:
    age_tag = f"age{_tag_number(age_min)}_{_tag_number(age_max)}"
    thr_tag = _tag_number(gap_threshold)
    return {
        "within": output_dir / f"{prefix}_{age_tag}_gapwithin{thr_tag}.csv",
        "below": output_dir / f"{prefix}_{age_tag}_gapbelow{thr_tag}.csv",
        "above": output_dir / f"{prefix}_{age_tag}_gapabove{thr_tag}.csv",
    }


def ensure_batch_csv_via_split(args: argparse.Namespace) -> Path:
    split_script = Path(args.split_script)
    if not split_script.exists():
        raise FileNotFoundError(f"split_script not found: {split_script}")
    if not args.split_input_csv:
        raise ValueError("split mode requires --split_input_csv")

    input_csv = Path(args.split_input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"split_input_csv not found: {input_csv}")

    if args.age_min is None or args.age_max is None:
        raise ValueError("split mode requires both --age_min and --age_max")

    output_dir = Path(args.split_output_dir) if args.split_output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.split_prefix or _default_split_prefix(input_csv)

    use_gap_mode = (args.gap_threshold is not None) or (args.group is not None)
    if use_gap_mode:
        if args.gap_threshold is None:
            raise ValueError("gap mode requires --gap_threshold")
        target_group = args.group or "within"
        out_map = _split_gap_output_paths(
            output_dir=output_dir,
            prefix=prefix,
            age_min=args.age_min,
            age_max=args.age_max,
            gap_threshold=args.gap_threshold,
        )
        out_csv = out_map[target_group]
        if out_csv.exists():
            print(f"[INFO] using existing batch_csv (gap mode): {out_csv}")
            return out_csv

        cmd = [
            args.python_bin,
            str(split_script),
            "--input_csv", str(input_csv),
            "--age_min", str(float(args.age_min)),
            "--age_max", str(float(args.age_max)),
            "--gap_threshold", str(float(args.gap_threshold)),
            "--group", str(target_group),
            "--output_dir", str(output_dir),
            "--prefix", str(prefix),
        ]
        print(f"[INFO] generating batch_csv via split (gap mode): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return out_csv

    if args.age_step is None:
        raise ValueError("bins mode requires --age_step")
    out_csv = _split_bins_output_path(
        output_dir=output_dir,
        prefix=prefix,
        age_min=args.age_min,
        age_max=args.age_max,
        age_step=args.age_step,
        mae_rank=args.mae_rank,
        k_per_bin=args.k_per_bin,
    )
    if out_csv.exists():
        print(f"[INFO] using existing batch_csv (bins mode): {out_csv}")
        return out_csv

    cmd = [
        args.python_bin,
        str(split_script),
        "--input_csv", str(input_csv),
        "--age_min", str(float(args.age_min)),
        "--age_max", str(float(args.age_max)),
        "--age_step", str(float(args.age_step)),
        "--k_per_bin", str(int(args.k_per_bin)),
        "--mae_rank", str(args.mae_rank),
        "--output_dir", str(output_dir),
        "--prefix", str(prefix),
    ]
    print(f"[INFO] generating batch_csv via split (bins mode): {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return out_csv


def resolve_subject_paths(input_dir: Path, args: argparse.Namespace) -> dict[str, Path]:
    if args.brain_ref is not None:
        brain_ref_path = args.brain_ref
    elif (input_dir / "t1.npy").exists():
        brain_ref_path = input_dir / "t1.npy"
    elif (input_dir / "t1.nii.gz").exists():
        brain_ref_path = input_dir / "t1.nii.gz"
    elif (input_dir / "t1.nii").exists():
        brain_ref_path = input_dir / "t1.nii"
    else:
        brain_ref_path = input_dir / "t1.npy"

    return {
        "saliency": args.saliency or input_dir / "saliency.npy",
        "brain_ref": brain_ref_path,
        "gm": args.gm_mask or input_dir / "gm_mask.nii.gz",
        "wm": args.wm_mask or input_dir / "wm_mask.nii.gz",
        "csf": args.csf_mask or input_dir / "csf_mask.nii.gz",
        "deep_wm": args.deep_wm_mask or input_dir / "deep_wm_mask.nii.gz",
        "ventricle": args.ventricle_mask or input_dir / "ventricle_mask.nii.gz",
        "periventricular": args.periventricular_mask or input_dir / "periventricular_shell_k3.nii.gz",
        "periventricular_plus_ventricle": (
            args.periventricular_plus_ventricle_mask
            or input_dir / "periventricular_plus_ventricle_mask.nii.gz"
        ),
    }


def compute_one_subject(
    input_dir: Path,
    age: float | None,
    pred_age: float | None,
    subject_id: str,
    out_dir: Path,
    args: argparse.Namespace,
) -> Path:
    paths = resolve_subject_paths(input_dir, args)
    missing = [f"{k}: {v}" for k, v in paths.items() if not Path(v).exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    saliency = load_saliency(paths["saliency"])
    center_label = f"center_box{int(round(args.center_frac * 100))}"
    center_mask = center_box_mask(saliency.shape, frac=args.center_frac)

    # Match guided_backprop_norm.py logic:
    # brain_mask = normalize01(vol_DHW) > 0.05
    brain_ref = load_brain_ref(paths["brain_ref"])
    if brain_ref.shape != saliency.shape:
        raise ValueError(
            f"shape mismatch: saliency={saliency.shape}, brain_ref={brain_ref.shape}, path={paths['brain_ref']}"
        )
    brain_mask = normalize01(brain_ref) > float(args.brain_mask_thr)
    brain_n_voxels = int(brain_mask.sum())
    if brain_n_voxels == 0:
        raise ValueError("Whole-brain mask has 0 voxels; cannot compute relative_density.")
    brain_mean_saliency = float(saliency[brain_mask].mean())

    gm_mask = load_mask(paths["gm"], args.mask_threshold)
    wm_mask = load_mask(paths["wm"], args.mask_threshold)
    csf_mask = load_mask(paths["csf"], args.mask_threshold)
    masks = {
        "GM": gm_mask,
        "WM": wm_mask,
        "CSF": csf_mask,
        center_label: center_mask,
        "deep_wm": load_mask(paths["deep_wm"], args.mask_threshold),
        "ventricle": load_mask(paths["ventricle"], args.mask_threshold),
        "periventricular": load_mask(paths["periventricular"], args.mask_threshold),
        "peri_vent": load_mask(
            paths["periventricular_plus_ventricle"], args.mask_threshold
        ),
    }

    resid_year = (pred_age - age) if (pred_age is not None and age is not None) else None

    rows = []
    for roi, m in masks.items():
        n_vox, sal_sum, density = compute_density(saliency, m)
        relative_density = float("nan") if brain_mean_saliency == 0 else float(density / brain_mean_saliency)
        rows.append(
            {
                "subject_id": subject_id,
                "age": age,
                "pred_age": pred_age,
                "resid_year": resid_year,
                "roi": roi,
                "n_voxels": n_vox,
                "saliency_sum": sal_sum,
                "density": density,
                "relative_density": relative_density,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{format_age_tag(age)}_{subject_id}_roi_saliency_density.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "subject_id",
                "age",
                "pred_age",
                "resid_year",
                "roi",
                "n_voxels",
                "saliency_sum",
                "density",
                "relative_density",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Input directory: {input_dir}")
    print(f"Subject: {subject_id} | True age: {age} | Pred age: {pred_age} | Resid year: {resid_year}")
    print(f"Saliency file: {paths['saliency'].resolve()}")
    print(
        f"Whole-brain voxels (normalize01(t1)>{args.brain_mask_thr}): {brain_n_voxels} | "
        f"whole-brain mean saliency: {brain_mean_saliency:.8e} | brain_ref: {paths['brain_ref'].resolve()}"
    )
    print("ROI saliency density (mean saliency per voxel):")
    for r in rows:
        print(
            f"  {r['roi']:<15} n_voxels={r['n_voxels']:<8d} "
            f"saliency_sum={r['saliency_sum']:.8f} density={r['density']:.8f} "
            f"relative_density={r['relative_density']:.6f}"
        )
    print(f"Saved CSV: {out_csv}")
    return out_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--input_dir", type=Path, help="Single subject ROI directory.")
    mode.add_argument(
        "--subjects_csv",
        "--batch_csv",
        dest="subjects_csv",
        type=Path,
        help="Batch CSV with columns including y_true_year and path/subject.",
    )

    parser.add_argument(
        "--input_root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="When --subjects_csv is used, build each subject input dir as input_root/sub-XXXXXXX.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("analysis_saliency_density"),
        help="Output root directory. CSV is written under output_dir/train_dataset/input_dataset.",
    )
    parser.add_argument(
        "--train_dataset",
        type=str,
        default=None,
        help="Train dataset key for output hierarchy. If omitted, try infer from input_dir.",
    )
    parser.add_argument(
        "--mask_threshold",
        type=float,
        default=0.5,
        help="Threshold for mask binarization (applies to all masks).",
    )
    parser.add_argument(
        "--center_frac",
        type=float,
        default=0.4,
        help="Central box edge fraction of the full image (0-1], e.g. 0.4 means center 40%% box.",
    )
    parser.add_argument(
        "--brain_mask_thr",
        type=float,
        default=0.05,
        help="Brain mask threshold used on normalize01(t1), aligned with guided_backprop_norm.py.",
    )
    parser.add_argument("--saliency", type=Path, default=None, help="Override saliency file path.")
    parser.add_argument("--brain_ref", type=Path, default=None, help="Override brain reference volume (t1.npy/t1.nii.gz).")
    parser.add_argument("--gm_mask", type=Path, default=None, help="Override GM mask path.")
    parser.add_argument("--wm_mask", type=Path, default=None, help="Override WM mask path.")
    parser.add_argument("--csf_mask", type=Path, default=None, help="Override CSF mask path.")
    parser.add_argument("--deep_wm_mask", type=Path, default=None, help="Override deep WM mask path.")
    parser.add_argument("--ventricle_mask", type=Path, default=None, help="Override ventricle mask path.")
    parser.add_argument("--periventricular_mask", type=Path, default=None, help="Override periventricular mask path.")
    parser.add_argument(
        "--periventricular_plus_ventricle_mask",
        type=Path,
        default=None,
        help="Override periventricular+ventricle mask path.",
    )
    parser.add_argument(
        "--age",
        type=float,
        default=None,
        help="Single-subject age override for --input_dir mode.",
    )
    parser.add_argument(
        "--pred_age",
        type=float,
        default=None,
        help="Single-subject predicted age override for --input_dir mode.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only check CSV parsing and planned input/output paths; do not compute densities.",
    )

    # Optional split->batch_csv generation (same pattern as make_roi_from_npy.py)
    parser.add_argument(
        "--split_input_csv",
        type=Path,
        default=None,
        help="If set (and no --subjects_csv), call split_val_predictions_by_age_and_resid.py to prepare batch CSV.",
    )
    parser.add_argument(
        "--split_script",
        type=Path,
        default=SPLIT_SCRIPT_DEFAULT,
        help="Path to split_val_predictions_by_age_and_resid.py.",
    )
    parser.add_argument(
        "--split_output_dir",
        type=Path,
        default=None,
        help="Where split-generated CSV is saved. Default: split_input_csv parent.",
    )
    parser.add_argument(
        "--split_prefix",
        type=str,
        default=None,
        help="Optional output filename prefix for split-generated CSV.",
    )
    parser.add_argument(
        "--python_bin",
        type=str,
        default=sys.executable,
        help="Python executable used to call split script.",
    )
    parser.add_argument("--age_min", type=float, default=None, help="Split param: minimum age.")
    parser.add_argument("--age_max", type=float, default=None, help="Split param: maximum age.")
    parser.add_argument("--age_step", type=float, default=None, help="Split bins mode param.")
    parser.add_argument("--k_per_bin", type=int, default=3, help="Split bins mode param.")
    parser.add_argument("--mae_rank", type=str, default="top", choices=["top", "bottom"], help="Split bins mode param.")
    parser.add_argument("--gap_threshold", type=float, default=None, help="Split gap mode param.")
    parser.add_argument(
        "--group",
        type=str,
        choices=["within", "below", "above"],
        default=None,
        help="Split gap mode optional group selector.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.input_dir is not None:
        input_dir = args.input_dir.resolve()
        if not input_dir.exists():
            raise FileNotFoundError(f"input_dir does not exist: {input_dir}")
        subject_id = extract_subject_id({}, input_dir.name)
        age = args.age if args.age is not None else infer_age_from_text(str(input_dir))
        pred_age = args.pred_age

        input_dataset = infer_input_dataset(input_dir)
        train_dataset = (
            args.train_dataset
            or infer_train_dataset_from_saliency_dir(input_dir)
            or "unknown_train_dataset"
        )
        out_dir = args.output_dir.resolve() / train_dataset / input_dataset
        print(f"Output hierarchy: train_dataset={train_dataset}, input_dataset={input_dataset}")
        compute_one_subject(
            input_dir=input_dir,
            age=age,
            pred_age=pred_age,
            subject_id=subject_id,
            out_dir=out_dir,
            args=args,
        )
        return

    subjects_csv: Path | None = None
    if args.subjects_csv is not None:
        subjects_csv = args.subjects_csv.resolve()
        if args.split_input_csv is not None:
            print("[INFO] both --subjects_csv and --split_input_csv provided; using --subjects_csv directly.")
    elif args.split_input_csv is not None:
        subjects_csv = ensure_batch_csv_via_split(args).resolve()
    else:
        raise ValueError(
            "Please provide either --input_dir, or --subjects_csv/--batch_csv, "
            "or split params via --split_input_csv (+ age params)."
        )

    assert subjects_csv is not None
    if not subjects_csv.exists():
        raise FileNotFoundError(f"subjects_csv does not exist: {subjects_csv}")

    input_dataset = infer_input_dataset(args.input_root.resolve())
    train_dataset = args.train_dataset or "unknown_train_dataset"
    run_tag = subjects_csv.stem.rsplit("_", 1)[-1]
    out_dir = args.output_dir.resolve() / train_dataset / input_dataset / run_tag
    print(f"Output hierarchy: train_dataset={train_dataset}, input_dataset={input_dataset}")
    print(f"Run tag folder: {run_tag}")
    print(f"CSV mode: {subjects_csv}")
    print(f"Input root: {args.input_root.resolve()}")
    print(f"dry_run: {args.dry_run}")

    with subjects_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"y_true_year", "y_pred_year"}
        if not required_cols.issubset(reader.fieldnames or []):
            raise ValueError(f"{subjects_csv} missing required columns: {required_cols}")

        for i, row in enumerate(reader, start=1):
            subject_id = extract_subject_id(row, str(row))
            age = float(row["y_true_year"])
            pred_age = float(row["y_pred_year"])
            resid_year = pred_age - age
            input_dir = args.input_root.resolve() / subject_id
            out_csv = out_dir / f"{format_age_tag(age)}_{subject_id}_roi_saliency_density.csv"

            if args.dry_run:
                print(
                    f"[DRY-RUN {i}] subject={subject_id} true_age={age} pred_age={pred_age} resid_year={resid_year} "
                    f"input_dir={input_dir} out_csv={out_csv}"
                )
                continue

            compute_one_subject(
                input_dir=input_dir,
                age=age,
                pred_age=pred_age,
                subject_id=subject_id,
                out_dir=out_dir,
                args=args,
            )


if __name__ == "__main__":
    main()
