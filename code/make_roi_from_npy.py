#!/usr/bin/env python3
"""
Pipeline:
T1.npy -> t1.nii.gz -> FSL FAST -> ventricle mask + periventricular shell + GM/WM/deep-WM masks
+ CSF/GM/WM probability maps + save QC overlay png (sag/cor/axi) in the same run.

Requirements:
- FSL: fast, fslmaths available in PATH (source FSL env)
- Python: numpy, nibabel, scipy, matplotlib

Usage:
  # Single subject
  python make_roi_from_npy.py \
    --t1_npy /path/sub-xxx_T1w.npy \
    --out_dir /path/out/sub-xxx \
    --csf_thr 0.7 --center_frac 0.35 --shell_k 3 --gm_thr 0.5 \
    --qc_png /path/out/sub-xxx/qc.png

  # Batch from CSV path column
  python make_roi_from_npy.py \
    --batch_csv /path/to/list.csv \
    --csv_path_col path \
    --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi \
    --num_workers 8 \
    --batch_qc_name qc.png

  # Batch via split parameters (auto-generate CSV if missing)
  python make_roi_from_npy.py \
    --split_input_csv /path/to/val_predictions.csv \
    --age_min 20 --age_max 70 --age_step 10 --mae_rank top --k_per_bin 3 \
    --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import label, binary_dilation


CODE_ROOT = Path(__file__).resolve().parent
SPLIT_SCRIPT_DEFAULT = str(CODE_ROOT / "split_val_predictions_by_age_and_resid.py")


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True)


def check_bin(bin_name: str) -> None:
    # use bash -lc so it respects sourced environments
    ok = subprocess.call(["bash", "-lc", f"command -v {bin_name} >/dev/null 2>&1"])
    if ok != 0:
        raise SystemExit(
            f"Cannot find '{bin_name}'. Make sure FSL is installed and sourced, e.g.\n"
            f"  source $FSLDIR/etc/fslconf/fsl.sh\n"
        )


def largest_cc(mask: np.ndarray) -> np.ndarray:
    lab, n = label(mask)
    if n == 0:
        return mask
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == counts.argmax()


def topk_cc(mask: np.ndarray, k: int, min_size: int) -> np.ndarray:
    """Keep up to k largest connected components, ignoring tiny fragments."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if min_size < 1:
        raise ValueError("min_size must be >= 1")

    lab, n = label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)

    counts = np.bincount(lab.ravel())
    counts[0] = 0
    order = np.argsort(counts)[::-1]

    keep = np.zeros_like(mask, dtype=bool)
    kept = 0
    for comp_id in order:
        if comp_id == 0:
            continue
        comp_size = int(counts[comp_id])
        if comp_size < min_size:
            break
        keep |= (lab == comp_id)
        kept += 1
        if kept >= k:
            break

    # Fallback: if all components are smaller than min_size, keep the largest one.
    if not keep.any():
        best = int(order[0])
        if best != 0:
            keep = (lab == best)
    return keep


def center_box_mask(shape: tuple[int, int, int], frac: float) -> np.ndarray:
    x, y, z = shape
    cx0, cx1 = int(x * (0.5 - frac / 2)), int(x * (0.5 + frac / 2))
    cy0, cy1 = int(y * (0.5 - frac / 2)), int(y * (0.5 + frac / 2))
    cz0, cz1 = int(z * (0.5 - frac / 2)), int(z * (0.5 + frac / 2))
    m = np.zeros(shape, dtype=bool)
    m[cx0:cx1, cy0:cy1, cz0:cz1] = True
    return m


def robust_vmin_vmax(vol: np.ndarray, brain_mask: np.ndarray | None = None, p_low=1, p_high=99):
    if brain_mask is None:
        vals = vol[np.isfinite(vol)]
    else:
        vals = vol[(brain_mask > 0) & np.isfinite(vol)]
    if vals.size == 0:
        return float(np.nanmin(vol)), float(np.nanmax(vol))
    vmin = float(np.percentile(vals, p_low))
    vmax = float(np.percentile(vals, p_high))
    if vmin == vmax:
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
    return vmin, vmax


def pick_slices(shape, axial=None, coronal=None, sagittal=None):
    X, Y, Z = shape
    if sagittal is None:
        sagittal = X // 2
    if coronal is None:
        coronal = Y // 2
    if axial is None:
        axial = Z // 2
    return sagittal, coronal, axial


def save_qc_png(
    t1: np.ndarray,
    vent: np.ndarray,
    shell: np.ndarray,
    gm: np.ndarray | None,
    out_png: Path,
    sagittal: int | None = None,
    coronal: int | None = None,
    axial: int | None = None,
    dpi: int = 180,
) -> None:
    if vent.shape != t1.shape or shell.shape != t1.shape or (gm is not None and gm.shape != t1.shape):
        raise ValueError(f"Shape mismatch for QC: T1 {t1.shape}, vent {vent.shape}, shell {shell.shape}, gm {None if gm is None else gm.shape}")

    brain_mask = (t1 != 0).astype(np.uint8)
    vmin, vmax = robust_vmin_vmax(t1, brain_mask=brain_mask)

    sx, sy, sz = pick_slices(t1.shape, axial=axial, coronal=coronal, sagittal=sagittal)

    # Prepare views (transpose + origin lower for nice display)
    t1_sag, vent_sag, shell_sag = t1[sx, :, :].T, vent[sx, :, :].T, shell[sx, :, :].T
    t1_cor, vent_cor, shell_cor = t1[:, sy, :].T, vent[:, sy, :].T, shell[:, sy, :].T
    t1_axi, vent_axi, shell_axi = t1[:, :, sz].T, vent[:, :, sz].T, shell[:, :, sz].T

    gm_sag = gm[sx, :, :].T if gm is not None else None
    gm_cor = gm[:, sy, :].T if gm is not None else None
    gm_axi = gm[:, :, sz].T if gm is not None else None

    fig = plt.figure(figsize=(12, 4))

    def draw_panel(idx, base, vent_m, shell_m, gm_m, title):
        ax = fig.add_subplot(1, 3, idx)
        ax.imshow(base, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
        # shell dashed, vent solid, gm dotted
        ax.contour(shell_m, levels=[0.5], linewidths=0.8, linestyles="--")
        ax.contour(vent_m, levels=[0.5], linewidths=1.0)
        if gm_m is not None:
            ax.contour(gm_m, levels=[0.5], linewidths=0.6, linestyles=":")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    draw_panel(1, t1_sag, vent_sag, shell_sag, gm_sag, f"Sagittal (x={sx})")
    draw_panel(2, t1_cor, vent_cor, shell_cor, gm_cor, f"Coronal (y={sy})")
    draw_panel(3, t1_axi, vent_axi, shell_axi, gm_axi, f"Axial (z={sz})")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved QC PNG: {out_png}")


def infer_subject_id(t1_npy: Path) -> str:
    m = re.search(r"(sub-[A-Za-z0-9]+)", t1_npy.name)
    if m:
        return m.group(1)
    stem = t1_npy.name
    if stem.endswith(".npy"):
        stem = stem[:-4]
    return stem.split("_preproc")[0]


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


def process_subject(t1_npy: Path, out_dir: Path, args: argparse.Namespace, qc_png: Path | None = None) -> None:
    if not t1_npy.exists():
        raise FileNotFoundError(f"T1 npy not found: {t1_npy}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load npy and save npy + nifti
    t1 = np.load(str(t1_npy))
    t1 = np.squeeze(t1)
    if t1.ndim != 3:
        raise ValueError(f"Expected 3D T1 after squeeze, got {t1.shape}")

    t1_npy_out = out_dir / "t1.npy"
    np.save(str(t1_npy_out), t1.astype(np.float32))

    affine = np.eye(4, dtype=np.float32)
    t1_nii = out_dir / "t1.nii.gz"
    nib.save(nib.Nifti1Image(t1.astype(np.float32), affine), str(t1_nii))
    print(f"Saved T1 files:\n  {t1_npy_out}\n  {t1_nii}")

    # 2) FAST segmentation
    prefix = out_dir / "fast"
    run(["fast", "-t", "1", "-n", "3", "-H", "0.1", "-I", "4", "-l", "20.0", "-o", str(prefix), str(t1_nii)])

    csf_pve = out_dir / "fast_pve_0.nii.gz"
    gm_pve = out_dir / "fast_pve_1.nii.gz"
    wm_pve = out_dir / "fast_pve_2.nii.gz"

    # 3) Keep FAST first-level probability maps with stable names.
    csf_prob_nii = out_dir / "csf_prob.nii.gz"
    gm_prob_nii = out_dir / "gm_prob.nii.gz"
    wm_prob_nii = out_dir / "wm_prob.nii.gz"
    run(["fslmaths", str(csf_pve), "-mul", "1", str(csf_prob_nii)])
    run(["fslmaths", str(gm_pve), "-mul", "1", str(gm_prob_nii)])
    run(["fslmaths", str(wm_pve), "-mul", "1", str(wm_prob_nii)])

    # 4) Tissue masks from FAST probability maps (first-level information).
    csf_mask_nii = out_dir / "csf_mask.nii.gz"
    run(["fslmaths", str(csf_pve), "-thr", str(args.csf_mask_thr), "-bin", str(csf_mask_nii)])

    # GM mask (proxy for cortex/GM)
    gm_mask_nii = out_dir / "gm_mask.nii.gz"
    run(["fslmaths", str(gm_pve), "-thr", str(args.gm_thr), "-bin", str(gm_mask_nii)])

    # WM mask
    wm_mask_nii = out_dir / "wm_mask.nii.gz"
    run(["fslmaths", str(wm_pve), "-thr", str(args.wm_thr), "-bin", str(wm_mask_nii)])

    # 5) Ventricle mask from CSF probability map (center + top-k CC, with fallback thresholds)
    csf_img = nib.load(str(csf_prob_nii))
    csf = csf_img.get_fdata().astype(np.float32)

    brain = (t1 != 0)
    center = center_box_mask(csf.shape, frac=args.center_frac)
    thresholds = [args.csf_thr] + [t for t in (0.6, 0.5, 0.4, 0.3) if t < args.csf_thr]
    cand = np.zeros_like(csf, dtype=bool)
    thr_used = args.csf_thr
    for thr in thresholds:
        cand_try = (csf >= thr) & brain & center
        if int(cand_try.sum()) >= args.vent_min_vox:
            cand = cand_try
            thr_used = thr
            break
    else:
        # Last-resort fallback: relax center constraint at lowest fallback threshold.
        thr_used = thresholds[-1]
        cand = (csf >= thr_used) & brain

    vent = topk_cc(cand, k=args.vent_topk, min_size=args.vent_min_cc_size)
    cand_n = int(cand.sum())
    vent_n = int(vent.sum())
    print(
        "[vent] "
        f"thr_req={args.csf_thr:.2f}, thr_used={thr_used:.2f}, "
        f"cand_vox={cand_n}, vent_vox={vent_n}, topk={args.vent_topk}, min_cc={args.vent_min_cc_size}"
    )
    if vent_n == 0:
        print("[vent][warn] Empty ventricle mask after CC selection.")

    vent_nii = out_dir / "ventricle_mask.nii.gz"
    nib.save(nib.Nifti1Image(vent.astype(np.uint8), csf_img.affine), str(vent_nii))

    # 6) Periventricular shell
    shell = binary_dilation(vent, iterations=args.shell_k) & (~vent) & brain
    shell_nii = out_dir / f"periventricular_shell_k{args.shell_k}.nii.gz"
    nib.save(nib.Nifti1Image(shell.astype(np.uint8), affine), str(shell_nii))

    # 7) Periventricular + ventricle mask
    peri_plus_vent = shell | vent
    peri_plus_vent_nii = out_dir / "periventricular_plus_ventricle_mask.nii.gz"
    nib.save(nib.Nifti1Image(peri_plus_vent.astype(np.uint8), affine), str(peri_plus_vent_nii))

    # 8) Deep WM mask = WM AND NOT periventricular shell
    wm = (nib.load(str(wm_mask_nii)).get_fdata() > 0.5)
    deep_wm = wm & (~shell)
    deep_wm_nii = out_dir / "deep_wm_mask.nii.gz"
    nib.save(nib.Nifti1Image(deep_wm.astype(np.uint8), affine), str(deep_wm_nii))

    print(
        "Saved ROI masks:\n"
        f"  {csf_mask_nii}\n"
        f"  {vent_nii}\n"
        f"  {shell_nii}\n"
        f"  {peri_plus_vent_nii}\n"
        f"  {gm_mask_nii}\n"
        f"  {wm_mask_nii}\n"
        f"  {deep_wm_nii}\n"
        "Saved FAST probability maps:\n"
        f"  {csf_prob_nii}\n"
        f"  {gm_prob_nii}\n"
        f"  {wm_prob_nii}"
    )

    # 9) QC overlay png (optional)
    if qc_png is not None:
        gm = (nib.load(str(gm_mask_nii)).get_fdata() > 0.5).astype(np.uint8)
        save_qc_png(
            t1=t1.astype(np.float32),
            vent=vent.astype(np.uint8),
            shell=shell.astype(np.uint8),
            gm=gm,
            out_png=qc_png,
            sagittal=args.qc_sagittal,
            coronal=args.qc_coronal,
            axial=args.qc_axial,
            dpi=args.qc_dpi,
        )


def process_subject_job(
    idx: int, t1_path_str: str, out_root: Path, args: argparse.Namespace
) -> tuple[int, Path, str, bool, str]:
    t1_npy = Path(t1_path_str)
    subject = infer_subject_id(t1_npy)
    subject_out_dir = out_root / subject
    qc_png = subject_out_dir / args.batch_qc_name if args.batch_qc_name else None
    print(f"\n[{idx}] subject={subject}")
    try:
        process_subject(t1_npy=t1_npy, out_dir=subject_out_dir, args=args, qc_png=qc_png)
        return idx, t1_npy, subject, True, ""
    except Exception as e:
        return idx, t1_npy, subject, False, str(e)


def run_batch(args: argparse.Namespace, batch_csv: Path | None = None) -> None:
    batch_csv = batch_csv or Path(args.batch_csv)
    if not batch_csv.exists():
        raise FileNotFoundError(f"CSV not found: {batch_csv}")

    out_root = Path(args.batch_out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.num_workers < 1:
        raise ValueError("--num_workers must be >= 1")

    jobs: list[tuple[int, str]] = []
    n_ok = 0
    n_fail = 0
    with batch_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or args.csv_path_col not in reader.fieldnames:
            raise ValueError(
                f"Column '{args.csv_path_col}' not found in CSV. Available: {reader.fieldnames}"
            )

        for idx, row in enumerate(reader, start=1):
            t1_path_str = (row.get(args.csv_path_col) or "").strip()
            if not t1_path_str:
                print(f"[{idx}] skip empty path")
                n_fail += 1
                continue
            jobs.append((idx, t1_path_str))

    if args.num_workers == 1:
        for idx, t1_path_str in jobs:
            _, t1_npy, _, ok, err = process_subject_job(idx, t1_path_str, out_root, args)
            if ok:
                n_ok += 1
            else:
                print(f"[{idx}] failed: {t1_npy} -> {err}")
                n_fail += 1
    else:
        # matplotlib/FSL calls are safer across processes than threads.
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = [
                ex.submit(process_subject_job, idx, t1_path_str, out_root, args)
                for idx, t1_path_str in jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                idx, t1_npy, _, ok, err = fut.result()
                if ok:
                    n_ok += 1
                else:
                    print(f"[{idx}] failed: {t1_npy} -> {err}")
                    n_fail += 1

    print(f"\nBatch done. success={n_ok}, failed={n_fail}, out_root={out_root}")
    if n_fail > 0:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1_npy", type=str, default=None, help="Single-subject input .npy path")
    ap.add_argument("--out_dir", type=str, default=None, help="Single-subject output directory")
    ap.add_argument("--batch_csv", type=str, default=None, help="CSV file for batch mode")
    ap.add_argument("--csv_path_col", type=str, default="path", help="CSV column name for input .npy path")
    ap.add_argument(
        "--batch_out_root",
        type=str,
        default="/space_lin1/BHB/BHB_val/val_quasiraw_roi",
        help="Root output dir for batch mode; one folder per subject",
    )
    ap.add_argument(
        "--split_script",
        type=str,
        default=SPLIT_SCRIPT_DEFAULT,
        help="Script for auto-generating batch_csv.",
    )
    ap.add_argument("--split_input_csv", type=str, default=None, help="Input CSV used by split script.")
    ap.add_argument("--split_output_dir", type=str, default=None, help="Optional output dir for split-generated CSV.")
    ap.add_argument("--split_prefix", type=str, default=None, help="Optional prefix for split-generated CSV.")
    ap.add_argument("--python_bin", type=str, default=sys.executable, help="Python executable for split script.")
    ap.add_argument("--age_min", type=float, default=None)
    ap.add_argument("--age_max", type=float, default=None)
    ap.add_argument("--age_step", type=float, default=None)
    ap.add_argument("--k_per_bin", type=int, default=3)
    ap.add_argument("--mae_rank", type=str, default="top", choices=["top", "bottom"])
    ap.add_argument("--gap_threshold", type=float, default=None)
    ap.add_argument("--group", type=str, choices=["within", "below", "above"], default=None)
    ap.add_argument("--num_workers", type=int, default=1, help="Batch mode only: number of parallel workers")
    ap.add_argument(
        "--batch_qc_name",
        type=str,
        default="qc.png",
        help="Batch mode only: QC png filename to save in each subject folder",
    )

    ap.add_argument("--csf_thr", type=float, default=0.7)
    ap.add_argument("--csf_mask_thr", type=float, default=0.5, help="Threshold on FAST CSF probability for csf_mask.")
    ap.add_argument("--center_frac", type=float, default=0.35)
    ap.add_argument("--vent_topk", type=int, default=3, help="Keep top-k largest CSF CCs as ventricle mask.")
    ap.add_argument("--vent_min_cc_size", type=int, default=100, help="Minimum size (voxels) for CC to keep.")
    ap.add_argument(
        "--vent_min_vox",
        type=int,
        default=64,
        help="Minimum candidate voxels required before accepting a threshold in adaptive vent extraction.",
    )
    ap.add_argument("--shell_k", type=int, default=3)
    ap.add_argument("--gm_thr", type=float, default=0.5)
    ap.add_argument("--wm_thr", type=float, default=0.5, help="Threshold on FAST WM probability for wm_mask.")

    ap.add_argument("--qc_png", type=str, default=None, help="Single-subject only: save QC overlay png to this path")
    ap.add_argument("--qc_axial", type=int, default=None)
    ap.add_argument("--qc_coronal", type=int, default=None)
    ap.add_argument("--qc_sagittal", type=int, default=None)
    ap.add_argument("--qc_dpi", type=int, default=180)

    args = ap.parse_args()

    check_bin("fast")
    check_bin("fslmaths")

    split_mode_requested = any(
        v is not None
        for v in (
            args.split_input_csv,
            args.split_output_dir,
            args.split_prefix,
            args.age_min,
            args.age_max,
            args.age_step,
            args.gap_threshold,
            args.group,
        )
    )

    resolved_batch_csv: Path | None = None
    if args.batch_csv and split_mode_requested:
        raise SystemExit("Please use either --batch_csv or split-parameter mode, not both.")
    if args.batch_csv:
        resolved_batch_csv = Path(args.batch_csv)
    elif split_mode_requested:
        resolved_batch_csv = ensure_batch_csv_via_split(args)

    if resolved_batch_csv is not None:
        if args.qc_png:
            print("Warning: --qc_png is ignored in batch mode.")
        run_batch(args, batch_csv=resolved_batch_csv)
        return

    if not args.t1_npy or not args.out_dir:
        raise SystemExit("Single-subject mode requires both --t1_npy and --out_dir.")

    qc_png = Path(args.qc_png) if args.qc_png else None
    process_subject(t1_npy=Path(args.t1_npy), out_dir=Path(args.out_dir), args=args, qc_png=qc_png)


if __name__ == "__main__":
    main()
