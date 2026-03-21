#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import nibabel as nib

from view_panel_utils import (
    VIEW_TO_SHORT,
    normalize01,
    parse_view_list,
    build_view_panels,
    plot_overlay_grid,
)


def add_suffix_before_ext(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def load_nii_3d(path: str, canonical_ras: bool, time_index: int) -> np.ndarray:
    nii = nib.load(path)
    if canonical_ras:
        nii = nib.as_closest_canonical(nii)
    arr = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32)

    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        t = int(time_index)
        if t < 0 or t >= arr.shape[3]:
            raise ValueError(
                f"time_index={t} is out of range for 4D NIfTI with shape {arr.shape}."
            )
        return arr[:, :, :, t]

    raise ValueError(f"Expected 3D/4D NIfTI, got shape {arr.shape} from: {path}")


def compose_title(args, view_short: str) -> str:
    if args.title:
        return args.title

    age_str = "N/A" if args.true_age is None else f"{float(args.true_age):.1f}"
    if args.pred_age is not None:
        pred_str = f"Predicted brain age: {float(args.pred_age):.2f}"
    elif args.pred_text:
        pred_str = str(args.pred_text)
    else:
        pred_str = os.path.basename(args.saliency_nii)

    return f"{args.title_prefix} ({view_short}, {args.method}) | Age: {age_str}, {pred_str}"


def main():
    parser = argparse.ArgumentParser(
        description="Build guided-backprop-like view panels from a NIfTI saliency map."
    )
    parser.add_argument("--saliency_nii", type=str, required=True, help="Input saliency NIfTI (.nii/.nii.gz)")
    parser.add_argument(
        "--base_nii",
        type=str,
        default=None,
        help="Optional anatomical base NIfTI for grayscale underlay; defaults to abs(saliency).",
    )
    parser.add_argument("--out_png", type=str, default="guided_backprop_from_nii.png")

    parser.add_argument(
        "--view",
        type=str,
        default="a",
        help="View(s): a/c/s or axial/coronal/sagittal; supports comma list like a,s",
    )
    parser.add_argument("--num_slices", type=int, default=12)
    parser.add_argument("--drop_edge_slices", type=int, default=2)

    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--saliency_scale", type=float, default=1.0)
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--clip_percentile", type=float, default=99.5)

    parser.add_argument(
        "--saliency_mode",
        type=str,
        default="positive",
        choices=["positive", "abs"],
        help="positive: max(s,0) like guided_backprop_norm; abs: |s|",
    )
    parser.add_argument("--normalize_sum1", action="store_true", default=False)

    parser.add_argument("--mask_inside_brain", action="store_true", default=True)
    parser.add_argument("--no_mask_inside_brain", action="store_false", dest="mask_inside_brain")
    parser.add_argument("--brain_thr", type=float, default=0.05)

    parser.add_argument("--canonical_ras", action="store_true", default=True)
    parser.add_argument("--no_canonical_ras", action="store_false", dest="canonical_ras")
    parser.add_argument("--time_index", type=int, default=0, help="Used only when input NIfTI is 4D")

    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--title_prefix", type=str, default=None)
    parser.add_argument("--method", type=str, default="ig")
    parser.add_argument("--true_age", type=float, default=None)
    parser.add_argument("--pred_age", type=float, default=None)
    parser.add_argument("--pred_text", type=str, default=None)

    args = parser.parse_args()
    view_names = parse_view_list(args.view)

    sal_raw = load_nii_3d(args.saliency_nii, canonical_ras=args.canonical_ras, time_index=args.time_index)
    if args.base_nii:
        vol_DHW = load_nii_3d(args.base_nii, canonical_ras=args.canonical_ras, time_index=args.time_index)
    else:
        vol_DHW = np.abs(sal_raw)

    if vol_DHW.shape != sal_raw.shape:
        raise ValueError(
            f"Shape mismatch: base {vol_DHW.shape} vs saliency {sal_raw.shape}. "
            "Please provide aligned NIfTI files."
        )

    if args.saliency_mode == "positive":
        sal_mag_DHW = np.maximum(sal_raw, 0.0)
    else:
        sal_mag_DHW = np.abs(sal_raw)

    if args.mask_inside_brain:
        brain_mask = normalize01(vol_DHW) > float(args.brain_thr)
        sal_mag_DHW = sal_mag_DHW * brain_mask

    if args.normalize_sum1:
        mag_sum = float(sal_mag_DHW.sum())
        if mag_sum > 1e-12:
            sal_mag_DHW = sal_mag_DHW / mag_sum
        else:
            sal_mag_DHW = np.zeros_like(sal_mag_DHW)

    if args.clip_percentile is not None:
        p = float(np.percentile(sal_mag_DHW, float(args.clip_percentile)))
        p = max(p, 0.0)
        sal_mag_DHW = np.clip(sal_mag_DHW, 0.0, p)

    for view_name in view_names:
        panels = build_view_panels(
            vol_DHW=vol_DHW,
            sal_DHW=sal_mag_DHW,
            view=view_name,
            num_slices=int(args.num_slices),
            drop_edge_slices=int(args.drop_edge_slices),
        )
        view_short = VIEW_TO_SHORT[view_name]

        if len(view_names) == 1:
            out_png = args.out_png
        else:
            out_png = add_suffix_before_ext(args.out_png, f"_{view_short}")

        title = compose_title(args, view_short=view_short)
        plot_overlay_grid(
            panels=panels,
            out_png=out_png,
            title=title,
            alpha=float(args.alpha),
            gamma=float(args.gamma),
            saliency_scale=float(args.saliency_scale),
            per_slice_norm=False,
            vmin=float(args.vmin) if args.vmin is not None else 0.0,
            vmax=float(args.vmax) if args.vmax is not None else None,
        )
        print(f"[INFO] view={view_name} panels={len(panels)} out={out_png}")

    print("[DONE]")


if __name__ == "__main__":
    main()
