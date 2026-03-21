#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import nibabel as nib

from view_panel_utils import build_view_panels, plot_overlay_grid


def load_nii_3d(path: str) -> np.ndarray:
    nii = nib.as_closest_canonical(nib.load(path))
    arr = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        return arr[:, :, :, 0]
    raise ValueError(f"Expected 3D/4D NIfTI, got shape {arr.shape}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Minimal NIfTI -> panel figure (same slice-picking style as guided_backprop_norm)."
    )
    parser.add_argument("--nii", required=True, help="Input .nii/.nii.gz")
    parser.add_argument("--out", required=True, help="Output panel PNG path")
    parser.add_argument("--min_z", type=int, default=None, help="Optional minimum axial z index")
    parser.add_argument("--max_z", type=int, default=None, help="Optional maximum axial z index")
    args = parser.parse_args()

    sal = load_nii_3d(args.nii)
    vol_for_slice = np.abs(sal)
    # Use black background to match direct saliency visualization style.
    vol_black = np.zeros_like(sal, dtype=np.float32)
    sal_mag = np.maximum(sal, 0.0)

    if (args.min_z is None) != (args.max_z is None):
        raise ValueError("Please provide both --min_z and --max_z, or neither.")

    if args.min_z is not None and args.max_z is not None:
        z0 = int(args.min_z)
        z1 = int(args.max_z)
        if z1 < z0:
            raise ValueError(f"max_z ({z1}) must be >= min_z ({z0}).")

        z_dim = int(sal.shape[2])  # axial index corresponds to axis=2
        if z0 < 0 or z1 >= z_dim:
            raise ValueError(
                f"z range [{z0}, {z1}] is out of bounds for volume z-size {z_dim}."
            )
        slice_ids = np.linspace(z0, z1, 8).astype(int).tolist()
    else:
        # 1) Pick slice indices from non-black volume (same logic as before).
        panels_for_pick = build_view_panels(
            vol_DHW=vol_for_slice,
            sal_DHW=sal_mag,
            view="axial",
            num_slices=8,         # same panel count as your example figure
            drop_edge_slices=0,   # keep full auto-picked span
        )
        slice_ids = [p[1] for p in panels_for_pick]

    # 2) Render with black background but fixed picked slice ids.
    panels = build_view_panels(
        vol_DHW=vol_black,
        sal_DHW=sal_mag,
        view="axial",
        num_slices=8,
        slices=slice_ids,
    )

    plot_overlay_grid(
        panels=panels,
        out_png=args.out,
        title="Guided Backprop (a, ig)",
        alpha=0.8,
        gamma=1.0,
        saliency_scale=1.0,
        per_slice_norm=False,
        vmin=0.0,
        vmax=None,
        cmap="gray",
    )
    print(f"[INFO] z_slices={slice_ids}")
    print(f"[DONE] out={args.out} panels={len(panels)}")


if __name__ == "__main__":
    main()
