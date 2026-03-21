#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

VIEW_TO_AXIS = {
    # Array is treated as (x, y, z):
    # sagittal slices: fix x -> axis 0
    # coronal slices:  fix y -> axis 1
    # axial slices:    fix z -> axis 2
    "axial": 2,
    "coronal": 1,
    "sagittal": 0,
}
SHORT_TO_VIEW = {
    "a": "axial",
    "c": "coronal",
    "s": "sagittal",
}
VIEW_TO_SHORT = {
    "axial": "a",
    "coronal": "c",
    "sagittal": "s",
}
VIEW_TO_SLICE_LABEL = {
    "axial": "z",
    "coronal": "y",
    "sagittal": "x",
}


def normalize01(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(x.min()), float(x.max())
    return (x - mn) / (mx - mn + eps)


def parse_view_list(view_arg: str):
    tokens = str(view_arg).replace(",", " ").replace("+", " ").split()
    views = []
    for tok in tokens:
        key = tok.strip().lower()
        if key in SHORT_TO_VIEW:
            view_name = SHORT_TO_VIEW[key]
        elif key in VIEW_TO_AXIS:
            view_name = key
        else:
            raise ValueError(
                f"Unsupported view token '{tok}'. Use a/c/s or axial/coronal/sagittal."
            )
        if view_name not in views:
            views.append(view_name)
    if not views:
        raise ValueError("At least one view must be provided via --view.")
    return views


def pick_slices_from_brain(vol_DHW, n=12, thr=0.05, min_frac=0.01, margin=2):
    v01 = normalize01(vol_DHW)
    frac = (v01 > thr).reshape(v01.shape[0], -1).mean(axis=1)
    idx = np.where(frac >= min_frac)[0]

    if len(idx) == 0:
        return np.linspace(0, vol_DHW.shape[0] - 1, n).astype(int).tolist()

    z0 = int(idx[0]) + margin
    z1 = int(idx[-1]) - margin
    z0 = max(0, z0)
    z1 = min(vol_DHW.shape[0] - 1, z1)
    if z1 <= z0:
        z_mid = (z0 + z1) // 2
        return [int(z_mid)] * n

    return np.linspace(z0, z1, n).astype(int).tolist()


def build_view_panels(vol_DHW, sal_DHW, view, num_slices, slices=None, drop_edge_slices: int = 0):
    panels = []
    axis = VIEW_TO_AXIS[view]
    vol_view = np.moveaxis(vol_DHW, axis, 0)
    sal_view = np.moveaxis(sal_DHW, axis, 0)
    if slices is None:
        slices = pick_slices_from_brain(vol_view, n=num_slices, thr=0.05, min_frac=0.01, margin=2)
        d = int(max(0, drop_edge_slices))
        if d > 0 and len(slices) > 2 * d:
            slices = slices[d:-d]
    for z in slices:
        panels.append((view, int(z), vol_view[z, :, :], sal_view[z, :, :]))
    return panels


def plot_overlay_grid(
    panels,
    out_png,
    title,
    alpha=0.25,
    gamma=0.7,
    saliency_scale=1.0,
    per_slice_norm=False,
    vmin=None,
    vmax=None,
    cmap="turbo",
):
    """
    IMPORTANT:
    - We do NOT normalize saliency to 0-1.
    - We apply gamma then multiply by saliency_scale.
    - Colorbar range follows vmin/vmax; if None, matplotlib chooses.
    """
    n = len(panels)
    if n == 0:
        raise ValueError("No panels to plot.")
    ncols = 4
    nrows = int(np.ceil(n / ncols))

    cell_w = 3.6
    cell_h = 3.6
    fig_w = ncols * cell_w + 1.8
    fig_h = nrows * cell_h + 1.4
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    axes = np.array(axes).reshape(nrows, ncols)

    base_panels = [normalize01(p[2]) for p in panels]
    sal_panels = [np.maximum(p[3], 0) ** gamma * float(saliency_scale) for p in panels]

    # Use one shared normalization for all slices so saliency_scale changes
    # the displayed brightness, not only the legend.
    if per_slice_norm:
        shared_norm = colors.Normalize(vmin=0.0, vmax=1.0)
    else:
        sal_ref = np.concatenate([h.ravel() for h in sal_panels], axis=0)
        auto_vmin = 0.0 if vmin is None else float(vmin)
        auto_vmax = float(np.percentile(sal_ref, 99.5)) if vmax is None else float(vmax)
        if auto_vmax <= auto_vmin:
            auto_vmax = auto_vmin + 1e-8
        shared_norm = colors.Normalize(vmin=auto_vmin, vmax=auto_vmax)

    mappable = plt.cm.ScalarMappable(norm=shared_norm, cmap=cmap)
    mappable.set_array([])

    for i, (view, z, _, _) in enumerate(panels):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        ax.axis("off")

        img = base_panels[i]
        hm = sal_panels[i]

        if per_slice_norm:
            hm = normalize01(hm)

        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.imshow(
            hm, cmap=cmap, alpha=alpha, norm=shared_norm,
            interpolation="nearest"
        )
        slice_label = VIEW_TO_SLICE_LABEL.get(view, "idx")
        ax.set_title(f"{view} {slice_label}={z}", fontsize=10)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(title, fontsize=14)

    # Dedicated colorbar axis outside grid.
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Saliency (scaled)")

    fig.tight_layout(rect=[0.0, 0.03, 0.90, 0.95])

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
