#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    Spacingd,
    NormalizeIntensityd,
    SpatialPadd,
    Lambdad,
    ResizeWithPadOrCropd,
)
from monai.networks.nets import DenseNet

FIGURE_ROOT = "/home/yren/code/BA_fmri/analysis_figure"
SALIENCY_ROOT = "/home/yren/code/BA_fmri/analysis_saliency"
CKPT_PREFIX = "/home/yren/code/BA_fmri/analysis"
INPUT_PREFIXES = ("/space_lin1", "/home/yren/data")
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


# -----------------------------
# Guided ReLU
# -----------------------------
class GuidedReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.relu(x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        grad_in = grad_out.clone()
        grad_in[grad_out < 0] = 0
        grad_in[x < 0] = 0
        return grad_in


class GuidedReLU(nn.Module):
    def forward(self, x):
        return GuidedReLUFunction.apply(x)


def replace_relu_with_guided(module: nn.Module):
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, GuidedReLU())
        else:
            replace_relu_with_guided(child)


# -----------------------------
# Model (match your training)
# -----------------------------
def build_model(dropout=0.0):
    return DenseNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        init_features=64,
        growth_rate=32,
        block_config=(6, 12, 32, 32),
        bn_size=4,
        norm="instance",
        dropout_prob=dropout,
        act=("relu", {"inplace": True}),
    )


# -----------------------------
# Transforms (match your training)
# -----------------------------
def make_transforms(data_format: str,
                    target_spacing=(1.0, 1.0, 1.0),
                    roi_size=(160, 192, 160)):
    if data_format == "npy_vol":
        return Compose([
            LoadImaged(keys=["image"], reader="NumpyReader"),
            Lambdad(keys=["image"], func=lambda x: x[0]),  # (1,1,D,H,W) -> (1,D,H,W)
            EnsureTyped(keys=["image"], dtype=torch.float32),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ResizeWithPadOrCropd(keys=["image"], spatial_size=(182, 218, 182)),
        ])

    return Compose([
        LoadImaged(keys=["image"], reader="NibabelReader"),
        EnsureChannelFirstd(keys=["image"]),
        EnsureTyped(keys=["image"], dtype=torch.float32),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=target_spacing, mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        SpatialPadd(keys=["image"], spatial_size=roi_size, mode="constant"),
    ])


# -----------------------------
# Helpers
# -----------------------------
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


def to_BCDHW(x5: torch.Tensor) -> torch.Tensor:
    """
    Make x5 be (B,C,D,H,W) by detecting which of the last 3 dims behaves like depth.
    """
    assert x5.ndim == 5
    v = x5.detach().float().cpu().numpy()[0, 0]  # (a,b,c)
    v01 = normalize01(v)

    scores = []
    for axis in range(3):
        vv = np.moveaxis(v01, axis, 0)  # (S,...)
        frac = (vv > 0.05).reshape(vv.shape[0], -1).mean(axis=1)
        scores.append(float(frac.max() - frac.min()))

    d_axis = int(np.argmax(scores))
    if d_axis == 0:
        perm = (0, 1, 2, 3, 4)
    elif d_axis == 1:
        perm = (0, 1, 3, 2, 4)
    else:
        perm = (0, 1, 4, 2, 3)

    return x5.permute(*perm).contiguous()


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


def build_view_panels(vol_DHW, sal_DHW, view, num_slices, slices=None):
    panels = []
    axis = VIEW_TO_AXIS[view]
    vol_view = np.moveaxis(vol_DHW, axis, 0)
    sal_view = np.moveaxis(sal_DHW, axis, 0)
    if slices is None:
        slices = pick_slices_from_brain(vol_view, n=num_slices, thr=0.05, min_frac=0.01, margin=2)
    for z in slices:
        panels.append((view, int(z), vol_view[z, :, :], sal_view[z, :, :]))
    return panels


def plot_overlay_grid(panels, out_png, title,
                      alpha=0.25, gamma=0.7, saliency_scale=1.0,
                      per_slice_norm=False, vmin=None, vmax=None):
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

    mappable = plt.cm.ScalarMappable(norm=shared_norm, cmap="jet")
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
            hm, cmap="jet", alpha=alpha, norm=shared_norm,
            interpolation="nearest"
        )
        slice_label = VIEW_TO_SLICE_LABEL.get(view, "idx")
        ax.set_title(f"{view} {slice_label}={z}", fontsize=10)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(title, fontsize=14)

    # dedicated colorbar axis outside grid
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Saliency (scaled)")

    # leave room for colorbar
    fig.tight_layout(rect=[0.0, 0.03, 0.90, 0.95])

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def add_suffix_before_ext(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def compute_pred_and_grad(model: nn.Module, x_in: torch.Tensor):
    """Return scalar prediction and input gradient for one (B,C,D,H,W) tensor."""
    x_work = x_in.detach().clone().requires_grad_(True)
    pred = model(x_work)
    pred_scalar = pred.view(-1)[0]

    model.zero_grad(set_to_none=True)
    grad = torch.autograd.grad(
        outputs=pred_scalar,
        inputs=x_work,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )[0]
    if grad is None:
        raise RuntimeError("Failed to obtain input gradient for saliency computation.")

    pred_norm = float(pred_scalar.detach().cpu().item())
    return pred_norm, grad.detach()


def build_ig_baseline(x_in: torch.Tensor, baseline: str) -> torch.Tensor:
    if baseline == "zero":
        return torch.zeros_like(x_in)
    if baseline == "min":
        return torch.full_like(x_in, float(x_in.min().item()))
    if baseline == "mean":
        return torch.full_like(x_in, float(x_in.mean().item()))
    raise ValueError(f"Unsupported ig baseline: {baseline}")


def compute_saliency_from_input(
    model: nn.Module,
    x_in: torch.Tensor,
    explain_method: str,
    smoothgrad_samples: int,
    smoothgrad_noise_std: float,
    ig_steps: int,
    ig_baseline: str,
):
    """
    Compute prediction scalar and saliency for one prepared input tensor x_in (B,C,D,H,W).
    Supported methods:
    - gb: |grad|
    - smoothgrad: mean(|grad(x + noise)|)
    - ig: |(x-baseline) * average_grad_along_path|
    """
    if explain_method == "gb":
        pred_norm, grad = compute_pred_and_grad(model=model, x_in=x_in)
        sal_DHW = grad.squeeze(0).squeeze(0).abs().cpu().numpy()
        return pred_norm, sal_DHW

    if explain_method == "smoothgrad":
        if smoothgrad_samples <= 0:
            raise ValueError("smoothgrad_samples must be > 0")
        if smoothgrad_noise_std < 0:
            raise ValueError("smoothgrad_noise_std must be >= 0")

        x_ref = x_in.detach()
        ref_std = float(x_ref.std().item())
        sigma = float(smoothgrad_noise_std) * (ref_std if ref_std > 0 else 1.0)

        grads_abs = []
        preds = []
        for _ in range(int(smoothgrad_samples)):
            if sigma > 0:
                noise = torch.randn_like(x_ref) * sigma
                x_noisy = (x_ref + noise).contiguous()
            else:
                x_noisy = x_ref
            pred_norm_i, grad_i = compute_pred_and_grad(model=model, x_in=x_noisy)
            preds.append(pred_norm_i)
            grads_abs.append(grad_i.abs())

        grad_mean_abs = torch.stack(grads_abs, dim=0).mean(dim=0)
        sal_DHW = grad_mean_abs.squeeze(0).squeeze(0).cpu().numpy()
        return float(np.mean(preds)), sal_DHW

    if explain_method == "ig":
        if ig_steps <= 0:
            raise ValueError("ig_steps must be > 0")

        x_ref = x_in.detach()
        baseline = build_ig_baseline(x_ref, baseline=ig_baseline)
        delta = x_ref - baseline

        grad_sum = torch.zeros_like(x_ref)
        for alpha in torch.linspace(
            1.0 / float(ig_steps),
            1.0,
            int(ig_steps),
            device=x_ref.device,
            dtype=x_ref.dtype,
        ):
            x_alpha = baseline + alpha * delta
            _, grad_alpha = compute_pred_and_grad(model=model, x_in=x_alpha)
            grad_sum = grad_sum + grad_alpha

        avg_grad = grad_sum / float(ig_steps)
        ig_attr = delta * avg_grad
        sal_DHW = ig_attr.squeeze(0).squeeze(0).abs().cpu().numpy()
        pred_norm, _ = compute_pred_and_grad(model=model, x_in=x_ref)
        return pred_norm, sal_DHW

    raise ValueError(f"Unsupported explain_method: {explain_method}")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    eps = 1e-12
    av = a.astype(np.float64).ravel()
    bv = b.astype(np.float64).ravel()
    if av.std() <= eps or bv.std() <= eps:
        return float("nan")
    return float(np.corrcoef(av, bv)[0, 1])


def compute_similarity_metrics(orig: np.ndarray, flip_back: np.ndarray, flip_axis: int) -> dict:
    av = orig.astype(np.float64).ravel()
    bv = flip_back.astype(np.float64).ravel()
    eps = 1e-12

    mae = float(np.mean(np.abs(av - bv)))
    rmse = float(np.sqrt(np.mean((av - bv) ** 2)))

    an = float(np.linalg.norm(av))
    bn = float(np.linalg.norm(bv))
    cosine = float(np.dot(av, bv) / (an * bn + eps))

    aligned_corr = _pearson(orig, flip_back)
    mirrored_corr = _pearson(orig, np.flip(flip_back, axis=int(flip_axis)))
    if np.isnan(aligned_corr) or np.isnan(mirrored_corr):
        corr_gap = float("nan")
    else:
        corr_gap = float(aligned_corr - mirrored_corr)

    reduce_axes = tuple(i for i in range(orig.ndim) if i != int(flip_axis))
    axis_energy_orig = orig.sum(axis=reduce_axes)
    axis_energy_flip_back = flip_back.sum(axis=reduce_axes)
    axis_center_orig = float(
        np.dot(np.arange(axis_energy_orig.shape[0], dtype=np.float64), axis_energy_orig)
        / (float(axis_energy_orig.sum()) + eps)
    )
    axis_center_flip_back = float(
        np.dot(np.arange(axis_energy_flip_back.shape[0], dtype=np.float64), axis_energy_flip_back)
        / (float(axis_energy_flip_back.sum()) + eps)
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "cosine_similarity": cosine,
        "pearson_aligned": aligned_corr,
        "pearson_mirrored": mirrored_corr,
        "pearson_aligned_minus_mirrored": corr_gap,
        "center_of_mass_orig_along_flip_axis": axis_center_orig,
        "center_of_mass_flip_back_along_flip_axis": axis_center_flip_back,
        "center_of_mass_shift_along_flip_axis": axis_center_flip_back - axis_center_orig,
    }


def plot_flip_consistency_grid(
    panels_orig, panels_flip_back, panels_abs_diff,
    out_png, title, alpha=0.25, gamma=0.7, saliency_scale=1.0,
    per_slice_norm=False, vmin=None, vmax=None,
):
    """
    Export true flip consistency comparison:
    each slice is shown as [orig, flip-back, abs-diff].
    """
    n = len(panels_orig)
    if n == 0:
        raise ValueError("No panels to plot.")
    if len(panels_flip_back) != n or len(panels_abs_diff) != n:
        raise ValueError("Panel lengths must match for flip consistency plotting.")

    trio_per_row = 2
    ncols = trio_per_row * 3  # (orig, flip-back, abs-diff) x trio_per_row
    nrows = int(np.ceil(n / trio_per_row))

    cell_w = 3.2
    cell_h = 3.6
    fig_w = ncols * cell_w + 2.6
    fig_h = nrows * cell_h + 1.4
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    axes = np.array(axes).reshape(nrows, ncols)

    base_panels = [normalize01(p[2]) for p in panels_orig]
    sal_orig = [np.maximum(p[3], 0) ** gamma * float(saliency_scale) for p in panels_orig]
    sal_flip = [np.maximum(p[3], 0) ** gamma * float(saliency_scale) for p in panels_flip_back]
    sal_diff = [np.maximum(p[3], 0) ** gamma * float(saliency_scale) for p in panels_abs_diff]

    if per_slice_norm:
        sal_norm = colors.Normalize(vmin=0.0, vmax=1.0)
        diff_norm = colors.Normalize(vmin=0.0, vmax=1.0)
    else:
        sal_ref = np.concatenate([h.ravel() for h in sal_orig] + [h.ravel() for h in sal_flip], axis=0)
        diff_ref = np.concatenate([h.ravel() for h in sal_diff], axis=0)
        sal_vmin = 0.0 if vmin is None else float(vmin)
        sal_vmax = float(np.percentile(sal_ref, 99.5)) if vmax is None else float(vmax)
        if sal_vmax <= sal_vmin:
            sal_vmax = sal_vmin + 1e-8
        sal_norm = colors.Normalize(vmin=sal_vmin, vmax=sal_vmax)

        diff_vmin = 0.0
        diff_vmax = float(np.percentile(diff_ref, 99.5))
        if diff_vmax <= diff_vmin:
            diff_vmax = diff_vmin + 1e-8
        diff_norm = colors.Normalize(vmin=diff_vmin, vmax=diff_vmax)

    mappable_sal = plt.cm.ScalarMappable(norm=sal_norm, cmap="jet")
    mappable_sal.set_array([])
    mappable_diff = plt.cm.ScalarMappable(norm=diff_norm, cmap="magma")
    mappable_diff.set_array([])

    for i in range(n):
        view, z, _, _ = panels_orig[i]
        r = i // trio_per_row
        trio_slot = i % trio_per_row
        c0 = trio_slot * 3
        c1 = c0 + 1
        c2 = c0 + 2

        hm0 = sal_orig[i]
        hm1 = sal_flip[i]
        hm2 = sal_diff[i]
        if per_slice_norm:
            hm0 = normalize01(hm0)
            hm1 = normalize01(hm1)
            hm2 = normalize01(hm2)

        ax0 = axes[r, c0]
        ax0.axis("off")
        ax0.imshow(base_panels[i], cmap="gray", interpolation="nearest")
        ax0.imshow(hm0, cmap="jet", alpha=alpha, norm=sal_norm, interpolation="nearest")

        ax1 = axes[r, c1]
        ax1.axis("off")
        ax1.imshow(base_panels[i], cmap="gray", interpolation="nearest")
        ax1.imshow(hm1, cmap="jet", alpha=alpha, norm=sal_norm, interpolation="nearest")

        ax2 = axes[r, c2]
        ax2.axis("off")
        ax2.imshow(base_panels[i], cmap="gray", interpolation="nearest")
        ax2.imshow(hm2, cmap="magma", alpha=alpha, norm=diff_norm, interpolation="nearest")

        slice_label = VIEW_TO_SLICE_LABEL.get(view, "idx")
        ax0.set_title(f"{view} {slice_label}={z} (orig)", fontsize=9)
        ax1.set_title(f"{view} {slice_label}={z} (flip-back)", fontsize=9)
        ax2.set_title(f"{view} {slice_label}={z} (abs-diff)", fontsize=9)

    used = n * 3
    for j in range(used, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(f"{title} | True Flip Consistency", fontsize=14)
    cax1 = fig.add_axes([0.92, 0.18, 0.02, 0.30])
    cbar1 = fig.colorbar(mappable_sal, cax=cax1)
    cbar1.set_label("Saliency")
    cax2 = fig.add_axes([0.92, 0.56, 0.02, 0.30])
    cbar2 = fig.colorbar(mappable_diff, cax=cax2)
    cbar2.set_label("Abs Diff")
    fig.tight_layout(rect=[0.0, 0.03, 0.90, 0.95])

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def add_age_view_prefix_to_filename(path: str, age_value: float, view: str) -> str:
    root, ext = os.path.splitext(path)
    safe_age = f"{float(age_value):.1f}".replace(".", "p")
    short = VIEW_TO_SHORT[view]
    return f"age-{safe_age}_{short}_{root}{ext}"


def add_age_prefix_to_filename(path: str, age_value: float) -> str:
    root, ext = os.path.splitext(path)
    safe_age = f"{float(age_value):.1f}".replace(".", "p")
    return f"age-{safe_age}_{root}{ext}"


def first_component_after_prefix(path: str, prefix: str):
    norm_path = os.path.normpath(path)
    norm_prefix = os.path.normpath(prefix)
    rel = os.path.relpath(norm_path, norm_prefix)
    if rel == "." or rel.startswith(".."):
        return None
    first = rel.split(os.sep, 1)[0]
    return first if first else None


def infer_train_dataset_from_ckpt(ckpt_path: str) -> str:
    ds = first_component_after_prefix(ckpt_path, CKPT_PREFIX)
    if ds is None:
        raise ValueError(
            f"Cannot infer training dataset from ckpt path: {ckpt_path}. "
            f"Expected prefix: {CKPT_PREFIX}"
        )
    return ds


def infer_input_dataset(input_path: str) -> str:
    for pfx in INPUT_PREFIXES:
        ds = first_component_after_prefix(input_path, pfx)
        if ds is not None:
            return ds
    return "unknown_input_dataset"


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--format", type=str, default="mgz",
                        choices=["mgz", "nifti", "npy_vol"])

    parser.add_argument("--out_png", type=str, default="guided_backprop.png")
    parser.add_argument("--saliency_root", type=str, default=SALIENCY_ROOT)
    parser.add_argument("--export_saliency_npy", action="store_true", default=True,
                        help="Export saliency volume (.npy) under saliency_root with figure-like hierarchy.")
    parser.add_argument("--no_export_saliency_npy", action="store_false", dest="export_saliency_npy",
                        help="Disable saliency volume (.npy) export.")
    parser.add_argument("--true_age", type=float, default=None)
    parser.add_argument("--title_prefix", type=str, default="Guided Backprop")
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--target_spacing", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    parser.add_argument("--roi_size", type=int, nargs=3, default=(160, 192, 160))

    parser.add_argument("--num_slices", type=int, default=12)
    parser.add_argument(
        "--view",
        type=str,
        default="a",
        help="View(s) to plot: a/c/s or axial/coronal/sagittal. Supports comma list, e.g. a,s.",
    )
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--auto_depth_axis", action="store_true", default=False,
                        help="Auto-detect depth axis and permute to BCDHW. "
                             "Default off to keep axis consistent with training pipeline.")

    parser.add_argument("--saliency_scale", type=float, default=1.0,
                        help="Multiply saliency by this factor (e.g., 0.5)")
    parser.add_argument(
        "--explain_method",
        type=str,
        default="gb",
        choices=["gb", "smoothgrad", "ig"],
        help="Explanation method: gb (guided backprop), smoothgrad, or ig (integrated gradients).",
    )
    parser.add_argument("--smoothgrad_samples", type=int, default=16,
                        help="Number of noise samples for SmoothGrad.")
    parser.add_argument("--smoothgrad_noise_std", type=float, default=0.10,
                        help="Noise sigma as a fraction of input std for SmoothGrad.")
    parser.add_argument("--ig_steps", type=int, default=32,
                        help="Path integral steps for Integrated Gradients.")
    parser.add_argument("--ig_baseline", type=str, default="zero", choices=["zero", "min", "mean"],
                        help="Baseline type for Integrated Gradients.")
    parser.add_argument("--ig_use_guided_relu", action="store_true", default=False,
                        help="If set, IG will also use guided-ReLU gradients (default: false).")

    parser.add_argument("--mask_inside_brain", action="store_true", default=True)
    parser.add_argument("--no_mask_inside_brain", action="store_false", dest="mask_inside_brain")

    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--export_flip_test", action="store_true", default=False,
                        help="Also run true flip consistency test and export comparison figure + metrics json.")
    parser.add_argument("--no_export_flip_test", action="store_false", dest="export_flip_test",
                        help="Disable true flip consistency export.")
    parser.add_argument("--flip_axis", type=int, default=0, choices=[0, 1, 2],
                        help="Axis in (x,y,z) to flip for consistency test. 0 is left-right.")
    parser.add_argument("--flip_metrics_json", type=str, default=None,
                        help="Optional path to save flip consistency metrics JSON.")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device)

    model = build_model(dropout=args.dropout).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    use_guided_relu = (args.explain_method in ("gb", "smoothgrad")) or args.ig_use_guided_relu
    if use_guided_relu:
        replace_relu_with_guided(model)
        print("[INFO] gradient backend: guided_relu")
    else:
        print("[INFO] gradient backend: vanilla_relu")

    age_mean = ckpt.get("age_mean", None) if isinstance(ckpt, dict) else None
    age_std = ckpt.get("age_std", None) if isinstance(ckpt, dict) else None

    tf = make_transforms(
        data_format=args.format,
        target_spacing=tuple(args.target_spacing),
        roi_size=tuple(args.roi_size),
    )
    batch = tf({"image": args.input})
    x = batch["image"]

    if x.ndim != 4:
        raise RuntimeError(f"Unexpected tensor shape after transforms: {tuple(x.shape)}")

    x = x.unsqueeze(0).to(device).contiguous()
    print("[INFO] x raw shape:", tuple(x.shape))

    if args.auto_depth_axis:
        x = to_BCDHW(x)
        print("[INFO] auto_depth_axis enabled, x BCDHW shape:", tuple(x.shape))
    else:
        print("[INFO] auto_depth_axis disabled, keep x shape:", tuple(x.shape))

    vol_DHW = x.detach().squeeze(0).squeeze(0).cpu().numpy()
    pred_norm, sal_DHW = compute_saliency_from_input(
        model=model,
        x_in=x,
        explain_method=args.explain_method,
        smoothgrad_samples=args.smoothgrad_samples,
        smoothgrad_noise_std=args.smoothgrad_noise_std,
        ig_steps=args.ig_steps,
        ig_baseline=args.ig_baseline,
    )

    if args.mask_inside_brain:
        v01 = normalize01(vol_DHW)
        brain_mask = (v01 > 0.05)
        sal_DHW = sal_DHW * brain_mask

    view_names = parse_view_list(args.view)

    if age_mean is not None and age_std is not None:
        pred_year = pred_norm * float(age_std) + float(age_mean)
        pred_str = f"Predicted brain age: {pred_year:.2f}"
    else:
        pred_year = None
        pred_str = f"Pred (normalized): {pred_norm:.3f}"

    age_for_name = float(args.true_age) if args.true_age is not None else float(pred_year if pred_year is not None else pred_norm)
    age_str = f"{args.true_age:.1f}" if args.true_age is not None else "N/A"

    train_ds = infer_train_dataset_from_ckpt(args.ckpt)
    input_ds = infer_input_dataset(args.input)
    input_ds_dir = input_ds
    if args.vmin is not None and args.vmax is not None:
        input_ds_dir = f"{input_ds}_comparable"
    out_dir = os.path.join(FIGURE_ROOT, train_ds, input_ds_dir)
    os.makedirs(out_dir, exist_ok=True)
    sal_out_dir = os.path.join(args.saliency_root, train_ds, input_ds_dir)
    if args.export_saliency_npy:
        os.makedirs(sal_out_dir, exist_ok=True)
    print("[INFO] vol_DHW:", vol_DHW.shape)
    print("[INFO] views:", [VIEW_TO_SHORT[v] for v in view_names])
    print("[INFO] train dataset:", train_ds)
    print("[INFO] input dataset:", input_ds)
    print("[INFO] output dataset dir:", input_ds_dir)
    print("[INFO] explain method:", args.explain_method)
    if args.explain_method == "smoothgrad":
        print("[INFO] smoothgrad:", {"samples": args.smoothgrad_samples, "noise_std": args.smoothgrad_noise_std})
    if args.explain_method == "ig":
        print("[INFO] ig:", {"steps": args.ig_steps, "baseline": args.ig_baseline, "use_guided_relu": args.ig_use_guided_relu})
    if args.export_saliency_npy:
        out_name_with_age = add_age_prefix_to_filename(os.path.basename(args.out_png), age_for_name)
        out_sal_npy = os.path.join(
            sal_out_dir,
            os.path.splitext(out_name_with_age)[0] + ".npy"
        )
        np.save(out_sal_npy, sal_DHW.astype(np.float32))
        print("[INFO] out_saliency_npy:", out_sal_npy)
    pred_flip_norm = None
    sal_flip_back_DHW = None
    flip_metrics_base = None
    if args.export_flip_test:
        flip_dim = 2 + int(args.flip_axis)  # x tensor is B,C,D,H,W; (x,y,z) maps to (2,3,4)
        x_flip = torch.flip(x.detach(), dims=[flip_dim]).contiguous()
        pred_flip_norm, sal_flip_DHW = compute_saliency_from_input(
            model=model,
            x_in=x_flip,
            explain_method=args.explain_method,
            smoothgrad_samples=args.smoothgrad_samples,
            smoothgrad_noise_std=args.smoothgrad_noise_std,
            ig_steps=args.ig_steps,
            ig_baseline=args.ig_baseline,
        )
        sal_flip_back_DHW = np.flip(sal_flip_DHW, axis=int(args.flip_axis))
        if args.mask_inside_brain:
            sal_flip_back_DHW = sal_flip_back_DHW * brain_mask

        flip_metrics_base = compute_similarity_metrics(sal_DHW, sal_flip_back_DHW, flip_axis=args.flip_axis)
        flip_metrics_base["flip_axis_xyz"] = int(args.flip_axis)
        flip_metrics_base["explain_method"] = args.explain_method
        if args.explain_method == "smoothgrad":
            flip_metrics_base["smoothgrad_samples"] = int(args.smoothgrad_samples)
            flip_metrics_base["smoothgrad_noise_std"] = float(args.smoothgrad_noise_std)
        if args.explain_method == "ig":
            flip_metrics_base["ig_steps"] = int(args.ig_steps)
            flip_metrics_base["ig_baseline"] = str(args.ig_baseline)
            flip_metrics_base["ig_use_guided_relu"] = bool(args.ig_use_guided_relu)
        flip_metrics_base["pred_norm_orig"] = float(pred_norm)
        flip_metrics_base["pred_norm_flip_input"] = float(pred_flip_norm)
        if age_mean is not None and age_std is not None:
            flip_metrics_base["pred_year_orig"] = float(pred_norm * float(age_std) + float(age_mean))
            flip_metrics_base["pred_year_flip_input"] = float(pred_flip_norm * float(age_std) + float(age_mean))

    for view_name in view_names:
        panels = build_view_panels(vol_DHW, sal_DHW, view=view_name, num_slices=args.num_slices)
        view_short = VIEW_TO_SHORT[view_name]
        title = f"{args.title_prefix} ({view_short}, {args.explain_method}) | Age: {age_str}, {pred_str}"
        out_name_with_age_view = add_age_view_prefix_to_filename(
            os.path.basename(args.out_png), age_for_name, view_name
        )
        out_png_final = os.path.join(out_dir, out_name_with_age_view)

        print("[INFO] view:", view_name, f"({view_short})")
        print("[INFO] panels:", len(panels))
        print("[INFO] out:", out_png_final)

        plot_overlay_grid(
            panels=panels,
            out_png=out_png_final,
            title=title,
            alpha=args.alpha,
            gamma=args.gamma,
            saliency_scale=args.saliency_scale,
            per_slice_norm=False,
            vmin=args.vmin,
            vmax=args.vmax,
        )

        if args.export_flip_test:
            metrics = dict(flip_metrics_base)
            metrics["view"] = view_name
            out_flip_json = args.flip_metrics_json
            if out_flip_json is None:
                out_flip_json = add_suffix_before_ext(out_png_final, "_fliptest_metrics")
                out_flip_json = os.path.splitext(out_flip_json)[0] + ".json"
            elif len(view_names) > 1:
                out_flip_json = add_suffix_before_ext(out_flip_json, f"_{view_short}")
            os.makedirs(os.path.dirname(out_flip_json) or ".", exist_ok=True)
            with open(out_flip_json, "w") as f:
                json.dump(metrics, f, indent=2)
            print("[INFO] out_flip_metrics:", out_flip_json)
            print("[INFO] flip_metrics:", metrics)

            slice_ids = [p[1] for p in panels]
            panels_flip_back = build_view_panels(
                vol_DHW=vol_DHW,
                sal_DHW=sal_flip_back_DHW,
                view=view_name,
                num_slices=args.num_slices,
                slices=slice_ids,
            )
            sal_abs_diff_DHW = np.abs(sal_DHW - sal_flip_back_DHW)
            panels_abs_diff = build_view_panels(
                vol_DHW=vol_DHW,
                sal_DHW=sal_abs_diff_DHW,
                view=view_name,
                num_slices=args.num_slices,
                slices=slice_ids,
            )
            out_png_fliptest = add_suffix_before_ext(out_png_final, "_fliptest")
            print("[INFO] out_flip_test:", out_png_fliptest)
            plot_flip_consistency_grid(
                panels_orig=panels,
                panels_flip_back=panels_flip_back,
                panels_abs_diff=panels_abs_diff,
                out_png=out_png_fliptest,
                title=title,
                alpha=args.alpha,
                gamma=args.gamma,
                saliency_scale=args.saliency_scale,
                per_slice_norm=False,
                vmin=args.vmin,
                vmax=args.vmax,
            )

    print("[DONE]")


if __name__ == "__main__":
    main()
