#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import nibabel as nib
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
from view_panel_utils import (
    VIEW_TO_AXIS,
    SHORT_TO_VIEW,
    VIEW_TO_SHORT,
    VIEW_TO_SLICE_LABEL,
    normalize01 as _vp_normalize01,
    parse_view_list as _vp_parse_view_list,
    pick_slices_from_brain as _vp_pick_slices_from_brain,
    build_view_panels as _vp_build_view_panels,
    plot_overlay_grid as _vp_plot_overlay_grid,
)

FIGURE_ROOT = "/home/yren/code/BA_fmri/analysis_figure"
SALIENCY_ROOT = "/home/yren/code/BA_fmri/analysis_saliency"
SALIENCY_DB_ROOT_DEFAULT = "/space_lin1/BHB/BHB_val/val_quasiraw_roi"
CKPT_PREFIX = "/home/yren/code/BA_fmri/analysis"
INPUT_PREFIXES = ("/space_lin1", "/home/yren/data")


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
    return _vp_normalize01(x, eps=eps)


def parse_view_list(view_arg: str):
    return _vp_parse_view_list(view_arg)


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
    return _vp_pick_slices_from_brain(
        vol_DHW=vol_DHW,
        n=n,
        thr=thr,
        min_frac=min_frac,
        margin=margin,
    )


def build_view_panels(vol_DHW, sal_DHW, view, num_slices, slices=None, drop_edge_slices: int = 0):
    return _vp_build_view_panels(
        vol_DHW=vol_DHW,
        sal_DHW=sal_DHW,
        view=view,
        num_slices=num_slices,
        slices=slices,
        drop_edge_slices=drop_edge_slices,
    )


def plot_overlay_grid(panels, out_png, title,
                      alpha=0.25, gamma=0.7, saliency_scale=1.0,
                      per_slice_norm=False, vmin=None, vmax=None):
    return _vp_plot_overlay_grid(
        panels=panels,
        out_png=out_png,
        title=title,
        alpha=alpha,
        gamma=gamma,
        saliency_scale=saliency_scale,
        per_slice_norm=per_slice_norm,
        vmin=vmin,
        vmax=vmax,
    )


def add_suffix_before_ext(path: str, suffix: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def build_brain_mask(
    vol_DHW: np.ndarray,
    mode: str = "minmax",
    minmax_thr: float = 0.05,
    nonzero_eps: float = 1e-8,
) -> np.ndarray:
    if mode == "minmax":
        return normalize01(vol_DHW) > float(minmax_thr)
    if mode == "nonzero":
        return np.abs(np.asarray(vol_DHW, dtype=np.float32)) > float(nonzero_eps)
    raise ValueError(f"Unsupported brain_mask_mode: {mode}")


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


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(3.0 * float(sigma))))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel = kernel / (kernel.sum() + 1e-12)
    return kernel


def _gaussian_blur3d_subject(x_in: torch.Tensor, sigma: float) -> torch.Tensor:
    if float(sigma) <= 0:
        raise ValueError("ig_blur_sigma must be > 0 when ig_baseline=smooth")
    if x_in.ndim != 5:
        raise ValueError(f"Expected x_in with shape (B,C,D,H,W), got {tuple(x_in.shape)}")

    kernel_1d = _gaussian_kernel1d(float(sigma), device=x_in.device, dtype=x_in.dtype)
    ksz = int(kernel_1d.shape[0])
    pad = ksz // 2
    channels = int(x_in.shape[1])

    out = x_in

    k_d = kernel_1d.view(1, 1, ksz, 1, 1).repeat(channels, 1, 1, 1, 1)
    out = F.pad(out, (0, 0, 0, 0, pad, pad), mode="replicate")
    out = F.conv3d(out, k_d, groups=channels)

    k_h = kernel_1d.view(1, 1, 1, ksz, 1).repeat(channels, 1, 1, 1, 1)
    out = F.pad(out, (0, 0, pad, pad, 0, 0), mode="replicate")
    out = F.conv3d(out, k_h, groups=channels)

    k_w = kernel_1d.view(1, 1, 1, 1, ksz).repeat(channels, 1, 1, 1, 1)
    out = F.pad(out, (pad, pad, 0, 0, 0, 0), mode="replicate")
    out = F.conv3d(out, k_w, groups=channels)

    return out


def build_ig_baseline(
    x_in: torch.Tensor,
    baseline: str,
    ig_blur_sigma: float,
    ig_mean_vol_tensor: torch.Tensor = None,
) -> torch.Tensor:
    if baseline == "zero":
        return torch.zeros_like(x_in)
    if baseline == "min":
        return torch.full_like(x_in, float(x_in.min().item()))
    if baseline == "mean_constant":
        return torch.full_like(x_in, float(x_in.mean().item()))
    if baseline == "mean":
        if ig_mean_vol_tensor is None:
            raise ValueError("ig_baseline=mean requires a dataset mean volume tensor.")
        if tuple(ig_mean_vol_tensor.shape) != tuple(x_in.shape):
            raise ValueError(
                f"Dataset mean volume shape mismatch: baseline {tuple(ig_mean_vol_tensor.shape)} "
                f"vs input {tuple(x_in.shape)}"
            )
        return ig_mean_vol_tensor
    if baseline == "smooth":
        return _gaussian_blur3d_subject(x_in, sigma=float(ig_blur_sigma))
    raise ValueError(f"Unsupported ig baseline: {baseline}")


def compute_saliency_from_input(
    model: nn.Module,
    x_in: torch.Tensor,
    explain_method: str,
    smoothgrad_samples: int,
    smoothgrad_noise_std: float,
    ig_steps: int,
    ig_baseline: str,
    ig_blur_sigma: float,
    ig_mean_vol_tensor: torch.Tensor = None,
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
        sal_signed_DHW = grad.squeeze(0).squeeze(0).cpu().numpy()
        sal_mag_DHW = np.abs(sal_signed_DHW)
        return pred_norm, sal_signed_DHW, sal_mag_DHW

    if explain_method == "smoothgrad":
        if smoothgrad_samples <= 0:
            raise ValueError("smoothgrad_samples must be > 0")
        if smoothgrad_noise_std < 0:
            raise ValueError("smoothgrad_noise_std must be >= 0")

        x_ref = x_in.detach()
        ref_std = float(x_ref.std().item())
        sigma = float(smoothgrad_noise_std) * (ref_std if ref_std > 0 else 1.0)

        grads = []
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
            grads.append(grad_i)
            grads_abs.append(grad_i.abs())

        grad_mean = torch.stack(grads, dim=0).mean(dim=0)
        grad_mean_abs = torch.stack(grads_abs, dim=0).mean(dim=0)
        sal_signed_DHW = grad_mean.squeeze(0).squeeze(0).cpu().numpy()
        sal_mag_DHW = grad_mean_abs.squeeze(0).squeeze(0).cpu().numpy()
        return float(np.mean(preds)), sal_signed_DHW, sal_mag_DHW

    if explain_method == "ig":
        if ig_steps <= 0:
            raise ValueError("ig_steps must be > 0")

        x_ref = x_in.detach()
        baseline = build_ig_baseline(
            x_ref,
            baseline=ig_baseline,
            ig_blur_sigma=ig_blur_sigma,
            ig_mean_vol_tensor=ig_mean_vol_tensor,
        )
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
        sal_signed_DHW = ig_attr.squeeze(0).squeeze(0).cpu().numpy()
        sal_mag_DHW = np.abs(sal_signed_DHW)
        pred_norm, _ = compute_pred_and_grad(model=model, x_in=x_ref)
        return pred_norm, sal_signed_DHW, sal_mag_DHW

    raise ValueError(f"Unsupported explain_method: {explain_method}")


def normalize_maps_sum1(signed_map: np.ndarray, mag_map: np.ndarray, eps: float = 1e-12):
    mag_sum = float(mag_map.sum())
    if mag_sum > eps:
        mag_out = mag_map / mag_sum
    else:
        mag_out = np.zeros_like(mag_map)

    l1 = float(np.abs(signed_map).sum())
    if l1 > eps:
        signed_out = signed_map / l1
    else:
        signed_out = np.zeros_like(signed_map)
    return signed_out, mag_out


def clip_magnitude_map(s_map: np.ndarray, percentile: float):
    p = float(np.percentile(s_map, percentile))
    p = max(p, 0.0)
    return np.clip(s_map, 0.0, p), p


def clip_signed_map(s_map: np.ndarray, percentile: float):
    p = float(np.percentile(np.abs(s_map), percentile))
    p = max(p, 0.0)
    return np.clip(s_map, -p, p), p


def sparsify_magnitude_map(s_map: np.ndarray, percentile: float):
    thr = float(np.percentile(s_map, percentile))
    return np.where(s_map >= thr, s_map, 0.0), thr


def sparsify_signed_map(s_map: np.ndarray, percentile: float):
    thr = float(np.percentile(np.abs(s_map), percentile))
    return np.where(np.abs(s_map) >= thr, s_map, 0.0), thr


def parse_method_list(spec: str):
    if spec is None:
        return []
    methods = [m.strip() for m in str(spec).split(",") if m.strip()]
    for m in methods:
        if m not in {"gb", "smoothgrad", "ig"}:
            raise ValueError(f"Invalid method in shared_vmax_methods: {m}")
    return methods


def plot_overlay_grid_signed(
    panels, out_png, title,
    alpha=0.25, gamma=0.7, saliency_scale=1.0,
    per_slice_norm=False, vmin=None, vmax=None, cmap="coolwarm",
):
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
    sal_panels = [np.sign(p[3]) * (np.abs(p[3]) ** gamma) * float(saliency_scale) for p in panels]

    if per_slice_norm:
        shared_norm = colors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    else:
        sal_ref = np.concatenate([np.abs(h).ravel() for h in sal_panels], axis=0)
        auto_vmax = float(np.percentile(sal_ref, 99.5)) if vmax is None else float(vmax)
        if auto_vmax <= 0:
            auto_vmax = 1e-8
        auto_vmin = -auto_vmax if vmin is None else float(vmin)
        shared_norm = colors.TwoSlopeNorm(vmin=auto_vmin, vcenter=0.0, vmax=auto_vmax)

    mappable = plt.cm.ScalarMappable(norm=shared_norm, cmap=cmap)
    mappable.set_array([])

    for i, (view, z, _, _) in enumerate(panels):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        ax.axis("off")

        hm = sal_panels[i]
        if per_slice_norm:
            den = np.max(np.abs(hm)) + 1e-12
            hm = hm / den

        ax.imshow(base_panels[i], cmap="gray", interpolation="nearest")
        ax.imshow(hm, cmap=cmap, alpha=alpha, norm=shared_norm, interpolation="nearest")
        slice_label = VIEW_TO_SLICE_LABEL.get(view, "idx")
        ax.set_title(f"{view} {slice_label}={z}", fontsize=10)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r, c].axis("off")

    fig.suptitle(title, fontsize=14)
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Signed Saliency (scaled)")
    fig.tight_layout(rect=[0.0, 0.03, 0.90, 0.95])

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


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

    mappable_sal = plt.cm.ScalarMappable(norm=sal_norm, cmap="turbo")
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
        ax0.imshow(hm0, cmap="turbo", alpha=alpha, norm=sal_norm, interpolation="nearest")

        ax1 = axes[r, c1]
        ax1.axis("off")
        ax1.imshow(base_panels[i], cmap="gray", interpolation="nearest")
        ax1.imshow(hm1, cmap="turbo", alpha=alpha, norm=sal_norm, interpolation="nearest")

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


def infer_roi_dir_from_input(input_path: str, db_root: str) -> str:
    subj = os.path.splitext(os.path.basename(str(input_path)))[0]
    subject_id = subj.split("_", 1)[0] if subj.startswith("sub-") else subj
    return os.path.join(str(db_root), subject_id)


def save_volume_npy_and_nii_ras(volume: np.ndarray, npy_path: str, nii_path: str):
    vol = np.asarray(volume, dtype=np.float32)
    os.makedirs(os.path.dirname(npy_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(nii_path) or ".", exist_ok=True)
    np.save(npy_path, vol)

    # Identity affine gives RAS+ axis codes by convention.
    affine_ras = np.eye(4, dtype=np.float32)
    nii = nib.Nifti1Image(vol, affine_ras)
    nii.set_qform(affine_ras, code=1)
    nii.set_sform(affine_ras, code=1)
    nib.save(nii, nii_path)


def infer_default_mean_vol_path(ckpt_path: str) -> str:
    try:
        db = infer_train_dataset_from_ckpt(ckpt_path)
    except Exception:
        db = os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    candidates = [
        os.path.join(ckpt_dir, f"{db}_mean_vol.npy"),
        os.path.join(CKPT_PREFIX, db, f"{db}_mean_vol.npy"),
        os.path.join(ckpt_dir, "mean_vol.npy"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def load_mean_vol_as_baseline_tensor(mean_vol_path: str, x_ref: torch.Tensor) -> torch.Tensor:
    if not os.path.exists(mean_vol_path):
        raise FileNotFoundError(f"Dataset mean volume not found: {mean_vol_path}")

    arr = np.load(mean_vol_path).astype(np.float32, copy=False)
    t = torch.from_numpy(arr).to(device=x_ref.device, dtype=x_ref.dtype)

    if t.ndim == 3:
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 4:
        t = t.unsqueeze(0)
    elif t.ndim != 5:
        raise ValueError(f"Unexpected mean_vol shape {tuple(t.shape)} in {mean_vol_path}")

    if tuple(t.shape) != tuple(x_ref.shape):
        raise ValueError(
            f"mean_vol shape mismatch: {tuple(t.shape)} vs input {tuple(x_ref.shape)} "
            f"(file: {mean_vol_path})"
        )
    return t.contiguous()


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
    parser.add_argument("--write_saliency_to_db", action="store_true", default=False,
                        help="Also write saliency.npy + saliency.nii.gz into subject folder under saliency_db_root.")
    parser.add_argument("--saliency_db_root", type=str, default=SALIENCY_DB_ROOT_DEFAULT,
                        help="DB root used when --write_saliency_to_db is set.")
    parser.add_argument("--true_age", type=float, default=None)
    parser.add_argument("--title_prefix", type=str, default="Guided Backprop")
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--target_spacing", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    parser.add_argument("--roi_size", type=int, nargs=3, default=(160, 192, 160))

    parser.add_argument("--num_slices", type=int, default=12)
    parser.add_argument("--drop_edge_slices", type=int, default=2,
                        help="Drop this many slices at both ends after auto slice selection.")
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
    parser.add_argument("--ig_baseline", type=str, default="zero",
                        choices=["zero", "min", "mean_constant", "mean", "smooth"],
                        help="Baseline type for Integrated Gradients.")
    parser.add_argument("--ig_blur_sigma", type=float, default=6.0,
                        help="Gaussian sigma for ig_baseline=smooth.")
    parser.add_argument("--ig_mean_vol_path", type=str, default=None,
                        help="Path to dataset mean volume (.npy) used when ig_baseline=mean. "
                             "If omitted, infer from ckpt/db.")
    parser.add_argument("--ig_use_guided_relu", action="store_true", default=False,
                        help="If set, IG will also use guided-ReLU gradients (default: false).")
    parser.add_argument("--normalize_sum1", action="store_true", default=True,
                        help="Normalize each saliency volume to probability style mass (sum=1 for magnitude).")
    parser.add_argument("--no_normalize_sum1", action="store_false", dest="normalize_sum1",
                        help="Disable saliency sum normalization.")
    parser.add_argument("--clip_percentile", type=float, default=99.5,
                        help="Percentile clipping for visualization (e.g., 99.5).")
    parser.add_argument("--sparsify_percentile", type=float, default=None,
                        help="Optional hard sparsification percentile for display only (e.g., 99.9).")
    parser.add_argument("--export_signed", action="store_true", default=True,
                        help="Also export signed saliency map with diverging colormap.")
    parser.add_argument("--no_export_signed", action="store_false", dest="export_signed",
                        help="Disable signed saliency export.")
    parser.add_argument("--signed_cmap", type=str, default="coolwarm",
                        help="Colormap for signed saliency visualization.")
    parser.add_argument("--signed_vmin", type=float, default=None,
                        help="Fixed signed vmin. If omitted, uses -signed_vmax.")
    parser.add_argument("--signed_vmax", type=float, default=None,
                        help="Fixed signed vmax.")
    parser.add_argument("--shared_vmax_methods", type=str, default=None,
                        help="Comma-separated methods (gb,smoothgrad,ig) to derive shared vmax by max pXX.")

    parser.add_argument("--mask_inside_brain", action="store_true", default=True)
    parser.add_argument("--no_mask_inside_brain", action="store_false", dest="mask_inside_brain")
    parser.add_argument("--brain_mask_mode", type=str, default="minmax", choices=["minmax", "nonzero"],
                        help="Brain mask mode used when --mask_inside_brain is enabled.")
    parser.add_argument("--brain_mask_thr", type=float, default=0.05,
                        help="Threshold used when brain_mask_mode=minmax.")
    parser.add_argument("--brain_mask_eps", type=float, default=1e-8,
                        help="Epsilon used when brain_mask_mode=nonzero (abs(x) > eps).")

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
    view_names = parse_view_list(args.view)
    if args.sparsify_percentile is not None:
        if not (0.0 <= float(args.sparsify_percentile) <= 100.0):
            raise ValueError("sparsify_percentile must be in [0, 100]")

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

    shared_methods = parse_method_list(args.shared_vmax_methods)
    ig_mean_vol_path_resolved = None
    ig_mean_vol_tensor = None
    need_ig_mean = (
        args.ig_baseline == "mean" and (args.explain_method == "ig" or ("ig" in shared_methods))
    )
    if need_ig_mean:
        ig_mean_vol_path_resolved = args.ig_mean_vol_path or infer_default_mean_vol_path(args.ckpt)
        ig_mean_vol_tensor = load_mean_vol_as_baseline_tensor(ig_mean_vol_path_resolved, x_ref=x)
        print("[INFO] ig mean volume path:", ig_mean_vol_path_resolved)
        print("[INFO] ig mean volume shape:", tuple(ig_mean_vol_tensor.shape))

    vol_DHW = x.detach().squeeze(0).squeeze(0).cpu().numpy()
    pred_norm, sal_signed_DHW, sal_mag_DHW = compute_saliency_from_input(
        model=model,
        x_in=x,
        explain_method=args.explain_method,
        smoothgrad_samples=args.smoothgrad_samples,
        smoothgrad_noise_std=args.smoothgrad_noise_std,
        ig_steps=args.ig_steps,
        ig_baseline=args.ig_baseline,
        ig_blur_sigma=args.ig_blur_sigma,
        ig_mean_vol_tensor=ig_mean_vol_tensor,
    )

    brain_mask = None
    if args.mask_inside_brain:
        brain_mask = build_brain_mask(
            vol_DHW=vol_DHW,
            mode=str(args.brain_mask_mode),
            minmax_thr=float(args.brain_mask_thr),
            nonzero_eps=float(args.brain_mask_eps),
        )
        sal_signed_DHW = sal_signed_DHW * brain_mask
        sal_mag_DHW = sal_mag_DHW * brain_mask

    saliency_name_tag = "non0" if (args.mask_inside_brain and args.brain_mask_mode == "nonzero") else None

    if args.normalize_sum1:
        sal_signed_DHW, sal_mag_DHW = normalize_maps_sum1(sal_signed_DHW, sal_mag_DHW)

    if args.write_saliency_to_db:
        roi_dir = infer_roi_dir_from_input(args.input, args.saliency_db_root)
        os.makedirs(roi_dir, exist_ok=True)
        db_base = "saliency"
        if saliency_name_tag is not None:
            db_base = f"{db_base}_{saliency_name_tag}"
        out_db_npy = os.path.join(roi_dir, f"{db_base}.npy")
        out_db_nii = os.path.join(roi_dir, f"{db_base}.nii.gz")
        save_volume_npy_and_nii_ras(sal_mag_DHW, out_db_npy, out_db_nii)
        print("[INFO] out_db_saliency_npy:", out_db_npy)
        print("[INFO] out_db_saliency_nii:", out_db_nii)

    shared_mag_vmax = None
    shared_signed_vmax = None
    if len(shared_methods) > 0:
        method_maps = {
            args.explain_method: (sal_signed_DHW, sal_mag_DHW)
        }
        for m in shared_methods:
            if m in method_maps:
                continue
            _, s_signed_i, s_mag_i = compute_saliency_from_input(
                model=model,
                x_in=x,
                explain_method=m,
                smoothgrad_samples=args.smoothgrad_samples,
                smoothgrad_noise_std=args.smoothgrad_noise_std,
                ig_steps=args.ig_steps,
                ig_baseline=args.ig_baseline,
                ig_blur_sigma=args.ig_blur_sigma,
                ig_mean_vol_tensor=ig_mean_vol_tensor,
            )
            if args.mask_inside_brain:
                s_signed_i = s_signed_i * brain_mask
                s_mag_i = s_mag_i * brain_mask
            if args.normalize_sum1:
                s_signed_i, s_mag_i = normalize_maps_sum1(s_signed_i, s_mag_i)
            method_maps[m] = (s_signed_i, s_mag_i)

        shared_mag_vmax = max(
            float(np.percentile(method_maps[m][1], args.clip_percentile))
            for m in shared_methods
        )
        shared_signed_vmax = max(
            float(np.percentile(np.abs(method_maps[m][0]), args.clip_percentile))
            for m in shared_methods
        )

    sal_mag_vis_DHW, mag_clip_val = clip_magnitude_map(sal_mag_DHW, percentile=args.clip_percentile)
    sal_signed_vis_DHW, signed_clip_val = clip_signed_map(sal_signed_DHW, percentile=args.clip_percentile)
    mag_sparse_thr = None
    signed_sparse_thr = None
    if args.sparsify_percentile is not None:
        sal_mag_vis_DHW, mag_sparse_thr = sparsify_magnitude_map(
            sal_mag_vis_DHW, percentile=float(args.sparsify_percentile)
        )
        sal_signed_vis_DHW, signed_sparse_thr = sparsify_signed_map(
            sal_signed_vis_DHW, percentile=float(args.sparsify_percentile)
        )

    mag_vmin_plot = 0.0 if args.vmin is None else float(args.vmin)
    mag_vmax_plot = (
        float(args.vmax) if args.vmax is not None
        else (shared_mag_vmax if shared_mag_vmax is not None else None)
    )
    signed_vmax_plot = (
        float(args.signed_vmax) if args.signed_vmax is not None
        else (shared_signed_vmax if shared_signed_vmax is not None else None)
    )
    signed_vmin_plot = (
        float(args.signed_vmin) if args.signed_vmin is not None
        else (-signed_vmax_plot if signed_vmax_plot is not None else None)
    )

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
    print("[INFO] drop_edge_slices:", args.drop_edge_slices)
    print("[INFO] train dataset:", train_ds)
    print("[INFO] input dataset:", input_ds)
    print("[INFO] output dataset dir:", input_ds_dir)
    print("[INFO] saliency_root:", args.saliency_root)
    print("[INFO] export_saliency_npy:", args.export_saliency_npy)
    print("[INFO] write_saliency_to_db:", args.write_saliency_to_db)
    if args.write_saliency_to_db:
        print("[INFO] saliency_db_root:", args.saliency_db_root)
    print("[INFO] explain method:", args.explain_method)
    print("[INFO] brain_mask_mode:", args.brain_mask_mode)
    print("[INFO] brain_mask_thr:", args.brain_mask_thr)
    print("[INFO] brain_mask_eps:", args.brain_mask_eps)
    print("[INFO] normalize_sum1:", args.normalize_sum1)
    print("[INFO] clip_percentile:", args.clip_percentile)
    print("[INFO] sparsify_percentile:", args.sparsify_percentile)
    print("[INFO] clip caps:", {"magnitude": mag_clip_val, "signed_abs": signed_clip_val})
    if mag_sparse_thr is not None or signed_sparse_thr is not None:
        print("[INFO] sparsify thresholds:", {"magnitude": mag_sparse_thr, "signed_abs": signed_sparse_thr})
    if args.explain_method == "smoothgrad":
        print("[INFO] smoothgrad:", {"samples": args.smoothgrad_samples, "noise_std": args.smoothgrad_noise_std})
    if args.explain_method == "ig":
        print(
            "[INFO] ig:",
            {
                "steps": args.ig_steps,
                "baseline": args.ig_baseline,
                "blur_sigma": args.ig_blur_sigma,
                "mean_vol_path": ig_mean_vol_path_resolved,
                "use_guided_relu": args.ig_use_guided_relu,
            },
        )
    if shared_mag_vmax is not None or shared_signed_vmax is not None:
        print(
            "[INFO] shared vmax from methods:",
            {
                "methods": shared_methods,
                "magnitude_vmax": shared_mag_vmax,
                "signed_abs_vmax": shared_signed_vmax,
            },
        )

    if args.export_saliency_npy:
        out_name_with_age = add_age_prefix_to_filename(os.path.basename(args.out_png), age_for_name)
        if saliency_name_tag is not None:
            out_name_with_age = add_suffix_before_ext(out_name_with_age, f"_{saliency_name_tag}")
        out_sal_mag_npy = os.path.join(
            sal_out_dir,
            os.path.splitext(out_name_with_age)[0] + ".npy"
        )
        out_sal_mag_nii = os.path.splitext(out_sal_mag_npy)[0] + ".nii.gz"
        save_volume_npy_and_nii_ras(sal_mag_DHW, out_sal_mag_npy, out_sal_mag_nii)
        print("[INFO] out_saliency_npy:", out_sal_mag_npy)
        print("[INFO] out_saliency_nii:", out_sal_mag_nii)
        if args.export_signed:
            out_sal_signed_npy = add_suffix_before_ext(out_sal_mag_npy, "_signed")
            out_sal_signed_nii = out_sal_mag_nii.replace(".nii.gz", "_signed.nii.gz")
            save_volume_npy_and_nii_ras(sal_signed_DHW, out_sal_signed_npy, out_sal_signed_nii)
            print("[INFO] out_saliency_signed_npy:", out_sal_signed_npy)
            print("[INFO] out_saliency_signed_nii:", out_sal_signed_nii)

    pred_flip_norm = None
    sal_flip_back_signed_DHW = None
    sal_flip_back_mag_DHW = None
    sal_flip_back_mag_vis_DHW = None
    sal_abs_diff_mag_vis_DHW = None
    flip_metrics_base = None
    if args.export_flip_test:
        flip_dim = 2 + int(args.flip_axis)  # x tensor is B,C,D,H,W; (x,y,z) maps to (2,3,4)
        x_flip = torch.flip(x.detach(), dims=[flip_dim]).contiguous()
        pred_flip_norm, sal_flip_signed_DHW, sal_flip_mag_DHW = compute_saliency_from_input(
            model=model,
            x_in=x_flip,
            explain_method=args.explain_method,
            smoothgrad_samples=args.smoothgrad_samples,
            smoothgrad_noise_std=args.smoothgrad_noise_std,
            ig_steps=args.ig_steps,
            ig_baseline=args.ig_baseline,
            ig_blur_sigma=args.ig_blur_sigma,
            ig_mean_vol_tensor=ig_mean_vol_tensor,
        )
        sal_flip_back_signed_DHW = np.flip(sal_flip_signed_DHW, axis=int(args.flip_axis))
        sal_flip_back_mag_DHW = np.flip(sal_flip_mag_DHW, axis=int(args.flip_axis))
        if args.mask_inside_brain:
            sal_flip_back_signed_DHW = sal_flip_back_signed_DHW * brain_mask
            sal_flip_back_mag_DHW = sal_flip_back_mag_DHW * brain_mask
        if args.normalize_sum1:
            sal_flip_back_signed_DHW, sal_flip_back_mag_DHW = normalize_maps_sum1(
                sal_flip_back_signed_DHW, sal_flip_back_mag_DHW
            )

        metrics = compute_similarity_metrics(sal_mag_DHW, sal_flip_back_mag_DHW, flip_axis=args.flip_axis)
        signed_metrics = compute_similarity_metrics(sal_signed_DHW, sal_flip_back_signed_DHW, flip_axis=args.flip_axis)
        metrics["flip_axis_xyz"] = int(args.flip_axis)
        metrics["explain_method"] = args.explain_method
        metrics["normalize_sum1"] = bool(args.normalize_sum1)
        metrics["clip_percentile"] = float(args.clip_percentile)
        if args.explain_method == "smoothgrad":
            metrics["smoothgrad_samples"] = int(args.smoothgrad_samples)
            metrics["smoothgrad_noise_std"] = float(args.smoothgrad_noise_std)
        if args.explain_method == "ig":
            metrics["ig_steps"] = int(args.ig_steps)
            metrics["ig_baseline"] = str(args.ig_baseline)
            metrics["ig_blur_sigma"] = float(args.ig_blur_sigma)
            metrics["ig_mean_vol_path"] = ig_mean_vol_path_resolved
            metrics["ig_use_guided_relu"] = bool(args.ig_use_guided_relu)
        for k, v in signed_metrics.items():
            metrics[f"signed_{k}"] = v
        metrics["pred_norm_orig"] = float(pred_norm)
        metrics["pred_norm_flip_input"] = float(pred_flip_norm)
        if age_mean is not None and age_std is not None:
            metrics["pred_year_orig"] = float(pred_norm * float(age_std) + float(age_mean))
            metrics["pred_year_flip_input"] = float(pred_flip_norm * float(age_std) + float(age_mean))
        flip_metrics_base = metrics

        sal_flip_back_mag_vis_DHW, _ = clip_magnitude_map(sal_flip_back_mag_DHW, percentile=args.clip_percentile)
        sal_abs_diff_mag_DHW = np.abs(sal_mag_DHW - sal_flip_back_mag_DHW)
        sal_abs_diff_mag_vis_DHW, _ = clip_magnitude_map(sal_abs_diff_mag_DHW, percentile=args.clip_percentile)

    for view_name in view_names:
        panels_mag = build_view_panels(
            vol_DHW, sal_mag_vis_DHW, view=view_name, num_slices=args.num_slices,
            drop_edge_slices=args.drop_edge_slices,
        )
        panels_signed = build_view_panels(
            vol_DHW, sal_signed_vis_DHW, view=view_name, num_slices=args.num_slices,
            drop_edge_slices=args.drop_edge_slices,
        )
        view_short = VIEW_TO_SHORT[view_name]
        title = f"{args.title_prefix} ({view_short}, {args.explain_method}) | Age: {age_str}, {pred_str}"
        out_name_with_age_view = add_age_view_prefix_to_filename(
            os.path.basename(args.out_png), age_for_name, view_name
        )
        if saliency_name_tag is not None:
            out_name_with_age_view = add_suffix_before_ext(out_name_with_age_view, f"_{saliency_name_tag}")
        out_png_final = os.path.join(out_dir, out_name_with_age_view)

        print("[INFO] view:", view_name, f"({view_short})")
        print("[INFO] panels:", len(panels_mag))
        print("[INFO] out:", out_png_final)

        plot_overlay_grid(
            panels=panels_mag,
            out_png=out_png_final,
            title=title,
            alpha=args.alpha,
            gamma=args.gamma,
            saliency_scale=args.saliency_scale,
            per_slice_norm=False,
            vmin=mag_vmin_plot,
            vmax=mag_vmax_plot,
        )

        if args.export_signed:
            out_png_signed = add_suffix_before_ext(out_png_final, "_signed")
            print("[INFO] out_signed:", out_png_signed)
            plot_overlay_grid_signed(
                panels=panels_signed,
                out_png=out_png_signed,
                title=f"{title} | signed",
                alpha=args.alpha,
                gamma=args.gamma,
                saliency_scale=args.saliency_scale,
                per_slice_norm=False,
                vmin=signed_vmin_plot,
                vmax=signed_vmax_plot,
                cmap=args.signed_cmap,
            )

        if not args.export_flip_test:
            continue

        metrics_view = dict(flip_metrics_base)
        metrics_view["view"] = view_name
        out_flip_json = args.flip_metrics_json
        if out_flip_json is None:
            out_flip_json = add_suffix_before_ext(out_png_final, "_fliptest_metrics")
            out_flip_json = os.path.splitext(out_flip_json)[0] + ".json"
        elif len(view_names) > 1:
            out_flip_json = add_suffix_before_ext(out_flip_json, f"_{view_short}")
        os.makedirs(os.path.dirname(out_flip_json) or ".", exist_ok=True)
        with open(out_flip_json, "w") as f:
            json.dump(metrics_view, f, indent=2)
        print("[INFO] out_flip_metrics:", out_flip_json)
        print("[INFO] flip_metrics:", metrics_view)

        slice_ids = [p[1] for p in panels_mag]
        panels_flip_back = build_view_panels(
            vol_DHW=vol_DHW,
            sal_DHW=sal_flip_back_mag_vis_DHW,
            view=view_name,
            num_slices=args.num_slices,
            slices=slice_ids,
        )
        panels_abs_diff = build_view_panels(
            vol_DHW=vol_DHW,
            sal_DHW=sal_abs_diff_mag_vis_DHW,
            view=view_name,
            num_slices=args.num_slices,
            slices=slice_ids,
        )
        out_png_fliptest = add_suffix_before_ext(out_png_final, "_fliptest")
        print("[INFO] out_flip_test:", out_png_fliptest)
        plot_flip_consistency_grid(
            panels_orig=panels_mag,
            panels_flip_back=panels_flip_back,
            panels_abs_diff=panels_abs_diff,
            out_png=out_png_fliptest,
            title=title,
            alpha=args.alpha,
            gamma=args.gamma,
            saliency_scale=args.saliency_scale,
            per_slice_norm=False,
            vmin=mag_vmin_plot,
            vmax=mag_vmax_plot,
        )

    print("[DONE]")


if __name__ == "__main__":
    main()
