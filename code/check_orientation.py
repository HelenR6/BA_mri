#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import argparse

PRIORITY_BASENAMES = [
    "sub-101942030871_preproc-quasiraw_T1w.npy",
    "sub-100263562592_preproc-quasiraw_T1w.npy",
]


def normalize_img(x):
    x = x.astype(np.float32)
    x = x - np.nanmin(x)
    mx = np.nanmax(x)
    if mx > 0:
        x = x / mx
    return x


def to_3d(vol: np.ndarray) -> np.ndarray:
    """
    Convert volume to (H, W, D).
    Accepts:
      - (H, W, D)
      - (1, H, W, D)
      - (1, 1, H, W, D)
      - (B, C, H, W, D) where B/C might be 1
    """
    vol = np.asarray(vol)

    # remove singleton dims first
    vol_s = np.squeeze(vol)

    if vol_s.ndim != 3:
        raise ValueError(f"After squeeze, expected 3D (H,W,D), got shape {vol_s.shape} from original {vol.shape}")

    return vol_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw.csv")
    parser.add_argument("--num_samples", type=int, default=6)
    parser.add_argument("--out_png", type=str, default="orientation_projection_check.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)

    df = pd.read_csv(args.csv)
    if "path" not in df.columns:
        raise ValueError(f"CSV missing 'path' column. Got columns: {list(df.columns)}")

    paths = df["path"].dropna().tolist()
    if len(paths) == 0:
        raise ValueError("No paths found in CSV 'path' column.")

    n = min(args.num_samples, len(paths))
    path_by_name = {os.path.basename(p): p for p in paths}
    priority_paths = [path_by_name[name] for name in PRIORITY_BASENAMES if name in path_by_name]
    remaining_paths = [p for p in paths if os.path.basename(p) not in PRIORITY_BASENAMES]

    sampled_paths = priority_paths[:n]
    if len(sampled_paths) < n:
        need = n - len(sampled_paths)
        sampled_paths.extend(random.sample(remaining_paths, need))

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    shown = 0
    for i, path in enumerate(sampled_paths):
        if not os.path.exists(path):
            print(f"Skip missing file: {path}")
            # leave row blank
            for j in range(3):
                axes[i, j].axis("off")
                axes[i, j].set_title("missing")
            continue

        vol_raw = np.load(path)
        print(f"Loaded: {os.path.basename(path)}")
        print(f"Shape: {vol_raw.shape}")

        try:
            vol = to_3d(vol_raw)  # (H, W, D)
        except Exception as e:
            print(f"Skip unreadable/unsupported shape: {path} ({e})")
            for j in range(3):
                axes[i, j].axis("off")
                axes[i, j].set_title("bad shape")
            continue

        # projections -> 2D images
        proj_x = normalize_img(vol.mean(axis=0))  # (W, D)
        proj_y = normalize_img(vol.mean(axis=1))  # (H, D)
        proj_z = normalize_img(vol.mean(axis=2))  # (H, W)

        axes[i, 0].imshow(proj_x, cmap="gray", aspect="auto")
        axes[i, 0].set_title("mean(axis=0)")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(proj_y, cmap="gray", aspect="auto")
        axes[i, 1].set_title("mean(axis=1)")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(proj_z, cmap="gray", aspect="auto")
        axes[i, 2].set_title("mean(axis=2)")
        axes[i, 2].axis("off")

        shown += 1

    plt.tight_layout()
    plt.savefig(args.out_png, dpi=200)
    print(f"\nSaved projection figure to: {args.out_png}")
    print(f"Rendered {shown}/{n} samples.")


if __name__ == "__main__":
    main()
