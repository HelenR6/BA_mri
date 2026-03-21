#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Paper-aligned training script for brain-age DenseNet169.

Design goals (aligned to Nature npj Digital Medicine paper s41514-025-00260-x):
- Modified DenseNet169 with LeakyReLU
- Remove the last transition layer before the final dense block
- Paper-like option for input size 80x120x40; BHB-safe defaults use 160x192x160
- Regression loss: MSE
- Optimizer: Adam (beta2=0.99)
- BHB-safe defaults: age standardization + small batch + gradient accumulation

This script is intentionally independent from new_train_densenet169_BA_fmri.py.
"""

import os
import csv
import json
import time
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from monai.data import CacheDataset, Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    Spacingd,
    NormalizeIntensityd,
    ResizeWithPadOrCropd,
    RandFlipd,
    RandAffined,
    Lambdad,
)
from monai.networks.layers.factories import Conv, Pool
from monai.networks.layers.utils import get_act_layer, get_norm_layer
from monai.networks.nets.densenet import _DenseBlock, _Transition
from monai.utils import set_determinism


DB_CFG = {
    "bhb_quasiraw": {
        "format": "npy_vol",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw.csv",
        "val_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv",
    },
    "bhb_quasiraw_balanced": {
        "format": "npy_vol",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced.csv",
        "val_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced.csv",
    },
    "bhb_quasiraw_balanced_all": {
        "format": "npy_vol",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all.csv",
        "val_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all.csv",
    },
    "bhb_quasiraw_balanced_all_6_35": {
        "format": "npy_vol",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all_6_35.csv",
        "val_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all_6_35.csv",
    },
    "bhb_quasiraw_balanced_all_35_70": {
        "format": "npy_vol",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all_35_70.csv",
        "val_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all_35_70.csv",
    },
    "hcp_aging_nii": {
        "format": "nifti",
        "split": "predefined",
        "train_csv": "/home/yren/data/BA_fmri/hcp_aging/labels_nii_train.csv",
        "val_csv": "/home/yren/data/BA_fmri/hcp_aging/labels_nii_val.csv",
    },
}


@dataclass
class CFG:
    out_dir: str = "./analysis_paper_aligned"
    seed: int = 42

    # Data
    num_workers: int = 4
    use_cache: bool = True
    cache_rate: float = 1.0
    max_age: float = 95.0
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    input_size: Tuple[int, int, int] = (160, 192, 160)

    # Train (BHB-compatible defaults while keeping paper-style architecture/loss)
    epochs: int = 80
    batch_size: int = 2
    grad_accum: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.99
    amp: bool = True
    early_stop_patience: int = 10
    lr_patience: int = 8
    lr_factor: float = 0.5

    # Model
    dropout: float = 0.0
    leakyrelu_slope: float = 0.01
    remove_last_transition: bool = True

    # Optional paper-inspired simulation of sparse 2D clinical acquisition
    simulate_clinical_2d: bool = False
    sparse_stride: int = 5
    sparse_axis: int = 2  # 0/1/2 for D/H/W


def with_db_prefix(db: str, filename: str) -> str:
    base = os.path.basename(filename)
    if base.startswith(f"{db}_"):
        return filename
    return f"{db}_{filename}"


def read_labels_csv(csv_path: str, max_age: Optional[float]) -> List[Dict]:
    items: List[Dict] = []
    dropped = 0
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if "path" not in reader.fieldnames or "age" not in reader.fieldnames:
            raise ValueError(f"CSV must contain columns path, age: {csv_path}")
        for row in reader:
            p = row["path"].strip()
            age = float(row["age"])
            if max_age is not None and age >= max_age:
                dropped += 1
                continue
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing file: {p}")
            items.append({"image": p, "age": age})
    print(f"[INFO] Loaded {len(items)} from {csv_path} (dropped={dropped})")
    if len(items) == 0:
        raise ValueError(f"No valid samples in {csv_path}")
    return items


class AgeStandardizer:
    def __init__(self, ages: List[float]):
        arr = np.asarray(ages, dtype=np.float32)
        self.mean = float(arr.mean())
        self.std = float(arr.std() + 1e-8)

    def norm(self, x: float) -> float:
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


def simulate_sparse_2d_and_interpolate(x: np.ndarray, stride: int = 5, axis: int = 2) -> np.ndarray:
    """
    Simulate sparse-slice acquisition on one spatial axis and interpolate back.
    Input x is expected to be (C, D, H, W).
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4:
        return arr
    spatial_axis = int(axis)
    if spatial_axis < 0 or spatial_axis > 2:
        raise ValueError("sparse axis must be in {0,1,2}")

    t = torch.as_tensor(arr).unsqueeze(0)  # (1,C,D,H,W)
    full_size = t.shape[2:]
    dim = 2 + spatial_axis

    idx = [slice(None)] * 5
    idx[dim] = slice(0, full_size[spatial_axis], max(1, int(stride)))
    sparse = t[tuple(idx)]
    up = F.interpolate(sparse, size=full_size, mode="trilinear", align_corners=False)
    return up.squeeze(0).cpu().numpy()


def make_transforms(cfg: CFG, train: bool, data_format: str):
    act_train = [
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
        RandAffined(
            keys=["image"],
            prob=0.5,
            rotate_range=(0.08, 0.08, 0.08),
            translate_range=(4, 4, 2),
            scale_range=(0.05, 0.05, 0.05),
            mode="bilinear",
            padding_mode="border",
        ),
    ] if train else []

    sparse_tf = []
    if cfg.simulate_clinical_2d:
        sparse_tf.append(
            Lambdad(
                keys=["image"],
                func=lambda x: simulate_sparse_2d_and_interpolate(
                    x, stride=cfg.sparse_stride, axis=cfg.sparse_axis
                ),
            )
        )

    if data_format == "npy_vol":
        base = [
            LoadImaged(keys=["image"], reader="NumpyReader"),
            Lambdad(keys=["image"], func=lambda x: x[0]),  # (1,1,D,H,W) -> (1,D,H,W)
            EnsureTyped(keys=["image"], dtype=torch.float32),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ResizeWithPadOrCropd(keys=["image"], spatial_size=cfg.input_size),
        ]
        return Compose(base + sparse_tf + act_train)

    # nifti/mgz branch
    base = [
        LoadImaged(keys=["image"], reader="NibabelReader"),
        EnsureChannelFirstd(keys=["image"]),
        EnsureTyped(keys=["image"], dtype=torch.float32),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        ResizeWithPadOrCropd(keys=["image"], spatial_size=cfg.input_size),
    ]
    return Compose(base + sparse_tf + act_train)


class ModifiedDenseNet169Paper(nn.Module):
    """
    DenseNet169-like network with:
    - LeakyReLU
    - Optional removal of last transition block (between block3 and block4)
    """

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 1,
        init_features: int = 64,
        growth_rate: int = 32,
        block_config: Tuple[int, int, int, int] = (6, 12, 32, 32),
        bn_size: int = 4,
        norm: str = "instance",
        dropout_prob: float = 0.0,
        leakyrelu_slope: float = 0.01,
        remove_last_transition: bool = True,
    ) -> None:
        super().__init__()

        act = ("leakyrelu", {"negative_slope": float(leakyrelu_slope), "inplace": True})
        conv_type = Conv[Conv.CONV, spatial_dims]
        pool_type = Pool[Pool.MAX, spatial_dims]
        avg_pool_type = Pool[Pool.ADAPTIVEAVG, spatial_dims]

        self.features = nn.Sequential()
        self.features.add_module(
            "stem_conv",
            conv_type(in_channels, init_features, kernel_size=7, stride=2, padding=3, bias=False),
        )
        self.features.add_module(
            "stem_norm",
            get_norm_layer(name=norm, spatial_dims=spatial_dims, channels=init_features),
        )
        self.features.add_module("stem_act", get_act_layer(name=act))
        self.features.add_module("stem_pool", pool_type(kernel_size=3, stride=2, padding=1))

        channels = init_features
        n_blocks = len(block_config)
        for i, n_layers in enumerate(block_config):
            block = _DenseBlock(
                spatial_dims=spatial_dims,
                layers=n_layers,
                in_channels=channels,
                bn_size=bn_size,
                growth_rate=growth_rate,
                dropout_prob=dropout_prob,
                act=act,
                norm=norm,
            )
            self.features.add_module(f"denseblock{i+1}", block)
            channels += n_layers * growth_rate

            is_last = i == (n_blocks - 1)
            if is_last:
                self.features.add_module(
                    "norm5",
                    get_norm_layer(name=norm, spatial_dims=spatial_dims, channels=channels),
                )
                continue

            # Remove only the last transition (between block3 and block4 in DenseNet169)
            is_last_transition = i == (n_blocks - 2)
            if remove_last_transition and is_last_transition:
                continue

            out_ch = channels // 2
            trans = _Transition(
                spatial_dims=spatial_dims,
                in_channels=channels,
                out_channels=out_ch,
                act=act,
                norm=norm,
            )
            self.features.add_module(f"transition{i+1}", trans)
            channels = out_ch

        self.class_layers = nn.Sequential(
            nn.Sequential(
                get_act_layer(name=act),
                avg_pool_type(1),
                nn.Flatten(1),
                nn.Linear(channels, out_channels),
            )
        )

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(torch.as_tensor(m.weight))
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm3d)):
                if m.weight is not None:
                    nn.init.constant_(torch.as_tensor(m.weight), 1)
                if m.bias is not None:
                    nn.init.constant_(torch.as_tensor(m.bias), 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(torch.as_tensor(m.bias), 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.class_layers(x)
        return x


@torch.no_grad()
def evaluate(model, loader, device, age_std: AgeStandardizer):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["age"].to(device).float().view(-1, 1)  # normalized
        p = model(x)
        ys.append(y.detach().cpu().numpy().reshape(-1))  # normalized
        ps.append(p.detach().cpu().numpy().reshape(-1))  # normalized

    y_true_norm = np.concatenate(ys, axis=0)
    y_pred_norm = np.concatenate(ps, axis=0)
    y_true_year = age_std.denorm(y_true_norm)
    y_pred_year = age_std.denorm(y_pred_norm)
    mse_year = float(np.mean((y_pred_year - y_true_year) ** 2))
    mae_year = float(np.mean(np.abs(y_pred_year - y_true_year)))
    return mse_year, mae_year, y_true_year, y_pred_year


def save_val_outputs(y_true, y_pred, pred_csv: str, bias_json: str):
    os.makedirs(os.path.dirname(pred_csv) or ".", exist_ok=True)
    with open(pred_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["y_true_year", "y_pred_year", "resid_year"])
        w.writeheader()
        for t, p in zip(y_true, y_pred):
            w.writerow({
                "y_true_year": float(t),
                "y_pred_year": float(p),
                "resid_year": float(p - t),
            })

    a, b = np.polyfit(y_true, y_pred, 1)
    resid = y_pred - y_true
    a_resid, _ = np.polyfit(y_true, resid, 1)
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if (y_true.std() > 1e-6 and y_pred.std() > 1e-6) else float("nan")
    stats = {
        "N": int(len(y_true)),
        "mse": float(np.mean((y_pred - y_true) ** 2)),
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "corr": corr,
        "a": float(a),
        "b": float(b),
        "resid_slope": float(a_resid),
    }
    with open(bias_json, "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def resolve_csvs(args) -> Tuple[str, str, str, str]:
    if args.db:
        if args.db not in DB_CFG:
            raise ValueError(f"Unknown db={args.db}. choices={sorted(DB_CFG.keys())}")
        cfg = DB_CFG[args.db]
        if cfg["split"] != "predefined":
            raise ValueError("Only predefined split is supported in this script.")
        return args.db, cfg["train_csv"], cfg["val_csv"], cfg["format"]

    if not args.train_csv or not args.val_csv:
        raise ValueError("Provide --db OR both --train_csv and --val_csv.")
    if not args.data_format:
        raise ValueError("When not using --db, you must provide --data_format.")
    db_name = args.name if args.name else "custom"
    return db_name, args.train_csv, args.val_csv, args.data_format


def main():
    parser = argparse.ArgumentParser(description="Paper-aligned DenseNet169 training for brain-age prediction.")
    parser.add_argument("--db", type=str, default=None, help=f"Dataset key from: {sorted(DB_CFG.keys())}")
    parser.add_argument("--name", type=str, default=None, help="Run name when using custom csv paths.")
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None)
    parser.add_argument("--data_format", type=str, default=None, choices=["npy_vol", "nifti", "mgz"])

    parser.add_argument("--out_dir", type=str, default="./analysis_paper_aligned")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience.")
    parser.add_argument("--lr_patience", type=int, default=8, help="LR scheduler patience.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--max_age", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--leakyrelu_slope", type=float, default=0.01)
    parser.add_argument("--keep_last_transition", action="store_true")
    parser.add_argument("--simulate_clinical_2d", action="store_true")
    parser.add_argument("--sparse_stride", type=int, default=5)
    parser.add_argument("--sparse_axis", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--input_size", type=int, nargs=3, default=(160, 192, 160))
    args = parser.parse_args()

    cfg = CFG()
    cfg.out_dir = args.out_dir
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.grad_accum = max(1, int(args.grad_accum))
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.beta1 = args.beta1
    cfg.beta2 = args.beta2
    cfg.early_stop_patience = args.patience
    cfg.lr_patience = args.lr_patience
    cfg.num_workers = args.num_workers
    cfg.amp = not args.no_amp
    cfg.use_cache = not args.no_cache
    cfg.max_age = args.max_age
    cfg.dropout = args.dropout
    cfg.leakyrelu_slope = args.leakyrelu_slope
    cfg.remove_last_transition = not args.keep_last_transition
    cfg.simulate_clinical_2d = args.simulate_clinical_2d
    cfg.sparse_stride = args.sparse_stride
    cfg.sparse_axis = args.sparse_axis
    cfg.input_size = tuple(args.input_size)

    db, train_csv, val_csv, data_format = resolve_csvs(args)
    out_dir = os.path.join(cfg.out_dir, db)
    os.makedirs(out_dir, exist_ok=True)

    ckpt_path = os.path.join(out_dir, with_db_prefix(db, "best.pt"))
    pred_csv = os.path.join(out_dir, with_db_prefix(db, "val_predictions.csv"))
    bias_json = os.path.join(out_dir, with_db_prefix(db, "val_bias.json"))
    age_std_json = os.path.join(out_dir, with_db_prefix(db, "age_standardizer.json"))
    cfg_json = os.path.join(out_dir, with_db_prefix(db, "paper_aligned_cfg.json"))

    set_determinism(seed=cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device)
    print("[INFO] db:", db)
    print("[INFO] train_csv:", train_csv)
    print("[INFO] val_csv:", val_csv)
    print("[INFO] data_format:", data_format)
    print("[INFO] out_dir:", out_dir)

    train_items = read_labels_csv(train_csv, max_age=cfg.max_age)
    val_items = read_labels_csv(val_csv, max_age=cfg.max_age)

    age_std = AgeStandardizer([it["age"] for it in train_items])
    with open(age_std_json, "w") as f:
        json.dump({"mean": age_std.mean, "std": age_std.std}, f, indent=2)
    print(f"[INFO] saved age standardizer: {age_std_json}")

    for it in train_items:
        it["age"] = float(age_std.norm(it["age"]))
    for it in val_items:
        it["age"] = float(age_std.norm(it["age"]))

    train_tf = make_transforms(cfg, train=True, data_format=data_format)
    val_tf = make_transforms(cfg, train=False, data_format=data_format)

    if cfg.use_cache:
        train_ds = CacheDataset(
            data=train_items,
            transform=train_tf,
            cache_rate=cfg.cache_rate,
            num_workers=cfg.num_workers,
        )
        val_ds = CacheDataset(
            data=val_items,
            transform=val_tf,
            cache_rate=min(cfg.cache_rate, 0.5),
            num_workers=cfg.num_workers,
        )
    else:
        train_ds = Dataset(data=train_items, transform=train_tf)
        val_ds = Dataset(data=val_items, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=False,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, min(cfg.batch_size, 8)),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=False,
        persistent_workers=cfg.num_workers > 0,
    )

    model = ModifiedDenseNet169Paper(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        norm="instance",
        dropout_prob=cfg.dropout,
        leakyrelu_slope=cfg.leakyrelu_slope,
        remove_last_transition=cfg.remove_last_transition,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.lr_factor,
        patience=cfg.lr_patience,
    )
    loss_fn = torch.nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    with open(cfg_json, "w") as f:
        json.dump({
            **cfg.__dict__,
            "db": db,
            "train_csv": train_csv,
            "val_csv": val_csv,
            "data_format": data_format,
            "age_mean_train": age_std.mean,
            "age_std_train": age_std.std,
        }, f, indent=2)
    print(f"[INFO] saved config: {cfg_json}")

    best_val_mse = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        train_loss_sum = 0.0  # normalized-age MSE
        train_n = 0

        optimizer.zero_grad(set_to_none=True)
        num_steps = 0
        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["age"].to(device).float().view(-1, 1)  # normalized

            with torch.cuda.amp.autocast(enabled=cfg.amp):
                pred = model(x)
                loss = loss_fn(pred, y) / cfg.grad_accum
            scaler.scale(loss).backward()
            num_steps = step

            if step % cfg.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss_sum += float(loss.detach().item()) * y.shape[0] * cfg.grad_accum
            train_n += y.shape[0]

        if num_steps > 0 and (num_steps % cfg.grad_accum != 0):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        train_mse = train_loss_sum / max(1, train_n)
        val_mse, val_mae, y_true, y_pred = evaluate(model, val_loader, device, age_std=age_std)
        scheduler.step(val_mse)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_MSE(norm)={train_mse:.4f} | val_MSE(year^2)={val_mse:.4f} | val_MAE(year)={val_mae:.4f} | "
            f"lr={lr_now:.2e} | time={dt:.1f}s"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            epochs_no_improve = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_val_mse": best_val_mse,
                    "cfg": cfg.__dict__,
                    "age_mean": age_std.mean,
                    "age_std": age_std.std,
                },
                ckpt_path,
            )
            stats = save_val_outputs(y_true, y_pred, pred_csv, bias_json)
            print(f"  [BEST] saved: {ckpt_path} | val_MSE={best_val_mse:.4f}")
            print(f"  [BEST] val stats: {stats}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stop_patience:
                print(f"[EARLY STOP] no val MSE improvement for {cfg.early_stop_patience} epochs.")
                break

    print("[DONE]")
    print("[INFO] outputs:")
    print("  ckpt:", ckpt_path)
    print("  val_pred:", pred_csv)
    print("  val_bias:", bias_json)
    print("  age_std:", age_std_json)
    print("  cfg:", cfg_json)


if __name__ == "__main__":
    main()
