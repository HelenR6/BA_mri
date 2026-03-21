#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import math
import json
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import argparse
import sys
import subprocess

import numpy as np
import torch
import torch.nn as nn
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
    ScaleIntensityRanged,
    CropForegroundd,
    SpatialPadd,
    RandSpatialCropd,
    RandFlipd,
    RandAffined,
    Lambdad,
    ResizeWithPadOrCropd
)
from monai.networks.nets import DenseNet
from monai.utils import set_determinism


# -----------------------------
# DB -> CSV mapping (EDIT HERE)
# -----------------------------
DB_TO_CSV = {
    "hcp_aging": "/home/yren/data/BA_fmri/hcp_aging/labels.csv",
    "hcp_aging_nii": "/home/yren/data/BA_fmri/hcp_aging/labels_nii.csv",
    # "hcp_aging_40_70": "/home/yren/data/BA_fmri/hcp_aging/labels_40_70.csv",
    "quanta": "/home/yren/data/BA_fmri/quanta/labels.csv",
    # "quanta_40_70": "/home/yren/data/BA_fmri/quanta/labels_40_70.csv",
    "mix": "/home/yren/data/BA_fmri/mix/mix_quanta_hcp_aging.csv",
    # 以后你加新库就在这里加：
    # "mydb": "/path/to/mydb_labels.csv",
}

# -----------------------------
# DB config (EDIT HERE)
# -----------------------------
DB_CFG = {
    "hcp_aging": {
        "format": "mgz",  # nifti/mgz 都可以先统一叫 nifti（NibabelReader 能读 nii.gz / mgz）
        "labels_csv": "/home/yren/data/BA_fmri/hcp_aging/labels.csv",
        "split": "auto",    # auto => 用 val_ratio split
    },
    "hcp_aging_nii": {
        "format": "nifti",
        "labels_csv": "/home/yren/data/BA_fmri/hcp_aging/labels_nii.csv",
        "split": "auto",
    },
    "quanta": {
        "format": "mgz",
        "labels_csv": "/home/yren/data/BA_fmri/quanta/labels.csv",
        "split": "auto",
    },
    "mix": {
        "format": "mgz",
        "labels_csv": "/home/yren/data/BA_fmri/mix/mix_quanta_hcp_aging.csv",
        "split": "auto",
    },

    # ✅ BHB：你自己已经有 train/val（或 train/test）labels.csv
    "bhb_fsl": {
        "format": "npy",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_fsl.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_fsl.csv",   # 或 BHB_test，看你怎么定义 val
        "split": "predefined",
    },
    "bhb_quasiraw": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv",
        "split": "predefined",
    },
    "bhb_quasiraw_balanced": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced.csv",
        "split": "predefined",
    },
    "bhb_quasiraw_balanced_all": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all.csv",
        "val_orig_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv",
        "split": "predefined",
    },
        "bhb_quasiraw_balanced_all_6_18": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all_6_18.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all_6_18.csv",
        "split": "predefined",
    },
    "bhb_quasiraw_balanced_all_6_35": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all_6_35.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all_6_35.csv",
        "split": "predefined",
    },
        "bhb_quasiraw_balanced_all_35_70": {
        "format": "npy_vol",
        "train_csv": "/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw_balanced_all_35_70.csv",
        "val_csv":   "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced_all_35_70.csv",
        "split": "predefined",
    },
}


def with_db_prefix(db: str, filename: str) -> str:
    """Return '{db}_{filename}' unless filename already starts with '{db}_'."""
    base = os.path.basename(filename)
    if base.startswith(f"{db}_"):
        return filename
    return f"{db}_{filename}"


# -----------------------------
# Config
# -----------------------------
@dataclass
class CFG:
    labels_csv: str = ""  # will be set from DB_TO_CSV based on --db
    out_dir: str = "./analysis"
    seed: int = 42

    # Data
    val_ratio: float = 0.15
    num_workers: int = 4
    cache_rate: float = 1.0
    persistent_cache: bool = False
    max_age: float = 95.0

    # Preprocess
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    roi_size: Tuple[int, int, int] = (160, 192, 160)

    # Train
    epochs: int = 40 #80
    batch_size: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    grad_accum: int = 8
    max_grad_norm: float = 1.0
    use_cache: bool = True

    # Model
    dropout: float = 0.0


# -----------------------------
# Utils
# -----------------------------
def read_labels_csv(csv_path: str, max_age: float = None) -> List[Dict]:
    items = []
    dropped = 0

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if "path" not in reader.fieldnames or "age" not in reader.fieldnames:
            raise ValueError(f"CSV must have columns: path, age. Got: {reader.fieldnames}")

        for row in reader:
            p = row["path"].strip()
            age = float(row["age"])

            if max_age is not None and age >= max_age:
                dropped += 1
                continue

            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing file: {p}")

            items.append({"image": p, "age": age})

    print(f"[INFO] Loaded {len(items)} samples, dropped {dropped} (age >= {max_age})")
    if len(items) == 0:
        raise ValueError("No rows found after filtering")
    return items


def split_train_val(items: List[Dict], val_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    n_val = max(1, int(len(items) * val_ratio))
    val_idx = set(idx[:n_val])
    train = [items[i] for i in idx if i not in val_idx]
    val = [items[i] for i in idx if i in val_idx]
    return train, val


class AgeStandardizer:
    """z-score 标准化年龄，训练更稳；推理时可反标准化。"""
    def __init__(self, ages: List[float]):
        ages = np.asarray(ages, dtype=np.float32)
        self.mean = float(ages.mean())
        self.std = float(ages.std() + 1e-8)

    def norm(self, x: float) -> float:
        return (x - self.mean) / self.std

    def denorm(self, x: float) -> float:
        return x * self.std + self.mean


# def make_transforms(cfg: CFG, train: bool):
#     return Compose([
#         LoadImaged(keys=["image"], reader="NibabelReader"),
#         EnsureChannelFirstd(keys=["image"]),
#         EnsureTyped(keys=["image"]),
#         Orientationd(keys=["image"], axcodes="RAS"),
#         Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
#         NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
#         SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
#     ])

def make_transforms(cfg: CFG, train: bool, data_format: str):
    if data_format == "npy_vol":
        return Compose([
            LoadImaged(keys=["image"], reader="NumpyReader"),
            # (1,1,D,H,W) -> (1,D,H,W)
            Lambdad(keys=["image"], func=lambda x: x[0]),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            # SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
            ResizeWithPadOrCropd(keys=["image"], spatial_size=(182,218,182))
        ])

    # nifti/mgz
    # return Compose([
    #     LoadImaged(keys=["image"], reader="NibabelReader"),
    #     EnsureChannelFirstd(keys=["image"]),
    #     EnsureTyped(keys=["image"], dtype=torch.float32),
    #     Orientationd(keys=["image"], axcodes="RAS"),
    #     Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
    #     NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    #     SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
    #     # ResizeWithPadOrCropd(keys=["image"], spatial_size=(182,218,182))
    # ])
    #TODO: previous hpc and quanta models are trained with the above transformation, remove Spacingd and SpatialPadd for better performance
    return Compose([
        LoadImaged(keys=["image"], reader="NibabelReader"),
        EnsureChannelFirstd(keys=["image"]),
        EnsureTyped(keys=["image"], dtype=torch.float32),
        Orientationd(keys=["image"], axcodes="RAS"),
        # Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        # SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
        ResizeWithPadOrCropd(keys=["image"], spatial_size=(182,218,182))
    ])


def save_train_mean_volume(train_ds, out_npy: str, out_json: Optional[str] = None) -> str:
    """
    Compute dataset mean volume from transformed train dataset and save to .npy.
    The saved mean volume has the same tensor shape as one transformed sample["image"].
    """
    os.makedirs(os.path.dirname(out_npy) or ".", exist_ok=True)

    acc = None
    n = 0
    for i in range(len(train_ds)):
        sample = train_ds[i]
        img = sample["image"]
        if torch.is_tensor(img):
            arr = img.detach().cpu().numpy()
        else:
            arr = np.asarray(img)
        arr = arr.astype(np.float64, copy=False)

        if acc is None:
            acc = np.zeros_like(arr, dtype=np.float64)
        if acc.shape != arr.shape:
            raise ValueError(f"Inconsistent image shape at idx={i}: {arr.shape} vs {acc.shape}")

        acc += arr
        n += 1

    if n == 0:
        raise ValueError("train_ds is empty; cannot compute mean volume.")

    mean_vol = (acc / float(n)).astype(np.float32)
    np.save(out_npy, mean_vol)

    if out_json:
        meta = {
            "n_samples": int(n),
            "shape": list(mean_vol.shape),
            "dtype": str(mean_vol.dtype),
            "path": out_npy,
        }
        with open(out_json, "w") as f:
            json.dump(meta, f, indent=2)

    print(f"[INFO] Saved train mean volume to: {out_npy} (n={n}, shape={tuple(mean_vol.shape)})")
    return out_npy
def build_model(cfg: CFG):
    model = DenseNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        init_features=64,
        growth_rate=32,
        block_config=(6, 12, 32, 32),
        bn_size=4,
        norm="instance",
        dropout_prob=cfg.dropout,
        act=("relu", {"inplace": True}),
    )
    return model


@torch.no_grad()
def evaluate_and_save_val(model, loader, device, age_std: AgeStandardizer,
                          out_csv: str = None, out_json: str = None, verbose: bool = True):
    model.eval()

    preds_year = []
    trues_year = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["age"].to(device).float().view(-1, 1)
        pred = model(x)

        pred_y = age_std.denorm(pred.detach().cpu().numpy()).reshape(-1)
        true_y = age_std.denorm(y.detach().cpu().numpy()).reshape(-1)

        preds_year.append(pred_y)
        trues_year.append(true_y)

    preds_year = np.concatenate(preds_year, axis=0)
    trues_year = np.concatenate(trues_year, axis=0)

    mae = float(np.mean(np.abs(preds_year - trues_year)))

    if trues_year.std() > 1e-6 and preds_year.std() > 1e-6:
        corr = float(np.corrcoef(trues_year, preds_year)[0, 1])
    else:
        corr = float("nan")

    a, b = np.polyfit(trues_year, preds_year, 1)
    resid = preds_year - trues_year
    a_resid, b_resid = np.polyfit(trues_year, resid, 1)

    if verbose:
        print(f"  val true mean/std: {trues_year.mean():.2f} / {trues_year.std():.2f}")
        print(f"  val pred mean/std: {preds_year.mean():.2f} / {preds_year.std():.2f}")
        print(f"  val corr(true, pred): {corr:.3f}")
        print(f"  val fit pred = a*true + b: a={a:.3f}, b={b:.3f}")
        print(f"  val fit resid = a*true + b: a={a_resid:.3f}")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["y_true_year", "y_pred_year", "resid_year"])
            w.writeheader()
            for t, p in zip(trues_year, preds_year):
                w.writerow({"y_true_year": float(t), "y_pred_year": float(p), "resid_year": float(p - t)})
        print(f"[INFO] Saved val predictions to: {out_csv}")

    stats = {
        "N": int(len(trues_year)),
        "mae": mae,
        "corr": corr,
        "a": float(a),
        "b": float(b),
        "resid_slope": float(a_resid),
        "age_mean_train": float(age_std.mean),
        "age_std_train": float(age_std.std),
    }
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"[INFO] Saved val bias stats to: {out_json}")

    return mae, stats

@torch.no_grad()
def evaluate(model, loader, device, age_std: AgeStandardizer, verbose: bool = True):
    model.eval()

    preds_year = []
    trues_year = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["age"].to(device).float().view(-1, 1)  # normalized age

        pred = model(x)

        # (B,1) -> numpy years
        pred_y = age_std.denorm(pred.detach().cpu().numpy()).reshape(-1)
        true_y = age_std.denorm(y.detach().cpu().numpy()).reshape(-1)

        preds_year.append(pred_y)
        trues_year.append(true_y)

    preds_year = np.concatenate(preds_year, axis=0)
    trues_year = np.concatenate(trues_year, axis=0)

    mae = float(np.mean(np.abs(preds_year - trues_year)))

    # if verbose:
    #     # 1) 分布是否塌缩
    #     print(f"  val true mean/std: {trues_year.mean():.2f} / {trues_year.std():.2f}")
    #     print(f"  val pred mean/std: {preds_year.mean():.2f} / {preds_year.std():.2f}")

    #     # 2) 相关性（模型有没有学到“排序”）
    #     if trues_year.std() > 1e-6 and preds_year.std() > 1e-6:
    #         corr = float(np.corrcoef(trues_year, preds_year)[0, 1])
    #     else:
    #         corr = float("nan")
    #     print(f"  val corr(true, pred): {corr:.3f}")

    #     # 3) 斜率/截距（是否严重回归到均值）
    #     # pred ≈ a*true + b
    #     a, b = np.polyfit(trues_year, preds_year, 1)
    #     print(f"  val fit pred = a*true + b: a={a:.3f}, b={b:.3f}")

    return mae

def main():
    cfg = CFG()

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, required=True, choices=sorted(DB_CFG.keys()),
                        help="dataset/database name used to select labels_csv and prefix all outputs")
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--out_dir", type=str, default=cfg.out_dir, help="output directory (runs)")
    parser.add_argument("--ckpt", type=str, default="best.pt",
                        help="checkpoint filename (will be prefixed with {db}_)")
    parser.add_argument("--save_mean_vol", action="store_true", default=True,
                        help="Compute and save train mean volume (.npy) into the same directory as checkpoint.")
    parser.add_argument("--no_save_mean_vol", action="store_false", dest="save_mean_vol",
                        help="Disable train mean volume saving.")
    parser.add_argument("--recompute_mean_vol", action="store_true", default=False,
                        help="Recompute mean volume even if output .npy already exists.")
    args, _ = parser.parse_known_args()

    db = args.db
    dbcfg = DB_CFG[db]
    cfg.out_dir = args.out_dir + f"/{db}"
    print(f"[INFO] db={db}")
    print(f"[INFO] format={dbcfg.get('format')}")
    if dbcfg.get("split") == "predefined":
        print(f"[INFO] train_csv={dbcfg['train_csv']}")
        print(f"[INFO] val_csv={dbcfg['val_csv']}")
    else:
        print(f"[INFO] labels_csv={dbcfg['labels_csv']}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    set_determinism(seed=cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print(f"[INFO] db={db}")
    print(f"[INFO] labels_csv={cfg.labels_csv}")
    print(f"[INFO] out_dir={cfg.out_dir}")

    # ---- output paths (ALL prefixed) ----
    ckpt_path = os.path.join(cfg.out_dir, with_db_prefix(db, args.ckpt))
    age_std_path = os.path.join(cfg.out_dir, with_db_prefix(db, "age_standardizer.json"))
    val_pred_csv = os.path.join(cfg.out_dir, with_db_prefix(db, "val_predictions.csv"))
    val_bias_json = os.path.join(cfg.out_dir, with_db_prefix(db, "val_bias.json"))
    mean_vol_path = os.path.join(cfg.out_dir, with_db_prefix(db, "mean_vol.npy"))
    mean_vol_meta = os.path.join(cfg.out_dir, with_db_prefix(db, "mean_vol_meta.json"))
    out_png = os.path.join(cfg.out_dir, f"{db}_aging_analysis.png")
    stats_path = cfg.out_dir
    title = db

    # Load labels (auto split or predefined)
    if dbcfg.get("split", "auto") == "predefined":
        train_items = read_labels_csv(dbcfg["train_csv"], max_age=cfg.max_age)
        val_items   = read_labels_csv(dbcfg["val_csv"],   max_age=cfg.max_age)
    else:
        items = read_labels_csv(dbcfg["labels_csv"], max_age=cfg.max_age)
        train_items, val_items = split_train_val(items, cfg.val_ratio, cfg.seed)

    print("[INFO] train N =", len(train_items), "val N =", len(val_items))
    print("[INFO] train N =", len(train_items), "val N =", len(val_items))

    # Age standardization (fit on train only)
    age_std = AgeStandardizer([it["age"] for it in train_items])
    with open(age_std_path, "w") as f:
        json.dump({"mean": age_std.mean, "std": age_std.std}, f, indent=2)
    print(f"[INFO] Saved age standardizer to: {age_std_path}")

    # Put normalized age back into dict
    for it in train_items:
        it["age"] = float(age_std.norm(it["age"]))
    for it in val_items:
        it["age"] = float(age_std.norm(it["age"]))

    data_format = dbcfg.get("format", "nifti")
    train_tf = make_transforms(cfg, train=True,  data_format=data_format)
    val_tf   = make_transforms(cfg, train=False, data_format=data_format)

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

    if args.save_mean_vol:
        if (not args.recompute_mean_vol) and os.path.exists(mean_vol_path):
            print(f"[INFO] Reusing existing train mean volume: {mean_vol_path}")
        else:
            save_train_mean_volume(train_ds, out_npy=mean_vol_path, out_json=mean_vol_meta)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=False, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=False, persistent_workers=True
    )

    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)
    loss_fn = torch.nn.SmoothL1Loss(beta=1.0)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    best_val_mae = float("inf")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()

        running_loss = 0.0
        train_abs_sum = 0.0
        train_n = 0

        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device)
            y = batch["age"].to(device).float().view(-1, 1)

            with torch.cuda.amp.autocast(enabled=cfg.amp):
                pred = model(x)
                loss = loss_fn(pred, y) / cfg.grad_accum

            with torch.no_grad():
                train_abs_sum += (pred.detach().float() - y.float()).abs().sum().item()
                train_n += y.numel()

            scaler.scale(loss).backward()

            if step % cfg.grad_accum == 0:
                if cfg.max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * cfg.grad_accum

        train_mae_years = (train_abs_sum / max(1, train_n)) * age_std.std
        val_mae = evaluate(model, val_loader, device, age_std)

        # val_mae, stats = evaluate_and_save_val(
        #     model, val_loader, device, age_std,
        #     out_csv=val_pred_csv,
        #     out_json=val_bias_json,
        #     verbose=True
        # )
        scheduler.step(val_mae)

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={running_loss / max(1, len(train_loader)):.4f} | "
            f"train_MAE(years)={train_mae_years:.3f} | "
            f"val_MAE(years)={val_mae:.3f} | lr={lr_now:.2e} | time={dt:.1f}s"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_mae": best_val_mae,
                    "cfg": cfg.__dict__,
                    "age_mean": age_std.mean,
                    "age_std": age_std.std,
                    "mean_vol_path": mean_vol_path if args.save_mean_vol else None,
                },
                ckpt_path,
            )
            print(f"  ✅ Saved best: {ckpt_path} (val_MAE={best_val_mae:.3f} years)")
            val_mae, stats = evaluate_and_save_val(
            model, val_loader, device, age_std,
            out_csv= val_pred_csv,
            out_json= val_bias_json,
            verbose=True
        )
    print("Done. Best val MAE:", best_val_mae, "years")
    print("[INFO] Outputs:")
    print("  ckpt:", ckpt_path)
    print("  age_std:", age_std_path)
    if args.save_mean_vol:
        print("  mean_vol:", mean_vol_path)
    print("  val_pred:", val_pred_csv)
    print("  val_bias:", val_bias_json)
    analyze_py = os.path.join(os.path.dirname(__file__), "analyze_predictions.py")
    if not os.path.exists(analyze_py):
        print(f"[WARN] analyze_predictions.py not found at: {analyze_py}. Skipping analysis.")
    else:
        cmd = [
            sys.executable, analyze_py,
            "--db", args.db,
            "--csv", val_pred_csv,
            "--out_png", out_png,
            "--title", title,
            "--stats_path", stats_path,

        ]
        print("[INFO] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"[INFO] Saved analysis plot to: {out_png}")


if __name__ == "__main__":
    main()
