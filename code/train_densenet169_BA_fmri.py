#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import math
import json
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple
import argparse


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
)
from monai.networks.nets import DenseNet
from monai.utils import set_determinism


# -----------------------------
# Config
# -----------------------------
@dataclass
class CFG:
    labels_csv: str = "/home/yren/data/BA_fmri/hcp_aging/labels_nii.csv"  # 改成你的实际路径
    # labels_csv: str = "/home/yren/data/BA_fmri/quanta/labels_nii.csv"  # 改成你的实际路径
    
    out_dir: str = "./runs_densenet169"
    seed: int = 42

    # Data
    val_ratio: float = 0.15
    num_workers: int = 4
    cache_rate: float = 1.0  # 先别太高，确认没问题后再调大（比如 1.0）
    persistent_cache: bool = False  # 想用 PersistentDataset 再改
    max_age: float = 95.0

    # Preprocess
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    roi_size: Tuple[int, int, int] = (160, 192, 160)  # 你也可以改成 (128,160,128) 更省显存

    # Train
    epochs: int = 80
    batch_size: int = 1 
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    grad_accum: int = 8  # 有效 batch = batch_size * grad_accum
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

            # ---- drop age outliers ----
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
    
def make_transforms(cfg: CFG, train: bool):
    # return Compose([
    #     LoadImaged(keys=["image"]),
    #     EnsureChannelFirstd(keys=["image"]),
    #     EnsureTyped(keys=["image"]),
    # ])

    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        EnsureTyped(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
    ])

# def make_transforms(cfg: CFG, train: bool):
#     # 强度：把脑组织大致缩放到 [0,1]。HCP 的 brain NIfTI 一般范围稳定，但仍建议做。
#     # 这里用 percentile 不是很方便（需要先统计），先用一个常见范围：
#     # 如果你发现训练不稳，可以把 a_min/a_max 改为更贴合你数据的范围（比如 a_min=0, a_max=1500）。
#     xforms = [
#         LoadImaged(keys=["image"]),
#         EnsureChannelFirstd(keys=["image"]),
#         EnsureTyped(keys=["image"]),
#         Orientationd(keys=["image"], axcodes="RAS"),
#         # Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
#         # CropForegroundd(keys=["image"], source_key="image"),
#         # 先把极端值裁掉再缩放；你也可以根据数据改范围
#         ScaleIntensityRanged(
#             keys=["image"], a_min=0.0, a_max=1500.0, b_min=0.0, b_max=1.0, clip=True
#         ),
#         SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
#     ]

#     if train:
#         xforms += [
#             RandSpatialCropd(keys=["image"], roi_size=cfg.roi_size, random_size=False),
#             RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
#             RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
#             RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
#             # RandAffined(
#             #     keys=["image"],
#             #     prob=0.25,
#             #     rotate_range=(math.radians(8), math.radians(8), math.radians(8)),
#             #     translate_range=(3, 3, 3),
#             #     scale_range=(0.05, 0.05, 0.05),
#             #     padding_mode="border",
#             #     mode="bilinear",
#             # ),
#         ]
#     else:
#         # 验证：固定中心 crop（经过 pad 后其实就是取同样大小）
#         xforms += [
#             RandSpatialCropd(keys=["image"], roi_size=cfg.roi_size, random_size=False, random_center=False),
#         ]

#     return Compose(xforms)


def build_model(cfg: CFG):
    # DenseNet-169: block_config=(6,12,32,32)
    model = DenseNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,  # 直接回归一个标量
        init_features=64,
        growth_rate=32,
        block_config=(6, 12, 32, 32),
        bn_size=4,
        norm="instance", 
        dropout_prob=cfg.dropout,
        act=("relu", {"inplace": True}),
    )
    return model


import torch
@torch.no_grad()
def evaluate_and_save_val(model, loader, device, age_std: AgeStandardizer,
                          out_csv: str = None, out_json: str = None, verbose: bool = True):
    model.eval()

    preds_year = []
    trues_year = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["age"].to(device).float().view(-1, 1)  # normalized age
        pred = model(x)

        pred_y = age_std.denorm(pred.detach().cpu().numpy()).reshape(-1)
        true_y = age_std.denorm(y.detach().cpu().numpy()).reshape(-1)

        preds_year.append(pred_y)
        trues_year.append(true_y)

    preds_year = np.concatenate(preds_year, axis=0)
    trues_year = np.concatenate(trues_year, axis=0)

    mae = float(np.mean(np.abs(preds_year - trues_year)))

    # correlation + bias fit
    if trues_year.std() > 1e-6 and preds_year.std() > 1e-6:
        corr = float(np.corrcoef(trues_year, preds_year)[0, 1])
    else:
        corr = float("nan")

    a, b = np.polyfit(trues_year, preds_year, 1)  # pred = a*true + b
    resid = preds_year - trues_year
    a_resid, b_resid = np.polyfit(trues_year, resid, 1)

    if verbose:
        print(f"  val true mean/std: {trues_year.mean():.2f} / {trues_year.std():.2f}")
        print(f"  val pred mean/std: {preds_year.mean():.2f} / {preds_year.std():.2f}")
        print(f"  val corr(true, pred): {corr:.3f}")
        print(f"  val fit pred = a*true + b: a={a:.3f}, b={b:.3f}")
        print(f"  val fit resid = a*true + b: a={a_resid:.3f}")

    # save per-sample csv (optional)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["y_true_year", "y_pred_year", "resid_year"])
            w.writeheader()
            for t, p in zip(trues_year, preds_year):
                w.writerow({"y_true_year": float(t), "y_pred_year": float(p), "resid_year": float(p - t)})
        print(f"[INFO] Saved HCP-val predictions to: {out_csv}")

    # save bias params json (optional)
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
        print(f"[INFO] Saved HCP-val bias stats to: {out_json}")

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
    # parser.add_argument("--only_eval_val", action="store_true", help="load best.pt and only evaluate HCP val to get bias a,b")
    parser.add_argument("--ckpt", type=str, default=os.path.join(cfg.out_dir, "best.pt"))
    # parser.add_argument("--out_val_csv", type=str, default=os.path.join(cfg.out_dir, "hcp_val_predictions.csv"))
    # parser.add_argument("--out_val_json", type=str, default=os.path.join(cfg.out_dir, "hcp_val_bias.json"))
    args, _ = parser.parse_known_args()
    os.makedirs(cfg.out_dir, exist_ok=True)

    set_determinism(seed=cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load labels
    items = read_labels_csv(cfg.labels_csv, max_age=cfg.max_age)
    train_items, val_items = split_train_val(items, cfg.val_ratio, cfg.seed)
    print(len(train_items))

    # Age standardization (fit on train only)
    age_std = AgeStandardizer([it["age"] for it in train_items])
    # write metadata
    with open(os.path.join(cfg.out_dir, "age_standardizer.json"), "w") as f:
        json.dump({"mean": age_std.mean, "std": age_std.std}, f, indent=2)

    # Put normalized age back into dict
    for it in train_items:
        it["age"] = float(age_std.norm(it["age"]))
    for it in val_items:
        it["age"] = float(age_std.norm(it["age"]))

    train_tf = make_transforms(cfg, train=True)
    val_tf = make_transforms(cfg, train=False)

    # Datasets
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
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=False, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers, pin_memory=False, persistent_workers=True
    )

    # Model / Optim / Loss
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    # 回归：SmoothL1 比 MSE 更抗 outlier
    loss_fn = torch.nn.SmoothL1Loss(beta=1.0)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    best_val_mae = float("inf")
    best_path = os.path.join(cfg.out_dir, args.ckpt)
    global_step = 0

    # if args.only_eval_val:
    #     print("[INFO] only_eval_val=True: loading checkpoint and evaluating HCP val...")
    #     ckpt = torch.load(args.ckpt, map_location="cpu")
    #     if isinstance(ckpt, dict) and "model" in ckpt:
    #         model.load_state_dict(ckpt["model"], strict=True)
    #     else:
    #         model.load_state_dict(ckpt, strict=True)

    #     val_mae, stats = evaluate_and_save_val(
    #         model, val_loader, device, age_std,
    #         out_csv=args.out_val_csv,
    #         out_json=args.out_val_json,
    #         verbose=True
    #     )
    #     print(f"[RESULT] HCP-val MAE (years): {val_mae:.3f}")
    #     print(f"[RESULT] Bias fit (use for Cole correction): a={stats['a']:.6f}, b={stats['b']:.6f}")
    #     return

    for epoch in range(1, cfg.epochs + 1):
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
                loss = loss_fn(pred, y)
                loss = loss / cfg.grad_accum

            # accumulate train MAE (years) without extra forward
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
            global_step += 1

        train_mae_years = (train_abs_sum / max(1, train_n)) * age_std.std

        val_mae = evaluate(model, val_loader, device, age_std)
        # val_mae, stats = evaluate_and_save_val(
        #     model, val_loader, device, age_std,
        #     out_csv= "hcp_val_predictions.csv",
        #     out_json= "hcp_val_bias.json",
        #     verbose=True
        # )
        scheduler.step(val_mae)

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={running_loss/ max(1,len(train_loader)):.4f} | "
            f"train_MAE(years)={train_mae_years:.3f} | "
            f"val_MAE(years)={val_mae:.3f} | lr={lr_now:.2e} | time={dt:.1f}s"
        )

        # Save best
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
                },
                best_path,
            )
            print(f"  ✅ Saved best: {best_path} (val_MAE={best_val_mae:.3f} years)")
            val_mae, stats = evaluate_and_save_val(
            model, val_loader, device, age_std,
            out_csv= "hcp_val_predictions.csv",
            out_json= "hcp_val_bias.json",
            verbose=True
        )

    print("Done. Best val MAE:", best_val_mae, "years")


if __name__ == "__main__":
    main()
