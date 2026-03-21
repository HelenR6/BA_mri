#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple
import sys
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader

from monai.data import Dataset, CacheDataset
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
    ResizeWithPadOrCropd
)
from monai.networks.nets import DenseNet


    # -----------------------------
    # DB -> CSV mapping (EDIT HERE)
    # -----------------------------
DB_TO_CSV = {
    "hcp_aging_40_70": "/home/yren/data/BA_fmri/hcp_aging/labels_40_70.csv",
    "quanta": "/home/yren/data/BA_fmri/quanta/labels.csv",
    "quanta_40_70": "/home/yren/data/BA_fmri/quanta/labels_40_70.csv",
  
    # 以后你加新库就在这里加：
    # "mydb": "/path/to/mydb_labels.csv",
    
}
DB_CFG = {
    "hcp_aging": {
        "format": "mgz",  # nifti/mgz 都可以先统一叫 nifti（NibabelReader 能读 nii.gz / mgz）
        "labels_csv": "/home/yren/data/BA_fmri/hcp_aging/labels.csv",
        "split": "auto",    # auto => 用 val_ratio split
    },
    "hcp_aging_raw": {
        "format": "mgz",  # nifti/mgz 都可以先统一叫 nifti（NibabelReader 能读 nii.gz / mgz）
        "labels_csv": "/home/yren/data/BA_fmri/hcp_aging/labels_orig.csv",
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
    "quanta_raw": {
        "format": "mgz",
        "labels_csv": "/home/yren/data/BA_fmri/quanta/labels_orig.csv",
        "split": "auto",
    },
    "mix": {
        "format": "mgz",
        "labels_csv": "/home/yren/data/BA_fmri/mix/mix_quanta_hcp_aging.csv",
        "split": "auto",
    },
    "bhb_quasiraw_val": {
        "format": "npy_vol",
        "labels_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv",
        "split": "auto",
    },
    "bhb_quasiraw_val_balanced": {
        "format": "npy_vol",
        "labels_csv": "/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw_balanced.csv",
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
}

    # -----------------------------
DB_TO_valDB = {
    "hcp_aging": "quanta_40_70",
    "quanta": "hcp_aging_40_70",
    # "quanta_40_70": "hcp_aging",

    # 以后你加新库就在这里加：
    # "mydb": "/path/to/mydb_labels.csv",
    
}
# -----------------------------
# Config (keep consistent with training)
# -----------------------------
@dataclass
class CFG:
    # Dataloader
    batch_size: int = 4
    num_workers: int = 4

    # Cache switch (optional)
    use_cache: bool = False
    cache_rate: float = 1 #0.2

    # Preprocess
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    roi_size: Tuple[int, int, int] = (160, 192, 160)


# -----------------------------
# Path helpers
# -----------------------------
def ensure_db_dir(base_path: str, db: str) -> str:
    """
    Return a directory path that is base_path + db.
    If base_path already ends with db, keep it as-is.
    """
    base_path = os.path.expanduser(base_path)
    base_path = os.path.abspath(base_path)

    # If user already passed ".../<db>" as base_path, don't double-append
    if os.path.basename(base_path.rstrip("/")) == db:
        return base_path
    return os.path.join(base_path, db)


def default_paths(base_path: str, db: str,  val_db: str) -> Dict[str, str]:
    """
    Convention:
      {base_path}/{db}/labels.csv
      {base_path}/{db}/{db}_best.pt
      {base_path}/{db}/{db}_age_standardizer.json
      {base_path}/{db}/{valdb}_predictions.csv
    """
    db_dir = ensure_db_dir(base_path, db)

    return {
        "db_dir": db_dir,
        "labels_csv": os.path.join(db_dir, "labels.csv"),
        "ckpt": os.path.join(db_dir, f"{db}_best.pt"),
        "age_std": os.path.join(db_dir, f"{db}_age_standardizer.json"),
        "out_csv": os.path.join(db_dir, f"{val_db}_predictions.csv"),
        "out_png": os.path.join(db_dir, f"{val_db}_analysis.png"),
        "title": f"Train: {db}, Test: {val_db}"
    }



# -----------------------------
# Utils
# -----------------------------
def read_labels_csv(csv_path: str, min_age: float = None, max_age: float = None) -> List[Dict]:
    items = []
    dropped = 0

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if "path" not in reader.fieldnames or "age" not in reader.fieldnames:
            raise ValueError(f"CSV must have columns: path, age. Got: {reader.fieldnames}")

        for row in reader:
            p = row["path"].strip()
            age = float(row["age"])

            # if min_age is not None and age < min_age:
            #     dropped += 1
            #     continue
            if max_age is not None and age > max_age:
                dropped += 1
                continue

            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing file: {p}")

            items.append({"image": p, "age": age, "path": p})

    # print(f"[INFO] Loaded {len(items)} samples, dropped {dropped} (age outside [{min_age}, {max_age}])")
    print(f"[INFO] Loaded {len(items)} samples")
    
    if len(items) == 0:
        raise ValueError("No rows found after filtering")
    return items


class AgeStandardizer:
    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std)

    def norm(self, x: float) -> float:
        return (x - self.mean) / (self.std + 1e-8)

    def denorm(self, x):
        return x * self.std + self.mean


# def make_transforms(cfg: CFG):
#     return Compose([
#         LoadImaged(keys=["image"], reader="NibabelReader"),
#         EnsureChannelFirstd(keys=["image"]),
#         EnsureTyped(keys=["image"]),
#         Orientationd(keys=["image"], axcodes="RAS"),
#         Spacingd(keys=["image"], pixdim=cfg.target_spacing, mode="bilinear"),
#         NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
#         SpatialPadd(keys=["image"], spatial_size=cfg.roi_size, mode="constant"),
#     ])
#     # return Compose([
#     #     LoadImaged(keys=["image"]),
#     # ])
def bbox_from_tensor(xx):
    # xx: (1,1,D,H,W) numpy
    m = (xx[0,0] != 0)
    coords = np.array(np.where(m))
    if coords.size == 0:
        return None
    mins = coords.min(axis=1)
    maxs = coords.max(axis=1)
    return mins, maxs
def make_transforms(cfg: CFG, data_format: str):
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

    # mgz/nifti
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



def build_model(dropout: float = 0.0):
    # Must match training model definition exactly
    model = DenseNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        init_features=64,
        growth_rate=32,
        block_config=(6, 12, 32, 32),
        bn_size=4,
        norm="instance",
        dropout_prob=float(dropout),
        act=("relu", {"inplace": True}),
    )
    return model


@torch.no_grad()
def evaluate_and_collect(model, loader, device, age_std: AgeStandardizer):
    model.eval()
    abs_err_sum = 0.0
    n = 0
    rows = []

    for step, batch in enumerate(loader):
        x = batch["image"].to(device)  # <-- 一定要先有 x
        y_year = batch["age"].cpu().numpy().astype(np.float32).reshape(-1, 1)
        pths = batch["path"]

        # ===== DEBUG: 只打印前 3 个 batch 的输入分布 =====
        if step < 3:
            xx = x.detach().cpu().numpy()
            bb = bbox_from_tensor(xx)
            print(
                f"[DBG] step={step} x shape={xx.shape} "
                f"[DBG] bbox mins/maxs: {bb}",
                f"mean={xx.mean():.4f} std={xx.std():.4f} "
                f"min={xx.min():.4f} max={xx.max():.4f}"
            )

        pred_norm = model(x).detach().cpu().numpy()

        # ===== DEBUG: 只打印前 3 个 batch 的模型输出分布（norm space）=====
        if step < 3:
            print(
                f"[DBG] step={step} pred_norm mean={pred_norm.mean():.4f} std={pred_norm.std():.4f} "
                f"min={pred_norm.min():.4f} max={pred_norm.max():.4f}"
            )

        pred_year = age_std.denorm(pred_norm)

        err = np.abs(pred_year - y_year)
        abs_err_sum += float(err.sum())
        n += int(err.size)

        for i in range(len(pths)):
            rows.append({
                "path": str(pths[i]),
                "y_true_year": float(y_year[i, 0]),
                "y_pred_year": float(pred_year[i, 0]),
                "abs_err_year": float(err[i, 0]),
            })

    mae_year = abs_err_sum / max(1, n)
    return mae_year, rows


def main():
    cfg = CFG()

    parser = argparse.ArgumentParser(description="Evaluate trained DenseNet-169 brain age model on a dataset")
    parser.add_argument("--db", type=str, required=True, help="database/dataset name, used to build all paths")
    parser.add_argument("--test_db", type=str, required=False, help="database/dataset name for testing")

    parser.add_argument(
        "--base_path",
        type=str,
        required=True,
        help="base path; script will use {base_path}/{db}/... as the folder (or keep base_path if it already ends with db)",
    )

    # Optional overrides (normally you won't need these)
    parser.add_argument("--labels_csv", type=str, default=None, help="override labels.csv path")
    parser.add_argument("--ckpt", type=str, default=None, help="override checkpoint path")
    parser.add_argument("--age_std", type=str, default=None, help="override age_standardizer.json path")
    parser.add_argument("--out_csv", type=str, default=None, help="override output predictions csv path")

    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    parser.add_argument("--use_cache", action="store_true", help="use CacheDataset for faster repeated runs")
    parser.add_argument("--cache_rate", type=float, default=cfg.cache_rate)
    parser.add_argument("--min_age", type=float, default=40.0)
    parser.add_argument("--max_age", type=float, default=99.0)
    args = parser.parse_args()
    val_db_name = args.test_db or DB_TO_valDB.get(args.db)
    if val_db_name is None:
        raise ValueError("Please provide --test_db or add mapping in DB_TO_valDB.")

    if val_db_name not in DB_CFG:
        raise KeyError(f"Unknown test_db: {val_db_name}. Add it to DB_CFG.")
    paths = default_paths(args.base_path, args.db, val_db_name)

    # labels_csv = args.labels_csv or paths["labels_csv"]
    # labels_csv = DB_TO_CSV[val_db_name]

    labels_csv = DB_CFG[val_db_name]["labels_csv"]
    data_format = DB_CFG[val_db_name].get("format", "mgz")
    ckpt_path = args.ckpt or paths["ckpt"]
    age_std_path = args.age_std or paths["age_std"]
    out_csv = args.out_csv or paths["out_csv"]
    out_png = paths["out_png"]
    title = paths["title"]
    stats_dir = paths["db_dir"]

    print("[INFO] db_dir:", paths["db_dir"])
    print("[INFO] labels_csv:", labels_csv)
    print("[INFO] ckpt:", ckpt_path)
    print("[INFO] age_std:", age_std_path)
    print("[INFO] out_csv:", out_csv)

    # Quick existence checks
    for p in [labels_csv, ckpt_path, age_std_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load age standardizer (from training)
    with open(age_std_path, "r") as f:
        js = json.load(f)
    age_std = AgeStandardizer(mean=js["mean"], std=js["std"])
    print(f"[INFO] Loaded age standardizer: mean={age_std.mean:.4f}, std={age_std.std:.4f}")

    # Load labels
    items = read_labels_csv(labels_csv, min_age=args.min_age, max_age=args.max_age)
    print(f"[INFO] Samples: {len(items)}")

    tfm = make_transforms(cfg, data_format=data_format)
    print(f"[INFO] test_db={val_db_name} format={data_format}")

    if args.use_cache:
        ds = CacheDataset(data=items, transform=tfm, cache_rate=args.cache_rate, num_workers=args.num_workers)
    else:
        ds = Dataset(data=items, transform=tfm)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=(args.num_workers > 0),
    )

    # Build model + load checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    dropout = 0.0
    if isinstance(ckpt, dict) and "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
        dropout = float(ckpt["cfg"].get("dropout", 0.0))

    model = build_model(dropout=dropout).to(device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)

    # Evaluate
    mae_year, rows = evaluate_and_collect(model, loader, device, age_std)
    print(f"[RESULT] {args.db} MAE (years): {mae_year:.3f}")

    # Save per-sample predictions
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "y_true_year", "y_pred_year", "abs_err_year"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Saved per-sample predictions to: {out_csv}")
    analyze_py = os.path.join(os.path.dirname(__file__), "analyze_predictions.py")
    
    if not os.path.exists(analyze_py):
        print(f"[WARN] analyze_predictions.py not found at: {analyze_py}. Skipping analysis.")
    else:
        cmd = [
            sys.executable, analyze_py,
            "--db", args.db,
            "--csv", out_csv,
            "--out_png", out_png,
            "--title", title,
            "--stats_path", stats_dir,
        ]
        print("[INFO] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"[INFO] Saved analysis plot to: {out_png}")



if __name__ == "__main__":
    main()
