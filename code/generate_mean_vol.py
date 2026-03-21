#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse

from monai.data import CacheDataset, Dataset

from new_train_densenet169_BA_fmri import (
    CFG,
    DB_CFG,
    with_db_prefix,
    read_labels_csv,
    split_train_val,
    make_transforms,
    save_train_mean_volume,
)


def _resolve_train_items(args):
    db = args.db

    if db:
        dbcfg = DB_CFG[db]
        data_format = args.format or dbcfg.get("format", "nifti")

        if args.train_csv:
            train_csv = args.train_csv
            train_items = read_labels_csv(train_csv, max_age=args.max_age)
            source = {"mode": "explicit_train_csv", "train_csv": train_csv}
            return train_items, data_format, source

        if args.labels_csv:
            labels_csv = args.labels_csv
            items = read_labels_csv(labels_csv, max_age=args.max_age)
            train_items, _ = split_train_val(items, args.val_ratio, args.seed)
            source = {
                "mode": "explicit_labels_csv_auto_split",
                "labels_csv": labels_csv,
                "val_ratio": args.val_ratio,
                "seed": args.seed,
            }
            return train_items, data_format, source

        if dbcfg.get("split", "auto") == "predefined":
            train_csv = dbcfg["train_csv"]
            train_items = read_labels_csv(train_csv, max_age=args.max_age)
            source = {"mode": "db_predefined_train_csv", "train_csv": train_csv}
            return train_items, data_format, source

        labels_csv = dbcfg["labels_csv"]
        items = read_labels_csv(labels_csv, max_age=args.max_age)
        train_items, _ = split_train_val(items, args.val_ratio, args.seed)
        source = {
            "mode": "db_labels_csv_auto_split",
            "labels_csv": labels_csv,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        }
        return train_items, data_format, source

    if args.train_csv:
        train_items = read_labels_csv(args.train_csv, max_age=args.max_age)
        source = {"mode": "explicit_train_csv", "train_csv": args.train_csv}
        return train_items, (args.format or "nifti"), source

    if args.labels_csv:
        items = read_labels_csv(args.labels_csv, max_age=args.max_age)
        train_items, _ = split_train_val(items, args.val_ratio, args.seed)
        source = {
            "mode": "explicit_labels_csv_auto_split",
            "labels_csv": args.labels_csv,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        }
        return train_items, (args.format or "nifti"), source

    raise ValueError("Provide at least one of: --db, --train_csv, --labels_csv")


def main():
    cfg = CFG()
    parser = argparse.ArgumentParser(
        description="Generate train mean volume (mean_vol.npy) using the same transforms as training."
    )
    parser.add_argument("--db", type=str, default=None, choices=sorted(DB_CFG.keys()),
                        help="DB key from training config. If provided, resolves train split/csv automatically.")
    parser.add_argument("--train_csv", type=str, default=None,
                        help="Explicit train labels CSV (columns: path, age).")
    parser.add_argument("--labels_csv", type=str, default=None,
                        help="Labels CSV for auto split (uses --val_ratio and --seed).")
    parser.add_argument("--format", type=str, default=None, choices=["nifti", "mgz", "npy", "npy_vol"],
                        help="Data format override. If --db is provided and this is omitted, use DB_CFG format.")
    parser.add_argument("--out_dir", type=str, default="./analysis",
                        help="Base output directory. If --db is set, output goes to <out_dir>/<db>/.")
    parser.add_argument("--out_name", type=str, default="mean_vol.npy",
                        help="Output npy filename (db prefix will be added when --db is set).")
    parser.add_argument("--max_age", type=float, default=cfg.max_age)
    parser.add_argument("--val_ratio", type=float, default=cfg.val_ratio)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--target_spacing", type=float, nargs=3, default=cfg.target_spacing)
    parser.add_argument("--roi_size", type=int, nargs=3, default=cfg.roi_size)
    parser.add_argument("--use_cache", action="store_true",
                        help="Use MONAI CacheDataset before computing mean volume.")
    parser.add_argument("--cache_rate", type=float, default=cfg.cache_rate)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    train_items, data_format, source = _resolve_train_items(args)

    work_cfg = CFG()
    work_cfg.target_spacing = tuple(float(x) for x in args.target_spacing)
    work_cfg.roi_size = tuple(int(x) for x in args.roi_size)
    work_cfg.num_workers = int(args.num_workers)
    work_cfg.cache_rate = float(args.cache_rate)

    tf = make_transforms(work_cfg, train=False, data_format=data_format)
    if args.use_cache:
        train_ds = CacheDataset(
            data=train_items,
            transform=tf,
            cache_rate=work_cfg.cache_rate,
            num_workers=work_cfg.num_workers,
        )
    else:
        train_ds = Dataset(data=train_items, transform=tf)

    if args.db:
        final_out_dir = os.path.join(args.out_dir, args.db)
        out_name = with_db_prefix(args.db, args.out_name)
    else:
        final_out_dir = args.out_dir
        out_name = args.out_name

    os.makedirs(final_out_dir, exist_ok=True)
    out_npy = os.path.join(final_out_dir, out_name)
    out_meta = os.path.splitext(out_npy)[0] + "_meta.json"

    if os.path.exists(out_npy) and (not args.overwrite):
        print(f"[INFO] mean volume already exists, skip: {out_npy}")
        print("[INFO] use --overwrite to recompute.")
        return

    save_train_mean_volume(train_ds, out_npy=out_npy, out_json=out_meta)

    # append source info
    with open(out_meta, "r") as f:
        meta = json.load(f)
    meta.update({
        "db": args.db,
        "format": data_format,
        "source": source,
        "target_spacing": list(work_cfg.target_spacing),
        "roi_size": list(work_cfg.roi_size),
    })
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[INFO] Saved mean volume metadata to: {out_meta}")


if __name__ == "__main__":
    main()

