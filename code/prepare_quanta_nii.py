#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import argparse
from pathlib import Path

import nibabel as nib


def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def convert_mgz_to_nii(src_mgz: Path, dst_nii: Path):
    # If already converted, skip
    if dst_nii.exists():
        return

    img = nib.load(str(src_mgz))  # read mgz (works even if src is via symlink)
    ensure_parent(dst_nii)
    nib.save(img, str(dst_nii))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, default="/home/yren/data/BA_fmri/quanta/labels.csv")
    ap.add_argument("--out_root", type=str, default="/home/yren/data/BA_fmri/quanta_nii")
    ap.add_argument("--out_csv", type=str, default="/home/yren/data/BA_fmri/quanta/labels_nii.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    in_csv = Path(args.in_csv)
    out_root = Path(args.out_root)
    out_csv = Path(args.out_csv)

    kept = 0
    total = 0
    converted = 0
    skipped_missing = 0
    failed = 0

    rows_out = []

    with in_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if "path" not in reader.fieldnames or "age" not in reader.fieldnames:
            raise ValueError(f"CSV must have columns: path, age. Got: {reader.fieldnames}")

        for r in reader:
            total += 1
            src = Path(r["path"].strip())
            age = r["age"].strip()

            if not src.exists():
                print(f"[WARN] missing source: {src}")
                skipped_missing += 1
                continue

            # mirror relative structure under out_root
            # e.g. .../subjects/sub-0001/mri/brain.mgz  ->  out_root/subjects/sub-0001/mri/brain.nii.gz
            # Find "subjects" segment if possible; otherwise just flatten.
            parts = src.parts
            if "subjects" in parts:
                idx = parts.index("subjects")
                rel = Path(*parts[idx:])  # subjects/sub-0001/mri/brain.mgz
            else:
                rel = src.name  # fallback

            # destination path
            if str(rel).endswith(".mgz"):
                dst = out_root / str(rel).replace(".mgz", ".nii.gz")
                try:
                    if args.overwrite and dst.exists():
                        dst.unlink()
                    if (not dst.exists()) or args.overwrite:
                        convert_mgz_to_nii(src, dst)
                        converted += 1
                except Exception as e:
                    print(f"[WARN] convert failed: {src} -> {dst} | {e}")
                    failed += 1
                    continue
                out_path = str(dst)
            else:
                # if input is already nii, just reference it
                out_path = str(src)

            rows_out.append({"path": out_path, "age": age})
            kept += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "age"])
        w.writeheader()
        w.writerows(rows_out)

    print(f"[DONE] total={total}, kept={kept}, converted={converted}, missing={skipped_missing}, failed={failed}")
    print(f"[DONE] wrote: {out_csv}")
    print(f"[DONE] nifti root: {out_root}")


if __name__ == "__main__":
    main()
