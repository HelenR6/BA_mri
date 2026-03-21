#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate labels.csv (path, age) for OpenBHB train/val, using either quasi or fsl.

Expected input structure (same for BHB_train and BHB_val):
/space_lin1/BHB/BHB_train/
  train_fsl/
  train_quasiraw/
  train_labels/   (contains participants.tsv)
(and similarly for BHB_val with val_*)

Output:
- /home/yren/data/BA_fmri/BHB/BHB_train/labels_<mode>.csv
- /home/yren/data/BA_fmri/BHB/BHB_val/labels_<mode>.csv
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

def die(msg: str, code: int = 1):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)

def find_id_and_age_columns(header):
    # ID column candidates
    id_cands = []
    for i, c in enumerate(header):
        cl = c.strip().lower()
        if cl in ("participant_id", "subject_id", "sub_id", "sub", "subject", "participant"):
            id_cands.append(i)
        elif "participant" in cl or ("subject" in cl and "id" in cl) or cl.endswith("_id"):
            id_cands.append(i)

    # Age column candidates
    age_cands = []
    for i, c in enumerate(header):
        cl = c.strip().lower()
        # common: age, age_years, age_in_years, age_year
        if cl == "age" or cl.startswith("age_") or cl.endswith("_age") or "age" in cl:
            age_cands.append(i)

    id_idx = id_cands[0] if id_cands else None
    age_idx = age_cands[0] if age_cands else None
    return id_idx, age_idx

def load_participants_age_map(participants_tsv: Path) -> Dict[str, float]:
    if not participants_tsv.exists():
        die(f"participants.tsv not found: {participants_tsv}")

    age_map: Dict[str, float] = {}

    with participants_tsv.open("r", encoding="utf-8") as f:
        # TSV
        header_line = f.readline()
        if not header_line:
            die(f"Empty participants.tsv: {participants_tsv}")
        header = header_line.strip().split("\t")
        id_idx, age_idx = find_id_and_age_columns(header)
        if id_idx is None:
            die(f"Could not find a subject/participant ID column in {participants_tsv}. Header: {header}")
        if age_idx is None:
            die(f"Could not find an age column in {participants_tsv}. Header: {header}")

        for line_no, line in enumerate(f, start=2):
            line = line.rstrip("\n")
            if not line:
                continue
            cols = line.split("\t")
            if max(id_idx, age_idx) >= len(cols):
                continue

            sid = cols[id_idx].strip()
            age_raw = cols[age_idx].strip()
            if not sid or not age_raw:
                continue

            # normalize subject id keys: store both "sub-XXXX" and "XXXX" when applicable
            try:
                age = float(age_raw)
            except ValueError:
                continue

            age_map[sid] = age
            # If it's "sub-123", also store "123"; if it's "123", also store "sub-123"
            if sid.startswith("sub-"):
                age_map[sid.replace("sub-", "", 1)] = age
            else:
                age_map[f"sub-{sid}"] = age

    if not age_map:
        die(f"Loaded 0 subjects from {participants_tsv} (check columns / contents).")
    return age_map

def extract_subject_id_from_filename(fname: str) -> Optional[str]:
    """
    Expected filename pattern contains 'sub-<ID>' like:
      sub-545465269376_preproc-freesurfer_desc-xhemi_T1w.npy
    Return 'sub-545465269376' if found.
    """
    m = re.search(r"(sub-[A-Za-z0-9]+)", fname)
    if m:
        return m.group(1)
    return None

def resolve_dirs(split: str, mode: str, in_root: Path) -> Tuple[Path, Path]:
    """
    in_root: /space_lin1/BHB
    split: train or val
    mode: quasi or fsl
    """
    split_dir = in_root / f"BHB_{split}"
    if not split_dir.exists():
        die(f"Split directory not found: {split_dir}")

    labels_dir = split_dir / f"{split}_labels"
    participants_tsv = labels_dir / "participants.tsv"

    if mode == "fsl":
        data_dir = split_dir / f"{split}_fsl"
    elif mode == "quasi":
        data_dir = split_dir / f"{split}_quasiraw"
    else:
        die(f"Unknown mode: {mode}")

    if not data_dir.exists():
        die(f"Data directory not found: {data_dir}")

    return data_dir, participants_tsv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val"], help="train or val")
    ap.add_argument("--mode", required=True, choices=["quasi", "fsl"], help="quasi (quasiraw) or fsl")
    ap.add_argument("--in_root", default="/space_lin1/BHB", help="Root that contains BHB_train/ BHB_val")
    ap.add_argument("--out_root", default="/home/yren/data/BA_fmri/BHB", help="Where to save output labels")
    ap.add_argument("--out_name", default=None, help="Optional output csv filename (default labels_<split>_<mode>.csv)")
    ap.add_argument("--strict", action="store_true", help="If set, abort when any subject age is missing")
    args = ap.parse_args()

    split = args.split
    mode = args.mode
    in_root = Path(args.in_root)
    out_root = Path(args.out_root)

    data_dir, participants_tsv = resolve_dirs(split, mode, in_root)
    age_map = load_participants_age_map(participants_tsv)

    # Find .npy files
    npy_files = sorted(data_dir.rglob("*.npy"))
    if not npy_files:
        die(f"No .npy files found under: {data_dir}")

    rows = []
    missing_sid = 0
    unparsable = 0

    for p in npy_files:
        sid = extract_subject_id_from_filename(p.name)
        if not sid:
            unparsable += 1
            continue
        age = age_map.get(sid)
        if age is None:
            # try without "sub-"
            age = age_map.get(sid.replace("sub-", "", 1))
        if age is None:
            missing_sid += 1
            if args.strict:
                die(f"Missing age for subject {sid} (file: {p})")
            continue

        rows.append((str(p), age))

    # Output dir based on split
    out_dir = out_root / f"BHB_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_name = args.out_name or f"labels_{mode}.csv"
    out_csv = out_dir / out_name

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "age"])
        for path, age in rows:
            w.writerow([path, age])

    print(f"[OK] Wrote {len(rows)} rows to: {out_csv}")
    print(f"     Data dir: {data_dir}")
    print(f"     participants.tsv: {participants_tsv}")
    if unparsable:
        print(f"[WARN] {unparsable} files skipped (could not parse 'sub-<ID>' from filename).")
    if missing_sid:
        print(f"[WARN] {missing_sid} files skipped (no matching age in participants.tsv).")

if __name__ == "__main__":
    main()
