#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path
import argparse


def normalize_subject_id(raw_id: str) -> str:
    """
    Normalize subject ID to 'sub-XXXX' format.
    Accepts inputs like:
      - 'sub-0257'
      - '0257'
      - '257'
    """
    s = str(raw_id).strip()
    if not s:
        return ""

    if s.startswith("sub-"):
        suffix = s.split("sub-", 1)[1].strip()
        digits = "".join(ch for ch in suffix if ch.isdigit())
    else:
        digits = "".join(ch for ch in s if ch.isdigit())

    if not digits:
        return ""

    # Quanta example uses 4 digits like sub-0257
    return f"sub-{int(digits):04d}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate labels.csv for Quanta dataset using BASIC_INFO_ID and BASIC_INFO_AGE."
    )
    parser.add_argument(
        "--meta",
        default="/home/yren/data/quanta/scripts/DATA_ses-01_2023-07-03.csv",
        help="Path to the Quanta metadata CSV"
    )
    parser.add_argument(
        "--subjects-root",
        default="/home/yren/data/quanta/subjects",
        help="Root directory containing subject folders (sub-XXXX)"
    )
    parser.add_argument(
        "--out",
        default="quanta_labels.csv",
        help="Output labels CSV file"
    )
    parser.add_argument(
        "--id-col",
        default="BASIC_INFO_ID",
        help="Column name for subject ID"
    )
    parser.add_argument(
        "--age-col",
        default="BASIC_INFO_AGE",
        help="Column name for age"
    )
    parser.add_argument(
        "--rel-path",
        default="mri/brain.mgz",
        help="Relative path under each subject directory"
    )
    args = parser.parse_args()

    meta_path = Path(args.meta)
    subjects_root = Path(args.subjects_root)
    out_path = Path(args.out).resolve()

    rows = []
    missing = 0
    total = 0

    with meta_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Metadata CSV has no header row.")

        for col in (args.id_col, args.age_col):
            if col not in reader.fieldnames:
                raise ValueError(
                    f"Column '{col}' not found in metadata CSV. "
                    f"Available columns: {reader.fieldnames}"
                )

        for r in reader:
            total += 1
            raw_id = (r.get(args.id_col) or "").strip()
            age = (r.get(args.age_col) or "").strip()

            subj = normalize_subject_id(raw_id)
            if not subj:
                missing += 1
                print(f"WARNING: Could not parse subject ID from '{raw_id}' (row {total}).")
                continue

            img_path = subjects_root / subj / Path(args.rel_path)
            if img_path.exists():
                rows.append([str(img_path), age])
            else:
                missing += 1
                print(f"WARNING: File not found for {subj}: {img_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "age"])
        writer.writerows(rows)

    print(f"Read {total} metadata rows.")
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Missing/invalid rows skipped: {missing}")


if __name__ == "__main__":
    main()
