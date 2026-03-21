#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Generate labels.csv from subject IDs and ages."
    )
    parser.add_argument(
        "--subjects",
        default="/home/yren/data/hcp_aging/scripts/all_subjects.txt",
        help="Path to all_subjects.txt"
    )
    parser.add_argument(
        "--ages",
        default="/home/yren/data/hcp_aging/scripts/all_subjects_age.txt",
        help="Path to all_subjects_age.txt"
    )
    parser.add_argument(
        "--out",
        default="labels.csv",
        help="Output CSV file"
    )
    parser.add_argument(
        "--data-root",
        default="/home/yren/data/hcp_aging/fmriresults01",
        help="Root directory containing subject folders"
    )
    args = parser.parse_args()

    subjects_path = Path(args.subjects)
    ages_path = Path(args.ages)
    out_path = Path(args.out).resolve()

    with subjects_path.open() as f:
        subjects = [line.strip() for line in f if line.strip()]

    with ages_path.open() as f:
        ages = [line.strip() for line in f if line.strip()]

    if len(subjects) != len(ages):
        raise ValueError(
            f"Number of subjects ({len(subjects)}) does not match "
            f"number of ages ({len(ages)})"
        )

    rows = []

    for subj, age in zip(subjects, ages):
        t1_path = (
            Path(args.data_root)
            / subj
            / "T1w"
            / "T1w_acpc_dc_restore_brain.nii.gz"
        )

        if t1_path.exists():
            rows.append([str(t1_path), age])
        else:
            print(f"WARNING: T1 file not found for subject {subj}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "age"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
