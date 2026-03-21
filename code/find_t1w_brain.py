#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Collect all T1w_acpc_dc_restore_brain.nii.gz files into a CSV."
    )
    parser.add_argument(
        "--root",
        default="/space_lin1/hcp_aging",
        help="Root directory of the HCP Aging dataset"
    )
    parser.add_argument(
        "--out",
        default="hcp_aging_t1w_acpc_dc_restore_brain.csv",
        help="Output CSV file"
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    # Iterate only over fmriresultsXX directories
    for fmri_dir in sorted(root.glob("fmriresults*")):
        if not fmri_dir.is_dir():
            continue

        # Each subdirectory is one subject/session
        for subj_dir in sorted(fmri_dir.iterdir()):
            if not subj_dir.is_dir():
                continue

            t1_file = (
                subj_dir
                / "T1w"
                / "T1w_acpc_dc_restore_brain.nii.gz"
            )

            if t1_file.exists():
                rows.append([
                    subj_dir.name,
                    str(t1_file),
                    str(t1_file.relative_to(root))
                ])

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_session", "abs_path", "rel_path"])
        writer.writerows(rows)

    print(f"Found {len(rows)} files.")
    print(f"CSV written to: {out_path}")


if __name__ == "__main__":
    main()
