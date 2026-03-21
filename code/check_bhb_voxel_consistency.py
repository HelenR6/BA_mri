#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_CSVS = [
    Path("/home/yren/data/BA_fmri/BHB/BHB_train/labels_quasiraw.csv"),
    Path("/home/yren/data/BA_fmri/BHB/BHB_val/labels_quasiraw.csv"),
]
SUBJECT_RE = re.compile(r"sub-[A-Za-z0-9]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether BHB subjects have consistent whole-brain voxel counts.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        nargs="+",
        default=DEFAULT_CSVS,
        help="One or more labels CSV files with at least a 'path' column.",
    )
    parser.add_argument(
        "--count_nonzero",
        action="store_true",
        help="Also count non-zero voxels (slower; reads full arrays).",
    )
    parser.add_argument(
        "--max_subjects",
        type=int,
        default=None,
        help="Only process the first N subjects (for quick debug).",
    )
    parser.add_argument(
        "--report_csv",
        type=Path,
        default=None,
        help="Optional output CSV for per-subject details.",
    )
    parser.add_argument(
        "--fail_on_mismatch",
        action="store_true",
        help="Exit with code 1 when shape/voxel-count is not consistent.",
    )
    return parser.parse_args()


def extract_subject_id(path_text: str) -> str:
    match = SUBJECT_RE.search(path_text)
    return match.group(0) if match else Path(path_text).stem


def shape_to_text(shape: tuple[int, ...]) -> str:
    return "x".join(str(x) for x in shape)


def load_volume_stats(path: Path, count_nonzero: bool) -> tuple[tuple[int, ...], int, int | None]:
    arr = np.load(path, mmap_mode="r")
    squeezed = np.squeeze(arr)
    shape = tuple(int(x) for x in squeezed.shape)
    voxel_count = int(squeezed.size)

    nonzero_count: int | None = None
    if count_nonzero:
        nonzero_count = int(np.count_nonzero(squeezed))

    return shape, voxel_count, nonzero_count


def main() -> int:
    args = parse_args()

    records: list[dict[str, str | int]] = []
    missing_files: list[str] = []
    bad_files: list[tuple[str, str]] = []

    processed = 0
    for csv_path in args.csv:
        csv_path = csv_path.resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "path" not in reader.fieldnames:
                raise ValueError(f"CSV missing 'path' column: {csv_path}")

            for row in reader:
                path_text = (row.get("path") or "").strip()
                if not path_text:
                    continue

                file_path = Path(path_text)
                subject_id = extract_subject_id(path_text)

                if not file_path.exists():
                    missing_files.append(path_text)
                    continue

                try:
                    shape, voxel_count, nonzero_count = load_volume_stats(
                        file_path,
                        count_nonzero=args.count_nonzero,
                    )
                except Exception as exc:
                    bad_files.append((path_text, repr(exc)))
                    continue

                records.append(
                    {
                        "csv": str(csv_path),
                        "subject_id": subject_id,
                        "path": path_text,
                        "shape": shape_to_text(shape),
                        "voxel_count": voxel_count,
                        "nonzero_count": nonzero_count if nonzero_count is not None else "",
                    }
                )

                processed += 1
                if args.max_subjects is not None and processed >= args.max_subjects:
                    break

        if args.max_subjects is not None and processed >= args.max_subjects:
            break

    if not records:
        print("No valid subjects were processed.")
        if missing_files:
            print(f"Missing files: {len(missing_files)}")
        if bad_files:
            print(f"Unreadable files: {len(bad_files)}")
        return 1

    shape_counter = Counter(str(r["shape"]) for r in records)
    voxel_counter = Counter(int(r["voxel_count"]) for r in records)

    print(f"Processed subjects: {len(records)}")
    print(f"Unique shapes: {len(shape_counter)}")
    for shape, count in shape_counter.most_common(10):
        print(f"  shape={shape:<20} count={count}")

    print(f"Unique voxel_count values: {len(voxel_counter)}")
    for vox, count in voxel_counter.most_common(10):
        print(f"  voxel_count={vox:<10} count={count}")

    shape_consistent = len(shape_counter) == 1
    voxel_consistent = len(voxel_counter) == 1

    print()
    print(f"Shape consistency: {'YES' if shape_consistent else 'NO'}")
    print(f"Whole-brain voxel-count consistency: {'YES' if voxel_consistent else 'NO'}")

    if args.count_nonzero:
        nonzero_counter = Counter(int(r["nonzero_count"]) for r in records if r["nonzero_count"] != "")
        print(f"Nonzero-voxel unique values: {len(nonzero_counter)}")
        for nz, count in nonzero_counter.most_common(10):
            print(f"  nonzero_count={nz:<10} count={count}")

    if missing_files:
        print(f"Missing files: {len(missing_files)}")
        for item in missing_files[:10]:
            print(f"  missing: {item}")

    if bad_files:
        print(f"Unreadable files: {len(bad_files)}")
        for item, err in bad_files[:10]:
            print(f"  bad: {item} | error={err}")

    if args.report_csv is not None:
        out_csv = args.report_csv.resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["csv", "subject_id", "path", "shape", "voxel_count", "nonzero_count"],
            )
            writer.writeheader()
            writer.writerows(records)
        print(f"Saved per-subject report to: {out_csv}")

    if args.fail_on_mismatch and (not shape_consistent or not voxel_consistent):
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
