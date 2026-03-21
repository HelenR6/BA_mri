#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import argparse


def main():
    parser = argparse.ArgumentParser(description="Check age stats in CSV")
    parser.add_argument("csv_file", type=str, help="Path to CSV file")
    parser.add_argument("--col", type=str, default="age",
                        help="Column name for age (default: age)")
    args = parser.parse_args()

    min_age = None
    max_age = None
    count = 0

    with open(args.csv_file, "r") as f:
        reader = csv.DictReader(f)

        if args.col not in reader.fieldnames:
            raise ValueError(f"Column '{args.col}' not found. Columns are: {reader.fieldnames}")

        for row in reader:
            age = float(row[args.col])
            if age == 100:
                continue
            min_age = age if min_age is None else min(min_age, age)
            max_age = age if max_age is None else max(max_age, age)
            count += 1

    print(f"Min age: {min_age}")
    print(f"Max age: {max_age}")
    print(f"Row count (no header): {count}")


if __name__ == "__main__":
    main()
