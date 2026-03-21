#!/usr/bin/env python3
import os
import pandas as pd

input_csv = "/home/yren/data/BA_fmri/hcp_aging/labels_nii.csv"
# output_csv = "/home/yren/data/BA_fmri/hcp_aging/labels.csv"
output_csv = "/home/yren/data/BA_fmri/hcp_aging/labels_orig.csv"


NEW_ROOT = "/home/yren/data/hcp_aging"

df = pd.read_csv(input_csv)

new_paths = []
missing = []

for p in df["path"]:
    # 提取 subject id
    # 例如 HCA6002236_V1_MR
    parts = p.split("/")
    subject = None
    for part in parts:
        if part.startswith("HCA"):
            subject = part
            break

    if subject is None:
        raise RuntimeError(f"Cannot parse subject from: {p}")

    new_path = os.path.join(
        NEW_ROOT,
        "fmriresults01",
        subject,
        "T1w",
        subject,
        "mri",
        # "brain.mgz",
        "orig.mgz",

    )

    new_paths.append(new_path)

    if not os.path.exists(new_path):
        missing.append(new_path)

df["path"] = new_paths

# 保存
os.makedirs(os.path.dirname(output_csv), exist_ok=True)
df.to_csv(output_csv, index=False)

print("Saved new CSV to:", output_csv)
print("Total:", len(df))
print("Missing files:", len(missing))

if missing:
    print("\nFirst 10 missing:")
    for m in missing[:10]:
        print(m)
