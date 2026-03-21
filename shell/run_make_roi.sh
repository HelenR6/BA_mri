#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${PROJECT_ROOT}/code/make_roi_from_npy.py" \
  --batch_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapwithin5.csv  \
  --csv_path_col path \
  --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --num_workers 20

python "${PROJECT_ROOT}/code/make_roi_from_npy.py" \
  --batch_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapbelow5.csv  \
  --csv_path_col path \
  --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --num_workers 20

python "${PROJECT_ROOT}/code/make_roi_from_npy.py" \
  --batch_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapabove5.csv  \
  --csv_path_col path \
  --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --num_workers 20

python "${PROJECT_ROOT}/code/make_roi_from_npy.py" \
  --batch_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age20_30_gapbelow5.csv  \
  --csv_path_col path \
  --batch_out_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --num_workers 20
