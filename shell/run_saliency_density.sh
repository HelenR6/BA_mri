#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# python "${PROJECT_ROOT}/code/compute_roi_saliency_density.py" --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapwithin5.csv --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_dir analysis_saliency_density --train_dataset bhb_quasiraw_balanced_all

# python "${PROJECT_ROOT}/code/compute_roi_saliency_density.py" --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapabove5.csv --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_dir analysis_saliency_density --train_dataset bhb_quasiraw_balanced_all
# python "${PROJECT_ROOT}/code/compute_roi_saliency_density.py" --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age50_60_gapbelow5.csv --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_dir analysis_saliency_density --train_dataset bhb_quasiraw_balanced_all
# python "${PROJECT_ROOT}/code/compute_roi_saliency_density.py" --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age20_30_gapbelow5.csv --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_dir analysis_saliency_density --train_dataset bhb_quasiraw_balanced_all
