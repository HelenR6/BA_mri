#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

#python "${PROJECT_ROOT}/code/register_saliency_to_template_ants.py" --backend fsl --analysis_dir /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all --min_age 50 --max_age 80 --labels gapwithin5 gapbelow5 --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_root /space_lin1/BHB/BHB_val/val_quasiraw_roi_mni_syn --template /usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz --fnirt_config none --n_jobs 4
python "${PROJECT_ROOT}/code/compute_voxelwise_group_mwu.py" --min_age 50 --max_age 80 --labels gapwithin5 gapbelow5 --analysis_space template --template_saliency_root /space_lin1/BHB/BHB_val/val_quasiraw_roi_mni_syn --template_saliency_name saliency_mni.nii.gz --template_mask /usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz --check_affine_strict --test_mode mwu_asymptotic --n_jobs 8 --parallel_backend multiprocessing --brain_mask_mode nonzero --brain_mask_eps 1e-8
python "${PROJECT_ROOT}/code/register_saliency_to_template_ants.py" --backend fsl --analysis_dir /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all --min_age 20 --max_age 30 --labels gapwithin3 gapabove5 --input_root /space_lin1/BHB/BHB_val/val_quasiraw_roi --output_root /space_lin1/BHB/BHB_val/val_quasiraw_roi_mni_syn --template /usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz --fnirt_config none --n_jobs 4
python "${PROJECT_ROOT}/code/compute_voxelwise_group_mwu.py" --min_age 20 --max_age 30 --labels gapwithin3 gapabove5 --analysis_space template --template_saliency_root /space_lin1/BHB/BHB_val/val_quasiraw_roi_mni_syn --template_saliency_name saliency_mni.nii.gz --template_mask /usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz --check_affine_strict --test_mode mwu_asymptotic --n_jobs 8 --parallel_backend multiprocessing --brain_mask_mode nonzero --brain_mask_eps 1e-8

# python "${PROJECT_ROOT}/code/run_guided_bp_by_age_bins_norm.py" \
#   --dataset bhb_quasiraw_balanced_all \
#   --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age20_30_gapwithin3.csv --view a,s --explain_method ig --ig_steps 64 --ig_baseline mean \
#   --normalize_sum1 --clip_percentile 99.5 --alpha 0.6 --mask_inside_brain --val_original --write_saliency_to_db --brain_mask_mode nonzero
# python "${PROJECT_ROOT}/code/run_guided_bp_by_age_bins_norm.py" \
#   --dataset bhb_quasiraw_balanced_all \
#   --subjects_csv /home/yren/code/BA_fmri/analysis/bhb_quasiraw_balanced_all/bhb_quasiraw_balanced_all_val_age20_30_gapabove5.csv --view a,s --explain_method ig --ig_steps 64 --ig_baseline mean \
#   --normalize_sum1 --clip_percentile 99.5 --alpha 0.6 --mask_inside_brain --val_original --write_saliency_to_db --brain_mask_mode nonzero

# python "${PROJECT_ROOT}/code/compute_voxelwise_group_mwu.py" --min_age 20 --max_age 30 --labels gapwithin3 gapabove5 --brain_mask_mode nonzero --brain_mask_eps 1e-8
