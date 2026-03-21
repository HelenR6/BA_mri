# Phase 0: Current Contracts Freeze

This document freezes the current observable contracts of the canonical BA_fmri pipelines before Phase 1 refactoring.

Scope:
- Record current canonical entrypoints.
- Record current input/output artifacts and naming behavior.
- Record current path-derivation rules and known inconsistencies.
- Do not propose behavior changes here.

## Canonical Entrypoints

| Script | Canonical role | Primary inputs | Primary outputs | Main downstream consumers |
| --- | --- | --- | --- | --- |
| `code/new_train_densenet169_BA_fmri.py` | Main training entrypoint | `--db`, dataset config in `DB_CFG` | `analysis/<db>/<db>_best.pt`, `age_standardizer.json`, `val_predictions.csv`, `val_bias.json`, `mean_vol.npy`, `mean_vol_meta.json`, aging plot | `code/guided_backprop_norm.py`, `code/generate_mean_vol.py`, evaluation scripts |
| `code/generate_mean_vol.py` | Standalone mean-volume generation | `--db` or explicit train CSV / labels CSV | `analysis/<db>/<db>_mean_vol.npy` plus metadata JSON | IG baseline in `code/guided_backprop_norm.py` |
| `code/eval.py` | Legacy evaluation entrypoint | train db, test db, model root / overrides | predictions CSV plus analysis PNG / stats in model db dir | manual analysis |
| `code/test_original_densenet169_BA_fmri.py` | Evaluation against predefined DB config | `--db`, `--test_db`, checkpoint root | `val_predictions_<test_db>.csv`, `val_bias_<test_db>.json`, optional PNG | split / analysis workflows when original-order predictions are needed |
| `code/split_val_predictions_by_age_and_resid.py` | Canonical subject-selection CSV generator | split-input CSV with required columns | one bins CSV or one-to-three gap CSVs | guided batch, ROI batch, saliency-density batch |
| `code/run_guided_bp_by_age_bins_norm.py` | Canonical batch guided-backprop runner | analysis dataset, split args or `subjects_csv` | selected-subject CSV, reference supplement CSV, guided backprop figures via `code/guided_backprop_norm.py`, saliency volumes via `code/guided_backprop_norm.py` | ROI generation, density analysis, manual review |
| `code/guided_backprop_norm.py` | Canonical single-subject saliency generator | checkpoint, input volume, explain/vis flags | figures under `analysis_figure`, saliency `.npy` and `.nii.gz` under `analysis_saliency`, optional per-subject writes into ROI DB, optional flip metrics JSON | ROI generation / saliency-density / voxelwise stats |
| `code/make_roi_from_npy.py` | Canonical ROI generation entrypoint | single T1 `.npy`, batch CSV, or split args | per-subject ROI folder with `t1`, FAST probability maps, masks, optional `qc.png` | `code/compute_roi_saliency_density.py`, `code/backfill_relative_density_csv.py`, `code/compute_voxelwise_group_mwu.py` |
| `code/compute_roi_saliency_density.py` | Canonical ROI saliency summary | single ROI dir, subjects CSV, or split args | per-subject ROI density CSVs under `analysis_saliency_density/<train_dataset>/<input_dataset>/<run_tag>/` | plots, MWU analysis, CSV backfill |
| `code/backfill_relative_density_csv.py` | In-place recompute for existing ROI density CSVs | existing density CSV tree plus ROI root | overwritten / updated ROI density CSVs | maintenance only |
| `code/compute_voxelwise_group_mwu.py` | Canonical voxelwise group-comparison | analysis CSV group labels plus ROI or template saliency root | voxelwise NIfTI outputs plus optional QC CSV/JSON | final statistics / visualization |

## Current Artifact Contracts

### 1. Training Outputs

Canonical producer: `code/new_train_densenet169_BA_fmri.py`

Current default output root:
- `analysis/<db>/`

Current default artifacts:
- `<db>_best.pt`
- `<db>_age_standardizer.json`
- `<db>_val_predictions.csv`
- `<db>_val_bias.json`
- `<db>_mean_vol.npy`
- `<db>_mean_vol_meta.json`
- `<db>_aging_analysis.png`

Notes:
- Output names are always prefixed with `<db>_` through `with_db_prefix(...)`.
- `mean_vol` generation is coupled to training unless disabled.
- Training dataset resolution comes from `DB_CFG` in this script.

### 2. Evaluation Outputs

Current producers:
- `code/eval.py`
- `code/test_original_densenet169_BA_fmri.py`

Current behavior:
- `code/eval.py` writes a predictions CSV and then calls `code/analyze_predictions.py`.
- `code/test_original_densenet169_BA_fmri.py` writes test-db-specific predictions / bias outputs in the resolved model output directory.

Notes:
- Evaluation contracts are duplicated across two scripts.
- Dataset config is not yet centralized.

### 3. Split / Subject-Selection CSVs

Canonical producer: `code/split_val_predictions_by_age_and_resid.py`

Required input CSV columns:
- `path`
- `y_true_year`
- `y_pred_year`
- `resid_year`
- either `subject` or `subject_id`

Produced CSV columns:
- `path`
- `subject`
- `age_label`
- `y_true_year`
- `y_pred_year`
- `resid_year`
- `abs_error`
- `age_bin`

Bins-mode filename contract:
- `<prefix>_bins_<age_min>_<age_max>_step<age_step>_<mae_rank><k_per_bin>.csv`

Gap-mode filename contract:
- `<prefix>_age<age_min>_<age_max>_gapwithin<thr>.csv`
- `<prefix>_age<age_min>_<age_max>_gapbelow<thr>.csv`
- `<prefix>_age<age_min>_<age_max>_gapabove<thr>.csv`

Notes:
- `prefix` defaults from input CSV stem after removing `_predictions` or `_predictions_original`.
- `code/run_guided_bp_by_age_bins_norm.py`, `code/make_roi_from_npy.py`, and `code/compute_roi_saliency_density.py` each re-implement portions of this naming logic today.

### 4. Guided Backprop Batch Outputs

Canonical batch producer: `code/run_guided_bp_by_age_bins_norm.py`

Selection inputs:
- `--subjects_csv`, or
- split parameters (`age_min`, `age_max`, `age_step`, `k_per_bin`, `mae_rank`), or
- gap parameters (`age_min`, `age_max`, `gap_threshold`, `group`)

Selection side effects:
- selected-subject CSV is saved or reused
- reference-dataset mode may save supplemented reference CSVs

Delegated rendering / saliency generation:
- per selected subject, the script shells into `code/guided_backprop_norm.py`

Current batch-level naming behavior:
- selected CSV may live in `analysis/<dataset>/...`
- direct figure stub passed to guided script is currently `/home/yren/code/BA_fmri/guided_bp`
- actual figure output directory is not controlled by the batch runner; it is re-derived inside `code/guided_backprop_norm.py`

### 5. Single-Subject Guided Backprop Outputs

Canonical producer: `code/guided_backprop_norm.py`

Current path derivation rules:
- train dataset is inferred from checkpoint path
- input dataset is inferred from input file path
- if both `vmin` and `vmax` are set, input dataset dir becomes `<input_dataset>_comparable`

Current figure output root:
- `analysis_figure/<train_dataset>/<input_dataset_dir>/`

Current saliency output root:
- `analysis_saliency/<train_dataset>/<input_dataset_dir>/`

Current optional per-subject ROI DB write root:
- `/space_lin1/BHB/BHB_val/val_quasiraw_roi/<subject_id>/`

Current figure naming contract:
- age prefix and view prefix are inserted into the output filename
- signed output appends `_signed`
- flip-test PNG appends `_fliptest`
- flip metrics JSON appends `_fliptest_metrics` unless overridden

Current saliency volume contract:
- `saliency.npy`
- `saliency.nii.gz`
- optional signed variants when enabled
- saved with identity affine in RAS convention for generated NIfTI outputs

Notes:
- Figure outputs and saliency outputs use different root derivation rules than ROI DB writes.
- This is a frozen inconsistency for Phase 0, not yet a bugfix target.

### 6. ROI Folder Contract

Canonical producer: `code/make_roi_from_npy.py`

Current per-subject folder rule:
- `<batch_out_root>/<subject_id>/`

Current default ROI root:
- `/space_lin1/BHB/BHB_val/val_quasiraw_roi`

Current per-subject artifacts:
- `t1.npy`
- `t1.nii.gz`
- `fast_pve_0.nii.gz`
- `fast_pve_1.nii.gz`
- `fast_pve_2.nii.gz`
- `csf_prob.nii.gz`
- `gm_prob.nii.gz`
- `wm_prob.nii.gz`
- `csf_mask.nii.gz`
- `gm_mask.nii.gz`
- `wm_mask.nii.gz`
- `ventricle_mask.nii.gz`
- `periventricular_shell_k<shell_k>.nii.gz`
- `periventricular_plus_ventricle_mask.nii.gz`
- `deep_wm_mask.nii.gz`
- optional `qc.png`

Notes:
- Single-subject mode and batch mode share the same folder content contract.
- Batch mode may source subjects from an explicit CSV or via split-parameter auto-generation.

### 7. ROI Saliency Density Outputs

Canonical producer: `code/compute_roi_saliency_density.py`

Current output root contract:
- `analysis_saliency_density/<train_dataset>/<input_dataset>/<run_tag>/`

Current per-subject filename contract:
- `age-<age_tag>_<subject_id>_roi_saliency_density.csv`

Current CSV columns:
- `subject_id`
- `age`
- `pred_age`
- `resid_year`
- `roi`
- `n_voxels`
- `saliency_sum`
- `density`
- `relative_density`

Current whole-brain reference contract:
- relative density denominator uses `normalize01(t1) > brain_mask_thr`

Current ROI labels:
- `GM`
- `WM`
- `CSF`
- `center_box<percent>`
- `deep_wm`
- `ventricle`
- `periventricular`
- `peri_vent`

Notes:
- `run_tag` is currently derived from the subjects CSV stem suffix after the last underscore.
- This rule should be preserved during Phase 1 unless intentionally replaced.

### 8. Relative-Density Backfill

Canonical producer: `code/backfill_relative_density_csv.py`

Current behavior:
- scans existing ROI density CSVs
- recomputes `relative_density`
- overwrites in place by default

Current assumptions:
- each ROI CSV filename contains `sub-<digits>`
- matching ROI folder exists under `roi_root/<subject_id>/`
- `saliency.npy` and `t1.npy` or `t1.nii.gz` exist in that folder

### 9. Voxelwise MWU Outputs

Canonical producer: `code/compute_voxelwise_group_mwu.py`

Current group CSV lookup contract:
- `analysis/<dataset_key>/<dataset_key>_val_age<min>_<max>_<label>.csv`

Current default output root:
- `analysis_voxelwise/<dataset_key>/<dataset_key>_<analysis_space>_voxelwise_mwu_age<min>_<max>_<good>_vs_<bad>/`

Current output artifacts:
- voxelwise NIfTI outputs written via `save_nifti(...)`
- optional `qc_overlap_sum_per_subject.csv`
- optional `qc_overlap_sum_summary.json`

Current saliency source contract:
- native mode reads subject folders under ROI root
- template mode reads pre-registered saliency under template root

## Shared Naming / Path Functions Repeated Today

The following logic is currently duplicated and is Phase 1 extraction scope:

- `_tag_number(...)`
- `_default_prefix(...)`
- bins-mode output filename builders
- gap-mode output filename builders
- subject-id extraction from `path`, `subject`, or filenames
- input dataset inference from source path prefixes
- train dataset inference from checkpoint or saliency directory
- split-input CSV validation
- split-input CSV construction from predictions + labels
- "reuse if exists, otherwise generate" split CSV orchestration

## Frozen Current Dependencies

Current strong dependencies between canonical scripts:

- `code/new_train_densenet169_BA_fmri.py` -> produces checkpoint / age standardizer / mean volume used by saliency or eval.
- `code/generate_mean_vol.py` -> shares dataset config and transform logic with training.
- `code/split_val_predictions_by_age_and_resid.py` -> selection source for guided batch, ROI batch, and density batch.
- `code/run_guided_bp_by_age_bins_norm.py` -> drives `code/guided_backprop_norm.py`.
- `code/guided_backprop_norm.py` -> may write saliency into ROI folders consumed by ROI and density scripts.
- `code/make_roi_from_npy.py` -> prepares subject ROI folders consumed by density and voxelwise scripts.
- `code/compute_roi_saliency_density.py` -> writes CSVs later read by plotting or manually compared.
- `code/backfill_relative_density_csv.py` -> mutates prior density CSVs in place.
- `code/compute_voxelwise_group_mwu.py` -> expects group CSV naming produced upstream.

## Frozen Inconsistencies

These are intentionally recorded, not resolved, in Phase 0:

1. Dataset config is duplicated across training / eval / test scripts.
2. Split helper logic is duplicated across selection, ROI, and density scripts.
3. Subject extraction logic is duplicated with slightly different fallback rules.
4. Figure output root, saliency output root, and ROI DB write root are separate systems.
5. Evaluation has two partially overlapping entrypoints: `code/eval.py` and `code/test_original_densenet169_BA_fmri.py`.
6. Legacy / recovered variants remain in the repo root and are not yet archived.

## Phase 1 Extraction Target

Phase 1 should preserve all contracts above while extracting:
- `core/naming.py`
- `core/subjects.py`
- `core/csv_contracts.py`
- `selection/split_csv.py`

Definition of success for Phase 1:
- no CLI flag changes
- no output path changes
- no output filename changes
- no schema changes
- no algorithmic changes

