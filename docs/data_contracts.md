# Data Contracts

This document records the current CSV, path, and filename contracts used by the canonical BA_fmri pipelines.

## 1. CSV Schemas

### 1.1 Split input CSV

Required columns:

| Column | Required | Notes |
| --- | --- | --- |
| `path` | yes | Source volume path |
| `y_true_year` | yes | Ground-truth age |
| `y_pred_year` | yes | Predicted age |
| `resid_year` | yes | Prediction residual |
| `subject` or `subject_id` | yes | At least one of the two must exist |

Used by:
- `code/split_val_predictions_by_age_and_resid.py`
- `code/run_guided_bp_by_age_bins_norm.py`
- `code/make_roi_from_npy.py`
- `code/compute_roi_saliency_density.py`

### 1.2 Split output CSV

Current output columns:

| Column | Required downstream | Notes |
| --- | --- | --- |
| `path` | yes | Used to locate source subject volume |
| `subject` | preferred | Some scripts fall back to parsing from `path` |
| `age_label` | optional | Copied from labels or `y_true_year` |
| `y_true_year` | yes | Used by guided BP, density, and stats |
| `y_pred_year` | yes | Used by density scripts |
| `resid_year` | yes | Used by gap workflows |
| `abs_error` | yes | Used for ranking / selection |
| `age_bin` | optional but common | Used for bin summaries |

### 1.3 ROI saliency density CSV

Current output columns:

| Column | Required | Notes |
| --- | --- | --- |
| `subject_id` | yes | Subject folder key |
| `age` | yes | True age |
| `pred_age` | yes | Predicted age |
| `resid_year` | yes | `pred_age - age` |
| `roi` | yes | ROI label |
| `n_voxels` | yes | ROI voxel count |
| `saliency_sum` | yes | Saliency sum inside ROI |
| `density` | yes | Mean saliency in ROI |
| `relative_density` | yes | Density normalized by whole-brain mean saliency |

### 1.4 Voxelwise group CSV expectation

Current file lookup pattern:

```text
analysis/<dataset_key>/<dataset_key>_val_age<min>_<max>_<label>.csv
```

Expected contents:
- at least one of `path` or `subject`
- optionally `y_true_year` and `y_pred_year`

## 2. Analysis Directory Hierarchy

### 2.1 Training outputs

```text
analysis/<db>/
  <db>_best.pt
  <db>_age_standardizer.json
  <db>_val_predictions.csv
  <db>_val_bias.json
  <db>_mean_vol.npy
  <db>_mean_vol_meta.json
  <db>_aging_analysis.png
```

### 2.2 Figure outputs

```text
analysis_figure/<train_dataset>/<input_dataset_or_input_dataset_comparable>/
```

### 2.3 Saliency volume outputs

```text
analysis_saliency/<train_dataset>/<input_dataset_or_input_dataset_comparable>/
```

### 2.4 ROI saliency density outputs

```text
analysis_saliency_density/<train_dataset>/<input_dataset>/<run_tag>/
```

### 2.5 Voxelwise stats outputs

```text
analysis_voxelwise/<dataset_key>/<dataset_key>_<analysis_space>_voxelwise_mwu_age<min>_<max>_<good>_vs_<bad>/
```

## 3. Subject Folder Naming

Current subject folder contract:

```text
<roi_root>/<subject_id>/
```

Current `subject_id` expectation:
- usually `sub-<digits>`
- can be derived from filename, `subject`, or `path`

Current ROI folder contents:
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
- optional saliency writes from `code/guided_backprop_norm.py`

## 4. Saliency and ROI Filename Rules

### 4.1 Split CSV names

Bins mode:

```text
<prefix>_bins_<age_min>_<age_max>_step<age_step>_<mae_rank><k_per_bin>.csv
```

Gap mode:

```text
<prefix>_age<age_min>_<age_max>_gapwithin<thr>.csv
<prefix>_age<age_min>_<age_max>_gapbelow<thr>.csv
<prefix>_age<age_min>_<age_max>_gapabove<thr>.csv
```

### 4.2 Guided BP figure names

Current behavior:
- figure root is re-derived inside `code/guided_backprop_norm.py`
- filename gets age prefix and view prefix
- signed figure appends `_signed`
- flip-test figure appends `_fliptest`
- flip metrics JSON appends `_fliptest_metrics` unless explicitly overridden

### 4.3 Saliency volume names

Current names:
- `saliency.npy`
- `saliency.nii.gz`
- optional signed variants when enabled

Current location:
- under `analysis_saliency/<train_dataset>/<input_dataset_dir>/`
- optional copy under `<roi_root>/<subject_id>/`

### 4.4 ROI density CSV name

Current pattern:

```text
age-<age_tag>_<subject_id>_roi_saliency_density.csv
```

Examples:
- `age-20p0_sub-110893004866_roi_saliency_density.csv`
- `age-70p5_sub-884084203320_roi_saliency_density.csv`

## 5. Strong Required Fields

The following fields are strong dependencies and should be treated as contract-critical during refactoring:

| Field | Why it is strong |
| --- | --- |
| `path` | Used to resolve input volumes and often to infer dataset / subject |
| `subject` or `subject_id` | Used to map rows to subject folders |
| `y_true_year` | Used in selection, guided BP titles, density, and voxelwise workflows |
| `y_pred_year` | Used in density and residual workflows |
| `resid_year` | Used in gap selection |
| `abs_error` | Used in ranking and bins mode |
| `age_bin` | Used in grouped summaries and sanity checks |

For ROI density batch mode, the subjects CSV should contain:
- `y_true_year`
- `y_pred_year`
- at least one of `path` or `subject`

For voxelwise MWU group CSVs, the file should contain:
- at least one of `path` or `subject`

## 6. Current Frozen Inconsistencies

These are current-state facts, not documentation bugs:

- `code/eval.py` and `code/test_original_densenet169_BA_fmri.py` overlap in role.
- Figure root, saliency root, and ROI DB root are different path systems.
- Naming helpers such as `_tag_number(...)` and `_default_prefix(...)` are duplicated across multiple scripts.
- Subject extraction and dataset inference each exist in multiple slightly different implementations.

Refactoring should preserve these observable contracts first, then unify the helper implementations behind them.

