# Pipelines

This document records the current high-level workflows of the canonical BA_fmri pipelines.

## 1. Train / Eval

```mermaid
flowchart LR
    A[labels CSV / DB_CFG] --> B[code/new_train_densenet169_BA_fmri.py]
    B --> C[analysis/<db>/<db>_best.pt]
    B --> D[analysis/<db>/<db>_age_standardizer.json]
    B --> E[analysis/<db>/<db>_val_predictions.csv]
    B --> F[analysis/<db>/<db>_val_bias.json]
    B --> G[analysis/<db>/<db>_mean_vol.npy]
    B --> H[analysis/<db>/<db>_aging_analysis.png]
    C --> I[code/eval.py]
    D --> I
    C --> J[code/test_original_densenet169_BA_fmri.py]
    D --> J
```

Current notes:
- `code/new_train_densenet169_BA_fmri.py` is the canonical training script.
- `code/generate_mean_vol.py` can also generate `mean_vol.npy` outside training.
- `code/eval.py` and `code/test_original_densenet169_BA_fmri.py` are both still present for evaluation.

## 2. Guided Backprop

```mermaid
flowchart LR
    A[val predictions CSV] --> B[code/split_val_predictions_by_age_and_resid.py]
    B --> C[selected subjects CSV]
    D[checkpoint + age_standardizer + mean_vol] --> E[code/run_guided_bp_by_age_bins_norm.py]
    C --> E
    E --> F[code/guided_backprop_norm.py]
    F --> G[analysis_figure/<train_dataset>/<input_dataset>/...png]
    F --> H[analysis_saliency/<train_dataset>/<input_dataset>/saliency.npy]
    F --> I[analysis_saliency/<train_dataset>/<input_dataset>/saliency.nii.gz]
    F --> J[optional ROI DB write]
```

Current notes:
- `code/run_guided_bp_by_age_bins_norm.py` is the batch entrypoint.
- `code/guided_backprop_norm.py` is the single-subject renderer / saliency writer.
- Figure outputs, saliency outputs, and optional ROI DB writes currently use different path systems.

## 3. ROI Generation

```mermaid
flowchart LR
    A[single T1.npy] --> C[code/make_roi_from_npy.py]
    B[selected subjects CSV or split args] --> C
    C --> D[ROI root/<subject_id>/t1.npy]
    C --> E[ROI root/<subject_id>/t1.nii.gz]
    C --> F[ROI root/<subject_id>/FAST probability maps]
    C --> G[ROI root/<subject_id>/csf gm wm masks]
    C --> H[ROI root/<subject_id>/ventricle / peri / deep_wm masks]
    C --> I[ROI root/<subject_id>/qc.png]
```

Current notes:
- `code/make_roi_from_npy.py` supports single-subject mode, explicit batch CSV mode, and split-driven batch mode.
- ROI output is organized per subject folder under the configured batch root.

## 4. ROI Density / Voxelwise Stats

```mermaid
flowchart LR
    A[ROI root/<subject_id>/ + saliency.npy] --> B[code/compute_roi_saliency_density.py]
    B --> C[analysis_saliency_density/<train_dataset>/<input_dataset>/<run_tag>/*.csv]
    C --> D[plot scripts / manual comparison]
    C --> E[code/backfill_relative_density_csv.py]
    F[group CSVs in analysis/<dataset>] --> G[code/compute_voxelwise_group_mwu.py]
    H[ROI root or template-space saliency root] --> G
    G --> I[analysis_voxelwise/.../voxelwise outputs]
    G --> J[optional QC CSV / JSON]
```

Current notes:
- `code/compute_roi_saliency_density.py` is the canonical ROI summary step.
- `code/backfill_relative_density_csv.py` is maintenance-only and mutates existing density CSVs.
- `code/compute_voxelwise_group_mwu.py` supports native-space and template-space workflows.

