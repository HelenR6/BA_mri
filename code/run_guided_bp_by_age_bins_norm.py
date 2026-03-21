#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_ROOT.parent
FIGURE_ROOT_DEFAULT = str(PROJECT_ROOT / "analysis_figure")
ANALYSIS_BASE_DEFAULT = str(PROJECT_ROOT / "analysis")
SPLIT_SCRIPT_DEFAULT = str(CODE_ROOT / "split_val_predictions_by_age_and_resid.py")
GUIDED_SCRIPT_DEFAULT = str(CODE_ROOT / "guided_backprop_norm.py")
INPUT_PREFIXES = ("/space_lin1", "/home/yren/data")


def resolve_dataset_key(analysis_base: str, dataset: str) -> str:
    if os.path.isdir(os.path.join(analysis_base, dataset)):
        return dataset

    alias_candidates = []
    if dataset.startswith("bhb_quasiraw_balanced_") and "_all_" not in dataset:
        alias_candidates.append(dataset.replace("bhb_quasiraw_balanced_", "bhb_quasiraw_balanced_all_", 1))

    alias_candidates.extend(sorted([
        d for d in os.listdir(analysis_base)
        if os.path.isdir(os.path.join(analysis_base, d)) and d.startswith(dataset)
    ]))

    if len(alias_candidates) == 1 and os.path.isdir(os.path.join(analysis_base, alias_candidates[0])):
        return alias_candidates[0]

    raise FileNotFoundError(
        f"Cannot resolve dataset={dataset} under {analysis_base}. "
        f"Checked exact match and aliases: {alias_candidates}"
    )


def find_analysis_artifacts(analysis_base: str, dataset: str, val_original: bool = False) -> Tuple[str, str]:
    ds_dir = os.path.join(analysis_base, dataset)
    if not os.path.isdir(ds_dir):
        raise FileNotFoundError(f"Dataset analysis directory not found: {ds_dir}")

    ckpt = os.path.join(ds_dir, f"{dataset}_best.pt")
    if val_original:
        pred_csv_candidates = [
            os.path.join(ds_dir, f"{dataset}_val_predictions_original.csv"),
            os.path.join(ds_dir, f"{dataset}_val_predictions.csv"),
        ]
    else:
        pred_csv_candidates = [
            os.path.join(ds_dir, f"{dataset}_val_predictions.csv"),
        ]
    pred_csv = next((p for p in pred_csv_candidates if os.path.exists(p)), pred_csv_candidates[-1])

    if not os.path.exists(ckpt):
        cands = sorted(glob.glob(os.path.join(ds_dir, "*best*.pt")))
        if not cands:
            raise FileNotFoundError(f"Cannot find checkpoint under: {ds_dir}")
        ckpt = cands[0]

    if not os.path.exists(pred_csv):
        cands = sorted(glob.glob(os.path.join(ds_dir, "*val_predictions*.csv")))
        if not cands:
            raise FileNotFoundError(f"Cannot find val prediction CSV under: {ds_dir}")
        pred_csv = cands[0]

    return ckpt, pred_csv


def find_val_labels_csv(labels_base: str, dataset: str, val_original: bool = False) -> str:
    if val_original:
        original_labels = os.path.join(labels_base, "labels_quasiraw.csv")
        if os.path.exists(original_labels):
            return original_labels
        raise FileNotFoundError(
            f"val_original=True but labels_quasiraw.csv not found under: {labels_base}"
        )

    # Example:
    # dataset=bhb_quasiraw_balanced_all_6_35 -> labels_quasiraw_balanced_all_6_35.csv
    suffix = dataset[4:] if dataset.startswith("bhb_") else dataset
    expected = os.path.join(labels_base, f"labels_{suffix}.csv")
    if os.path.exists(expected):
        return expected

    # Fallback: best effort by suffix match.
    cands = sorted(glob.glob(os.path.join(labels_base, f"*{suffix}*.csv")))
    if cands:
        return cands[0]

    raise FileNotFoundError(
        f"Cannot find val labels CSV for dataset={dataset} under {labels_base}. "
        f"Tried: {expected}"
    )


def make_age_bins(age_min: float, age_max: float, age_step: float) -> Tuple[List[float], List[str]]:
    if age_step <= 0:
        raise ValueError("age_step must be > 0")
    if age_max <= age_min:
        raise ValueError("age_max must be > age_min")

    edges = list(np.arange(age_min, age_max + age_step, age_step))
    if edges[-1] < age_max:
        edges.append(age_max)
    if edges[-1] > age_max:
        edges[-1] = age_max

    labels = [f"{int(edges[i])}-{int(edges[i + 1])}" for i in range(len(edges) - 1)]
    return edges, labels


def infer_input_dataset(input_path: str) -> str:
    norm_path = os.path.normpath(str(input_path))
    for prefix in INPUT_PREFIXES:
        norm_prefix = os.path.normpath(prefix)
        rel = os.path.relpath(norm_path, norm_prefix)
        if rel == "." or rel.startswith(".."):
            continue
        first = rel.split(os.sep, 1)[0]
        if first:
            return first
    return "unknown_input_dataset"


def infer_input_dataset_dir(input_path: str, vmin: float, vmax: float) -> str:
    ds = infer_input_dataset(input_path)
    if vmin is not None and vmax is not None:
        return f"{ds}_comparable"
    return ds


def parse_view_short_list(view_arg: str) -> List[str]:
    tokens = str(view_arg).replace(",", " ").replace("+", " ").split()
    out = []
    for tok in tokens:
        key = tok.strip().lower()
        if key not in {"a", "c", "s"}:
            raise ValueError(
                f"Unsupported view token '{tok}'. Use a/c/s or comma-separated like 'a,s'."
            )
        if key not in out:
            out.append(key)
    if not out:
        raise ValueError("At least one view must be provided via --view.")
    return out


def _has_view_figure_for_subject(fig_dir: str, subject_base: str, view_short: str) -> bool:
    if not os.path.isdir(fig_dir):
        return False
    cands = glob.glob(os.path.join(fig_dir, f"*{subject_base}*.png"))
    for fp in cands:
        name = os.path.basename(fp)
        if f"_{view_short}_" in name or name.endswith(f"_{view_short}.png"):
            return True
    return False


def select_missing_reference_figures(
    selected: pd.DataFrame,
    reference_dataset: str,
    views: List[str],
    vmin: float,
    vmax: float,
    figure_root: str,
) -> pd.DataFrame:
    missing_idx = []
    for idx, row in selected.iterrows():
        path = str(row["path"])
        subj_base = os.path.splitext(os.path.basename(path))[0]
        input_ds_dir = infer_input_dataset_dir(path, vmin=vmin, vmax=vmax)
        fig_dir = os.path.join(figure_root, reference_dataset, input_ds_dir)
        if not all(_has_view_figure_for_subject(fig_dir, subj_base, v) for v in views):
            missing_idx.append(idx)
    return selected.loc[missing_idx].reset_index(drop=True)


def load_subject_filter_set(subject_csv: str) -> Tuple[set, set]:
    df = pd.read_csv(subject_csv)
    path_set = set()
    subject_set = set()

    if "path" in df.columns:
        path_set = set(df["path"].astype(str).tolist())
        subject_set = set(os.path.basename(p) for p in path_set)
    elif "subject" in df.columns:
        subject_set = set(df["subject"].astype(str).tolist())
    else:
        raise ValueError(f"{subject_csv} must contain 'path' or 'subject' column")

    return path_set, subject_set


def _default_augmented_reference_csv_path(reference_subject_csv: str, target_dataset: str) -> str:
    root, ext = os.path.splitext(reference_subject_csv)
    return f"{root}_supplemented_for_{target_dataset}{ext}"


def augment_reference_subject_csv(
    reference_subject_csv: str,
    selected_joint: pd.DataFrame,
    target_dataset: str,
    age_min: float,
    age_max: float,
    age_step: float,
    out_csv: str = None,
) -> Tuple[str, int]:
    ref_df = pd.read_csv(reference_subject_csv).copy()
    if "path" not in ref_df.columns and "subject" not in ref_df.columns:
        raise ValueError(f"{reference_subject_csv} must contain 'path' or 'subject' column")

    if "path" in ref_df.columns:
        key_col = "path"
        existing = set(ref_df["path"].astype(str).tolist())
        missing = selected_joint[~selected_joint["path"].astype(str).isin(existing)].copy()
    else:
        key_col = "subject"
        existing = set(ref_df["subject"].astype(str).tolist())
        missing = selected_joint[~selected_joint["subject"].astype(str).isin(existing)].copy()

    if len(missing) == 0:
        out = out_csv or _default_augmented_reference_csv_path(reference_subject_csv, target_dataset)
        ref_df.to_csv(out, index=False)
        return out, 0

    edges, labels_txt = make_age_bins(age_min, age_max, age_step)
    missing["age_bin"] = pd.cut(
        missing["y_true_year"],
        bins=edges,
        labels=labels_txt,
        right=True,
        include_lowest=True,
    )

    add_rows = pd.DataFrame(index=missing.index)
    for col in ref_df.columns:
        if col in missing.columns:
            add_rows[col] = missing[col]
            continue
        if col == "y_pred_year" and "y_pred_year_ref" in missing.columns:
            add_rows[col] = missing["y_pred_year_ref"]
        elif col == "resid_year" and "resid_year_ref" in missing.columns:
            add_rows[col] = missing["resid_year_ref"]
        elif col == "abs_error" and "abs_error_ref" in missing.columns:
            add_rows[col] = missing["abs_error_ref"]
        elif col == "subject":
            add_rows[col] = missing["subject"]
        elif col == "path":
            add_rows[col] = missing["path"]
        elif col == "y_true_year":
            add_rows[col] = missing["y_true_year"]
        else:
            add_rows[col] = np.nan

    augmented = pd.concat([ref_df, add_rows], axis=0, ignore_index=True)
    if key_col in augmented.columns:
        augmented = augmented.drop_duplicates(subset=[key_col], keep="first")

    out = out_csv or _default_augmented_reference_csv_path(reference_subject_csv, target_dataset)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    augmented.to_csv(out, index=False)
    return out, int(len(add_rows))


def load_predictions_with_labels(pred_csv: str, labels_csv: str, tag: str) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv).reset_index(drop=True)
    labels = pd.read_csv(labels_csv).reset_index(drop=True)

    required_pred = {"y_true_year", "y_pred_year", "resid_year"}
    required_labels = {"path", "age"}
    if not required_pred.issubset(pred.columns):
        raise ValueError(f"{pred_csv} missing required columns {required_pred}")
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"{labels_csv} missing required columns {required_labels}")
    if len(pred) != len(labels):
        raise ValueError(f"Row mismatch: pred={len(pred)} labels={len(labels)}")

    df = pd.DataFrame()
    df["path"] = labels["path"].astype(str)
    df["subject"] = df["path"].map(lambda p: os.path.basename(p))
    df[f"age_label_{tag}"] = labels["age"].astype(float)
    df[f"y_true_year_{tag}"] = pred["y_true_year"].astype(float)
    df[f"y_pred_year_{tag}"] = pred["y_pred_year"].astype(float)
    df[f"resid_year_{tag}"] = pred["resid_year"].astype(float)
    df[f"abs_error_{tag}"] = df[f"resid_year_{tag}"].abs()
    return df


def select_subjects_by_bins(
    pred_csv: str,
    labels_csv: str,
    age_min: float,
    age_max: float,
    age_step: float,
    k_per_bin: int,
    mae_rank: str = "top",
) -> pd.DataFrame:
    base = load_predictions_with_labels(pred_csv, labels_csv, tag="target")
    df = pd.DataFrame()
    df["path"] = base["path"]
    df["subject"] = base["subject"]
    df["age_label"] = base["age_label_target"]
    df["y_true_year"] = base["y_true_year_target"]
    df["y_pred_year"] = base["y_pred_year_target"]
    df["resid_year"] = base["resid_year_target"]
    df["abs_error"] = base["abs_error_target"]

    edges, labels_txt = make_age_bins(age_min, age_max, age_step)
    df["age_bin"] = pd.cut(
        df["y_true_year"],
        bins=edges,
        labels=labels_txt,
        right=True,
        include_lowest=True,
    )

    selected = []
    ascending = (str(mae_rank).lower() != "bottom")
    for b in labels_txt:
        group = df[df["age_bin"] == b].sort_values("abs_error", ascending=ascending)
        picked = group.head(k_per_bin)
        if len(picked) < k_per_bin:
            print(f"[WARN] age bin {b}: only {len(picked)} samples (requested {k_per_bin})")
        selected.append(picked)

    out = pd.concat(selected, axis=0).reset_index(drop=True)
    return out


def select_subjects_joint_by_bins(
    target_pred_csv: str,
    target_labels_csv: str,
    reference_pred_csv: str,
    reference_labels_csv: str,
    age_min: float,
    age_max: float,
    age_step: float,
    k_per_bin: int,
    mae_rank: str = "top",
) -> pd.DataFrame:
    target = load_predictions_with_labels(target_pred_csv, target_labels_csv, tag="target")
    reference = load_predictions_with_labels(reference_pred_csv, reference_labels_csv, tag="ref")

    merged = target.merge(reference, on="path", how="inner", suffixes=("_targetmeta", "_refmeta"))
    if len(merged) == 0:
        raise ValueError("No overlapping subjects between target and reference datasets (matched by path).")

    # Keep one subject column.
    if "subject_targetmeta" in merged.columns and "subject_refmeta" in merged.columns:
        merged["subject"] = merged["subject_targetmeta"]
        merged = merged.drop(columns=["subject_targetmeta", "subject_refmeta"])
    elif "subject" not in merged.columns:
        merged["subject"] = merged["path"].map(lambda p: os.path.basename(p))

    # Use reference true age as canonical filter axis (normally identical to target for overlaps).
    merged["y_true_year"] = merged["y_true_year_ref"]
    merged["joint_max_abs_error"] = merged[["abs_error_target", "abs_error_ref"]].max(axis=1)
    merged["joint_sum_abs_error"] = merged["abs_error_target"] + merged["abs_error_ref"]

    edges, labels_txt = make_age_bins(age_min, age_max, age_step)
    merged["age_bin"] = pd.cut(
        merged["y_true_year"],
        bins=edges,
        labels=labels_txt,
        right=True,
        include_lowest=True,
    )

    selected = []
    ascending = (str(mae_rank).lower() != "bottom")
    for b in labels_txt:
        group = merged[merged["age_bin"] == b].sort_values(
            ["joint_max_abs_error", "joint_sum_abs_error"], ascending=[ascending, ascending]
        )
        picked = group.head(k_per_bin)
        if len(picked) < k_per_bin:
            print(f"[WARN] age bin {b}: only {len(picked)} overlap samples (requested {k_per_bin})")
        selected.append(picked)

    out = pd.concat(selected, axis=0).reset_index(drop=True)
    return out


def select_subjects_from_reference_csv(
    reference_csv: str,
    age_min: float,
    age_max: float,
    reference_age_col: str = "y_true_year",
) -> pd.DataFrame:
    ref = pd.read_csv(reference_csv).copy()
    if "path" not in ref.columns:
        raise ValueError(f"{reference_csv} must contain column 'path'")

    if reference_age_col not in ref.columns:
        fallback_cols = ["y_true_year", "age_label", "age"]
        found = next((c for c in fallback_cols if c in ref.columns), None)
        if found is None:
            raise ValueError(
                f"{reference_csv} missing age column '{reference_age_col}' "
                f"and no fallback in {fallback_cols}"
            )
        reference_age_col = found

    ref["y_true_year"] = ref[reference_age_col].astype(float)
    # Reference-mode filter uses half-open interval: [age_min, age_max)
    ref = ref[(ref["y_true_year"] >= age_min) & (ref["y_true_year"] < age_max)].copy()
    ref["subject"] = ref["path"].map(lambda p: os.path.basename(str(p)))

    if "abs_error" in ref.columns:
        ref = ref.sort_values(["abs_error", "y_true_year"], ascending=[True, True]).reset_index(drop=True)
    else:
        ref = ref.sort_values("y_true_year", ascending=True).reset_index(drop=True)

    return ref


def load_selected_subjects_csv(subjects_csv: str) -> pd.DataFrame:
    sel = pd.read_csv(subjects_csv).copy()
    if "path" not in sel.columns:
        raise ValueError(f"{subjects_csv} must contain column 'path'")

    if "y_true_year" not in sel.columns:
        fallback_cols = ["age_label", "age"]
        found = next((c for c in fallback_cols if c in sel.columns), None)
        if found is None:
            raise ValueError(
                f"{subjects_csv} must contain 'y_true_year' "
                f"or fallback in {fallback_cols}"
            )
        sel["y_true_year"] = sel[found].astype(float)
    else:
        sel["y_true_year"] = sel["y_true_year"].astype(float)

    if "subject" not in sel.columns:
        sel["subject"] = sel["path"].map(lambda p: os.path.basename(str(p)))

    return sel.reset_index(drop=True)


def _tag_number(x: float) -> str:
    s = f"{float(x):g}"
    return s.replace("-", "m").replace(".", "p")


def _default_split_prefix(input_csv: str) -> str:
    stem = os.path.splitext(os.path.basename(input_csv))[0]
    if stem.endswith("_predictions_original"):
        return stem[: -len("_predictions_original")]
    if stem.endswith("_predictions"):
        return stem[: -len("_predictions")]
    return stem


def _split_bins_output_path(
    output_dir: str,
    prefix: str,
    age_min: float,
    age_max: float,
    age_step: float,
    mae_rank: str,
    k_per_bin: int,
) -> str:
    return os.path.join(
        output_dir,
        f"{prefix}_bins_{_tag_number(age_min)}_{_tag_number(age_max)}_step{_tag_number(age_step)}_{mae_rank}{int(k_per_bin)}.csv",
    )


def _split_gap_output_paths(
    output_dir: str,
    prefix: str,
    age_min: float,
    age_max: float,
    gap_threshold: float,
) -> dict:
    age_tag = f"age{_tag_number(age_min)}_{_tag_number(age_max)}"
    thr_tag = _tag_number(gap_threshold)
    return {
        "within": os.path.join(output_dir, f"{prefix}_{age_tag}_gapwithin{thr_tag}.csv"),
        "below": os.path.join(output_dir, f"{prefix}_{age_tag}_gapbelow{thr_tag}.csv"),
        "above": os.path.join(output_dir, f"{prefix}_{age_tag}_gapabove{thr_tag}.csv"),
    }


def _csv_has_required_split_columns(path: str) -> bool:
    try:
        head = pd.read_csv(path, nrows=1)
    except Exception:
        return False
    required = {"path", "y_true_year", "y_pred_year", "resid_year"}
    subject_ok = ("subject" in head.columns) or ("subject_id" in head.columns)
    return required.issubset(set(head.columns)) and subject_ok


def build_split_input_csv_from_pred_and_labels(
    pred_csv: str,
    labels_csv: str,
    out_csv: str,
) -> str:
    pred = pd.read_csv(pred_csv).reset_index(drop=True)
    labels = pd.read_csv(labels_csv).reset_index(drop=True)
    required_pred = {"y_true_year", "y_pred_year", "resid_year"}
    required_labels = {"path", "age"}
    if not required_pred.issubset(pred.columns):
        raise ValueError(f"{pred_csv} missing required columns {required_pred}")
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"{labels_csv} missing required columns {required_labels}")
    if len(pred) != len(labels):
        raise ValueError(f"Row mismatch when building split input: pred={len(pred)} labels={len(labels)}")

    out = pd.DataFrame()
    out["path"] = labels["path"].astype(str)
    out["subject"] = out["path"].map(lambda p: os.path.basename(str(p)))
    out["age_label"] = labels["age"].astype(float)
    out["y_true_year"] = pred["y_true_year"].astype(float)
    out["y_pred_year"] = pred["y_pred_year"].astype(float)
    out["resid_year"] = pred["resid_year"].astype(float)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def infer_split_input_csv(
    analysis_base: str,
    dataset: str,
    split_input_csv: str = None,
    pred_csv: str = None,
    labels_base: str = None,
    val_original: bool = False,
) -> str:
    if split_input_csv:
        if not os.path.exists(split_input_csv):
            raise FileNotFoundError(f"split_input_csv not found: {split_input_csv}")
        return split_input_csv

    ds_dir = os.path.join(analysis_base, dataset)
    if val_original:
        cands = [
            os.path.join(ds_dir, f"{dataset}_val_predictions_original.csv"),
            os.path.join(ds_dir, f"{dataset}_val_predictions.csv"),
        ]
    else:
        cands = [
            os.path.join(ds_dir, f"{dataset}_val_predictions.csv"),
            os.path.join(ds_dir, f"{dataset}_val_predictions_original.csv"),
        ]
    cands.extend(sorted(glob.glob(os.path.join(ds_dir, "*val_predictions*.csv"))))
    seen = set()
    uniq = []
    for p in cands:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    for p in uniq:
        if os.path.exists(p) and _csv_has_required_split_columns(p):
            return p

    if pred_csv is not None and labels_base is not None:
        labels_csv = find_val_labels_csv(labels_base, dataset, val_original=val_original)
        ds_dir = os.path.join(analysis_base, dataset)
        generated = os.path.join(ds_dir, f"{dataset}_val_predictions_split_input.csv")
        generated = build_split_input_csv_from_pred_and_labels(
            pred_csv=pred_csv,
            labels_csv=labels_csv,
            out_csv=generated,
        )
        if _csv_has_required_split_columns(generated):
            return generated

    raise FileNotFoundError(
        "Could not find a split-input CSV with required columns "
        "path/y_true_year/y_pred_year/resid_year and subject or subject_id "
        f"under: {ds_dir}. Please pass --split_input_csv explicitly."
    )


def ensure_subjects_csv_via_split(
    python_bin: str,
    split_script: str,
    analysis_base: str,
    dataset_resolved: str,
    pred_csv: str,
    labels_base: str,
    val_original: bool,
    split_input_csv: str,
    split_output_dir: str,
    split_prefix: str,
    age_min: float,
    age_max: float,
    age_step: float,
    k_per_bin: int,
    mae_rank: str,
    gap_threshold: float,
    group: str,
) -> tuple[str, str, str, str]:
    if not os.path.exists(split_script):
        raise FileNotFoundError(f"split_script not found: {split_script}")

    in_csv = infer_split_input_csv(
        analysis_base=analysis_base,
        dataset=dataset_resolved,
        split_input_csv=split_input_csv,
        pred_csv=pred_csv,
        labels_base=labels_base,
        val_original=val_original,
    )
    out_dir = split_output_dir or os.path.dirname(os.path.abspath(in_csv))
    os.makedirs(out_dir, exist_ok=True)
    prefix = split_prefix or _default_split_prefix(in_csv)

    use_gap_mode = (gap_threshold is not None) or (group is not None)
    if use_gap_mode:
        if gap_threshold is None:
            raise ValueError("gap mode requires --gap_threshold")
        target_group = group or "within"
        out_map = _split_gap_output_paths(
            output_dir=out_dir,
            prefix=prefix,
            age_min=age_min,
            age_max=age_max,
            gap_threshold=gap_threshold,
        )
        out_csv = out_map[target_group]
        if not os.path.exists(out_csv):
            cmd = [
                python_bin,
                split_script,
                "--input_csv", in_csv,
                "--age_min", str(float(age_min)),
                "--age_max", str(float(age_max)),
                "--gap_threshold", str(float(gap_threshold)),
                "--group", str(target_group),
                "--output_dir", out_dir,
                "--prefix", prefix,
            ]
            print(f"[INFO] generating subjects_csv via split (gap mode): {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        else:
            print(f"[INFO] using existing subjects_csv (gap mode): {out_csv}")
        return out_csv, in_csv, "gap", target_group

    if age_step is None:
        raise ValueError("bins mode requires --age_step")
    out_csv = _split_bins_output_path(
        output_dir=out_dir,
        prefix=prefix,
        age_min=age_min,
        age_max=age_max,
        age_step=age_step,
        mae_rank=mae_rank,
        k_per_bin=k_per_bin,
    )
    if not os.path.exists(out_csv):
        cmd = [
            python_bin,
            split_script,
            "--input_csv", in_csv,
            "--age_min", str(float(age_min)),
            "--age_max", str(float(age_max)),
            "--age_step", str(float(age_step)),
            "--k_per_bin", str(int(k_per_bin)),
            "--mae_rank", str(mae_rank),
            "--output_dir", out_dir,
            "--prefix", prefix,
        ]
        print(f"[INFO] generating subjects_csv via split (bins mode): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    else:
        print(f"[INFO] using existing subjects_csv (bins mode): {out_csv}")
    return out_csv, in_csv, "bins", None


def run_guided_bp_batch(
    selected: pd.DataFrame,
    python_bin: str,
    guided_script: str,
    ckpt: str,
    out_png_stub: str,
    views: List[str],
    drop_edge_slices: int,
    saliency_scale: float,
    alpha: float,
    gamma: float,
    explain_method: str,
    smoothgrad_samples: int,
    smoothgrad_noise_std: float,
    ig_steps: int,
    ig_baseline: str,
    ig_blur_sigma: float,
    ig_mean_vol_path: str,
    ig_use_guided_relu: bool,
    normalize_sum1: bool,
    clip_percentile: float,
    sparsify_percentile: float,
    export_signed: bool,
    signed_cmap: str,
    signed_vmin: float,
    signed_vmax: float,
    shared_vmax_methods: str,
    write_saliency_to_db: bool,
    saliency_db_root: str,
    export_flip_test: bool,
    flip_axis: int,
    vmin: float,
    vmax: float,
    use_mask_inside_brain: bool,
    brain_mask_mode: str,
    env: dict,
    dry_run: bool,
):
    view_arg = ",".join(views)
    for i, row in selected.iterrows():
        subj = os.path.splitext(os.path.basename(row["path"]))[0]
        out_png = f"{out_png_stub}_{subj}.png"
        cmd = [
            python_bin,
            guided_script,
            "--ckpt", ckpt,
            "--input", str(row["path"]),
            "--format", "npy_vol",
            "--out_png", out_png,
            "--true_age", str(float(row["y_true_year"])),
            "--saliency_scale", str(saliency_scale),
            "--alpha", str(float(alpha)),
            "--gamma", str(float(gamma)),
            "--explain_method", str(explain_method),
            "--clip_percentile", str(float(clip_percentile)),
            "--view", view_arg,
            "--drop_edge_slices", str(int(drop_edge_slices)),
        ]
        if sparsify_percentile is not None:
            cmd.extend(["--sparsify_percentile", str(float(sparsify_percentile))])
        if explain_method == "smoothgrad":
            cmd.extend([
                "--smoothgrad_samples", str(int(smoothgrad_samples)),
                "--smoothgrad_noise_std", str(float(smoothgrad_noise_std)),
            ])
        if explain_method == "ig":
            cmd.extend([
                "--ig_steps", str(int(ig_steps)),
                "--ig_baseline", str(ig_baseline),
                "--ig_blur_sigma", str(float(ig_blur_sigma)),
            ])
            if ig_mean_vol_path:
                cmd.extend(["--ig_mean_vol_path", str(ig_mean_vol_path)])
            if ig_use_guided_relu:
                cmd.append("--ig_use_guided_relu")
        if normalize_sum1:
            cmd.append("--normalize_sum1")
        else:
            cmd.append("--no_normalize_sum1")
        if export_signed:
            cmd.append("--export_signed")
            cmd.extend(["--signed_cmap", str(signed_cmap)])
        else:
            cmd.append("--no_export_signed")
        if signed_vmin is not None:
            cmd.extend(["--signed_vmin", str(float(signed_vmin))])
        if signed_vmax is not None:
            cmd.extend(["--signed_vmax", str(float(signed_vmax))])
        if shared_vmax_methods:
            cmd.extend(["--shared_vmax_methods", str(shared_vmax_methods)])
        if write_saliency_to_db:
            cmd.append("--write_saliency_to_db")
            if saliency_db_root:
                cmd.extend(["--saliency_db_root", str(saliency_db_root)])
        if vmin is not None:
            cmd.extend(["--vmin", str(vmin)])
        if vmax is not None:
            cmd.extend(["--vmax", str(vmax)])
        if use_mask_inside_brain:
            cmd.append("--mask_inside_brain")
            cmd.extend(["--brain_mask_mode", str(brain_mask_mode)])
        else:
            cmd.append("--no_mask_inside_brain")
        if export_flip_test:
            cmd.append("--export_flip_test")
        else:
            cmd.append("--no_export_flip_test")
        cmd.extend(["--flip_axis", str(int(flip_axis))])

        print(f"[{i+1}/{len(selected)}] {' '.join(cmd)}")
        if not dry_run:
            subprocess.run(cmd, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(
        description="Select top-k low-error subjects per age bin and run guided_backprop in batch."
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset key, e.g. bhb_quasiraw_balanced or bhb_quasiraw_balanced_all_6_35")
    parser.add_argument("--age_min", type=float, default=None)
    parser.add_argument("--age_max", type=float, default=None)
    parser.add_argument("--age_step", type=float, default=None)
    parser.add_argument("--k_per_bin", type=int, default=3)
    parser.add_argument("--mae_rank", type=str, default="top", choices=["top", "bottom"],
                        help="top: select smallest MAE per bin; bottom: select largest MAE per bin.")
    parser.add_argument("--subjects_csv", type=str, default=None,
                        help="Directly use this selected-subject CSV (same format as guided_bp_bins output) "
                             "and skip age-bin selection args.")
    parser.add_argument("--split_script", type=str, default=SPLIT_SCRIPT_DEFAULT,
                        help="Script used to auto-generate subjects_csv when subjects_csv is not provided.")
    parser.add_argument("--split_input_csv", type=str, default=None,
                        help="Optional input CSV for split script. If omitted, infer from analysis/{dataset}.")
    parser.add_argument("--split_output_dir", type=str, default=None,
                        help="Optional output directory for split-generated CSVs.")
    parser.add_argument("--split_prefix", type=str, default=None,
                        help="Optional filename prefix for split-generated CSVs.")
    parser.add_argument("--gap_threshold", type=float, default=None,
                        help="If set, use gap mode (age_min/age_max/gap_threshold/group) to generate subjects_csv.")
    parser.add_argument("--group", type=str, choices=["within", "below", "above"], default=None,
                        help="Group used in gap mode. Default is within.")

    parser.add_argument("--analysis_base", type=str, default=ANALYSIS_BASE_DEFAULT)
    parser.add_argument("--labels_base", type=str, default="/home/yren/data/BA_fmri/BHB/BHB_val")
    parser.add_argument("--val_original", action="store_true", default=False,
                        help="Use {dataset}_val_predictions_original.csv and labels_quasiraw.csv.")
    parser.add_argument("--python_bin", type=str, default="/home/yren/anaconda3/envs/BA_fmri/bin/python")
    parser.add_argument("--guided_script", type=str, default=GUIDED_SCRIPT_DEFAULT)
    parser.add_argument("--figure_root", type=str, default=FIGURE_ROOT_DEFAULT)
    parser.add_argument(
        "--view",
        type=str,
        default="s",
        help="View(s): a/c/s. Supports comma-separated list like 'a,s'.",
    )
    parser.add_argument("--drop_edge_slices", type=int, default=2,
                        help="Drop this many slices at both ends after auto slice selection.")
    parser.add_argument("--saliency_scale", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.25,
                        help="Overlay alpha passed to guided_backprop_norm.py")
    parser.add_argument("--gamma", type=float, default=0.7,
                        help="Saliency gamma passed to guided_backprop_norm.py")
    parser.add_argument("--explain_method", type=str, default="gb", choices=["gb", "smoothgrad", "ig"],
                        help="Explanation method passed to guided_backprop_norm.py")
    parser.add_argument("--smoothgrad_samples", type=int, default=16,
                        help="SmoothGrad samples passed to guided_backprop_norm.py")
    parser.add_argument("--smoothgrad_noise_std", type=float, default=0.10,
                        help="SmoothGrad noise std ratio passed to guided_backprop_norm.py")
    parser.add_argument("--ig_steps", type=int, default=32,
                        help="IG steps passed to guided_backprop_norm.py")
    parser.add_argument("--ig_baseline", type=str, default="zero",
                        choices=["zero", "min", "mean_constant", "mean", "smooth"],
                        help="IG baseline passed to guided_backprop_norm.py")
    parser.add_argument("--ig_blur_sigma", type=float, default=6.0,
                        help="Gaussian sigma used when ig_baseline=smooth.")
    parser.add_argument("--ig_mean_vol_path", type=str, default=None,
                        help="Optional explicit path to mean_vol.npy used when ig_baseline=mean.")
    parser.add_argument("--ig_use_guided_relu", action="store_true", default=False,
                        help="Pass --ig_use_guided_relu to guided_backprop_norm.py")
    parser.add_argument("--normalize_sum1", action="store_true", default=True,
                        help="Pass --normalize_sum1 to guided_backprop_norm.py")
    parser.add_argument("--no_normalize_sum1", action="store_false", dest="normalize_sum1",
                        help="Pass --no_normalize_sum1 to guided_backprop_norm.py")
    parser.add_argument("--clip_percentile", type=float, default=99.5,
                        help="Visualization clip percentile passed to guided_backprop_norm.py")
    parser.add_argument("--sparsify_percentile", type=float, default=None,
                        help="Optional hard sparsification percentile for display passed to guided_backprop_norm.py")
    parser.add_argument("--export_signed", action="store_true", default=True,
                        help="Also export signed maps from guided_backprop_norm.py")
    parser.add_argument("--no_export_signed", action="store_false", dest="export_signed",
                        help="Disable signed map export in guided_backprop_norm.py")
    parser.add_argument("--signed_cmap", type=str, default="coolwarm",
                        help="Signed map colormap passed to guided_backprop_norm.py")
    parser.add_argument("--signed_vmin", type=float, default=None,
                        help="Fixed signed vmin passed to guided_backprop_norm.py")
    parser.add_argument("--signed_vmax", type=float, default=None,
                        help="Fixed signed vmax passed to guided_backprop_norm.py")
    parser.add_argument("--shared_vmax_methods", type=str, default=None,
                        help="Comma-separated methods for shared vmax derivation in guided_backprop_norm.py")
    parser.add_argument("--write_saliency_to_db", action="store_true", default=False,
                        help="Pass --write_saliency_to_db to guided_backprop_norm.py")
    parser.add_argument("--saliency_db_root", type=str, default="/space_lin1/BHB/BHB_val/val_quasiraw_roi",
                        help="Pass --saliency_db_root to guided_backprop_norm.py when write_saliency_to_db is enabled.")
    parser.add_argument("--export_flip_test", action="store_true", default=False,
                        help="Also export true flip consistency figure/metrics from guided_backprop_norm.py.")
    parser.add_argument("--no_export_flip_test", action="store_false", dest="export_flip_test",
                        help="Disable true flip consistency export.")
    parser.add_argument("--flip_axis", type=int, default=0, choices=[0, 1, 2],
                        help="Axis in (x,y,z) for input flip consistency test. 0 is left-right.")
    parser.add_argument("--vmin", type=float, default=None,
                        help="Optional fixed vmin passed to guided_backprop_norm.py")
    parser.add_argument("--vmax", type=float, default=None,
                        help="Optional fixed vmax passed to guided_backprop_norm.py")
    parser.add_argument("--mask_inside_brain", action="store_true",
                        help="Use mask_inside_brain (default is no mask).")
    parser.add_argument("--brain_mask_mode", type=str, default="minmax", choices=["minmax", "nonzero"],
                        help="Brain mask mode passed to guided_backprop_norm.py when mask_inside_brain is enabled.")
    parser.add_argument("--no_kmp_workaround", action="store_true",
                        help="Disable KMP_USE_SHM=0 workaround.")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--selected_csv", type=str, default=None,
                        help="Optional output path for selected subjects CSV.")
    parser.add_argument("--reference_csv", type=str, default=None,
                        help="Optional: select subjects from this CSV instead of target model val_predictions.")
    parser.add_argument("--reference_dataset", type=str, default=None,
                        help="Optional: select overlap subjects with low error in BOTH target and reference datasets.")
    parser.add_argument("--reference_subject_csv", type=str, default=None,
                        help="Optional: existing reference selection CSV (path or subject col). "
                             "In --reference_dataset mode, missing subjects will be supplemented into a new CSV.")
    parser.add_argument("--augmented_reference_csv", type=str, default=None,
                        help="Optional output path for supplemented reference subject CSV.")
    parser.add_argument("--reference_age_col", type=str, default="y_true_year",
                        help="Age column to filter in reference_csv. Fallbacks: y_true_year/age_label/age.")
    args = parser.parse_args()
    view_list = parse_view_short_list(args.view)

    dataset_resolved = resolve_dataset_key(args.analysis_base, args.dataset)
    ckpt, pred_csv = find_analysis_artifacts(
        args.analysis_base,
        dataset_resolved,
        val_original=args.val_original,
    )

    if args.subjects_csv and (args.reference_csv or args.reference_dataset):
        raise ValueError("Use --subjects_csv alone; do not combine with --reference_csv/--reference_dataset.")
    if args.reference_csv and args.reference_dataset:
        raise ValueError("Use either --reference_csv or --reference_dataset, not both.")

    labels_csv = None
    reference_dataset_resolved = None
    reference_ckpt = None
    reference_pred_csv = None
    reference_labels_csv = None
    split_mode = None
    split_group = None
    split_input_csv_resolved = None
    if args.subjects_csv:
        selected = load_selected_subjects_csv(args.subjects_csv)
        selected_csv = args.selected_csv or args.subjects_csv
        if args.selected_csv:
            os.makedirs(os.path.dirname(selected_csv) or ".", exist_ok=True)
            selected.to_csv(selected_csv, index=False)
    else:
        if args.age_min is None or args.age_max is None:
            raise ValueError("--age_min and --age_max are required unless --subjects_csv is provided.")
        if args.reference_dataset:
            if args.age_step is None:
                raise ValueError("--age_step is required in --reference_dataset mode.")
            labels_csv = find_val_labels_csv(args.labels_base, dataset_resolved, val_original=args.val_original)
            reference_dataset_resolved = resolve_dataset_key(args.analysis_base, args.reference_dataset)
            reference_ckpt, reference_pred_csv = find_analysis_artifacts(
                args.analysis_base,
                reference_dataset_resolved,
                val_original=args.val_original,
            )
            reference_labels_csv = find_val_labels_csv(
                args.labels_base,
                reference_dataset_resolved,
                val_original=args.val_original,
            )
            selected = select_subjects_joint_by_bins(
                target_pred_csv=pred_csv,
                target_labels_csv=labels_csv,
                reference_pred_csv=reference_pred_csv,
                reference_labels_csv=reference_labels_csv,
                age_min=args.age_min,
                age_max=args.age_max,
                age_step=args.age_step,
                k_per_bin=args.k_per_bin,
                mae_rank=args.mae_rank,
            )
        elif args.reference_csv:
            selected = select_subjects_from_reference_csv(
                reference_csv=args.reference_csv,
                age_min=args.age_min,
                age_max=args.age_max,
                reference_age_col=args.reference_age_col,
            )
        else:
            selected_csv_auto, split_input_csv_resolved, split_mode, split_group = ensure_subjects_csv_via_split(
                python_bin=args.python_bin,
                split_script=args.split_script,
                analysis_base=args.analysis_base,
                dataset_resolved=dataset_resolved,
                pred_csv=pred_csv,
                labels_base=args.labels_base,
                val_original=args.val_original,
                split_input_csv=args.split_input_csv,
                split_output_dir=args.split_output_dir,
                split_prefix=args.split_prefix,
                age_min=args.age_min,
                age_max=args.age_max,
                age_step=args.age_step,
                k_per_bin=args.k_per_bin,
                mae_rank=args.mae_rank,
                gap_threshold=args.gap_threshold,
                group=args.group,
            )
            selected = load_selected_subjects_csv(selected_csv_auto)
            selected_csv = args.selected_csv or selected_csv_auto
            if args.selected_csv and os.path.abspath(selected_csv_auto) != os.path.abspath(args.selected_csv):
                os.makedirs(os.path.dirname(args.selected_csv) or ".", exist_ok=True)
                shutil.copyfile(selected_csv_auto, args.selected_csv)
            elif args.selected_csv:
                os.makedirs(os.path.dirname(selected_csv) or ".", exist_ok=True)
                selected.to_csv(selected_csv, index=False)

        if args.reference_dataset or args.reference_csv:
            rank_tag = f"{args.mae_rank}{args.k_per_bin}"
            selected_csv = args.selected_csv or os.path.join(
                args.analysis_base,
                dataset_resolved,
                (
                    f"{dataset_resolved}_guided_bp_from_refdb_{reference_dataset_resolved}_{int(args.age_min)}_{int(args.age_max)}_step{int(args.age_step)}_{rank_tag}.csv"
                    if args.reference_dataset
                    else
                    f"{dataset_resolved}_guided_bp_from_ref_{int(args.age_min)}_{int(args.age_max)}.csv"
                ),
            )
            os.makedirs(os.path.dirname(selected_csv) or ".", exist_ok=True)
            selected.to_csv(selected_csv, index=False)

    print(f"[INFO] dataset input: {args.dataset}")
    print(f"[INFO] dataset resolved: {dataset_resolved}")
    print(f"[INFO] ckpt: {ckpt}")
    print(f"[INFO] pred_csv: {pred_csv}")
    print(f"[INFO] val_original: {args.val_original}")
    if args.reference_dataset:
        print(f"[INFO] reference_dataset input: {args.reference_dataset}")
        print(f"[INFO] reference_dataset resolved: {reference_dataset_resolved}")
        print(f"[INFO] reference_pred_csv: {reference_pred_csv}")
        print(f"[INFO] labels_csv (target): {labels_csv}")
        print(f"[INFO] reference_labels_csv: {reference_labels_csv}")
        if args.reference_subject_csv:
            print(f"[INFO] reference_subject_csv: {args.reference_subject_csv}")
    elif args.reference_csv:
        print(f"[INFO] reference_csv: {args.reference_csv}")
        print(f"[INFO] reference_age_col: {args.reference_age_col}")
        print(f"[INFO] reference age filter: [{args.age_min}, {args.age_max})")
    else:
        if split_mode is not None:
            print(f"[INFO] split mode: {split_mode}")
            print(f"[INFO] split_input_csv: {split_input_csv_resolved}")
            if split_mode == "gap":
                print(f"[INFO] split group: {split_group}")
                print(f"[INFO] split gap_threshold: {args.gap_threshold}")
            else:
                print(f"[INFO] split age_step: {args.age_step}")
                print(f"[INFO] split mae_rank/k_per_bin: {args.mae_rank}/{args.k_per_bin}")
        else:
            print(f"[INFO] labels_csv: {labels_csv}")
    print(f"[INFO] selected_csv: {selected_csv}")
    print(f"[INFO] selected N={len(selected)}")
    print(f"[INFO] mae_rank: {args.mae_rank}")
    print(f"[INFO] guided view(s): {view_list}")
    print(f"[INFO] guided drop_edge_slices: {args.drop_edge_slices}")
    print(f"[INFO] guided vmin/vmax: {args.vmin}, {args.vmax}")
    print(f"[INFO] guided alpha/gamma: {args.alpha}, {args.gamma}")
    print(f"[INFO] guided explain_method: {args.explain_method}")
    if args.explain_method == "smoothgrad":
        print(f"[INFO] guided smoothgrad: samples={args.smoothgrad_samples}, noise_std={args.smoothgrad_noise_std}")
    if args.explain_method == "ig":
        print(
            "[INFO] guided ig: "
            f"steps={args.ig_steps}, baseline={args.ig_baseline}, blur_sigma={args.ig_blur_sigma}, "
            f"mean_vol_path={args.ig_mean_vol_path}, "
            f"use_guided_relu={args.ig_use_guided_relu}"
        )
    print(
        "[INFO] guided vis: "
        f"normalize_sum1={args.normalize_sum1}, clip_percentile={args.clip_percentile}, "
        f"sparsify_percentile={args.sparsify_percentile}, "
        f"export_signed={args.export_signed}, signed_cmap={args.signed_cmap}, "
        f"signed_vmin={args.signed_vmin}, signed_vmax={args.signed_vmax}, "
        f"shared_vmax_methods={args.shared_vmax_methods}, "
        f"write_saliency_to_db={args.write_saliency_to_db}, "
        f"saliency_db_root={args.saliency_db_root}"
    )
    print(f"[INFO] guided export_flip_test: {args.export_flip_test}")
    print(f"[INFO] guided flip_axis: {args.flip_axis}")
    print(f"[INFO] guided brain_mask_mode: {args.brain_mask_mode}")

    if args.reference_dataset and args.reference_subject_csv:
        augmented_ref_csv, n_added = augment_reference_subject_csv(
            reference_subject_csv=args.reference_subject_csv,
            selected_joint=selected,
            target_dataset=dataset_resolved,
            age_min=args.age_min,
            age_max=args.age_max,
            age_step=args.age_step,
            out_csv=args.augmented_reference_csv,
        )
        print(f"[INFO] supplemented reference csv: {augmented_ref_csv}")
        print(f"[INFO] supplemented subjects added: {n_added}")
    if args.reference_dataset:
        if len(selected) > 0:
            print(
                "[INFO] selected joint abs_error stats: "
                f"target_mean={selected['abs_error_target'].mean():.4f}, "
                f"reference_mean={selected['abs_error_ref'].mean():.4f}"
            )
        if "age_bin" in selected.columns:
            print("[INFO] selected per bin:")
            print(selected.groupby("age_bin", observed=True).size())
    elif args.reference_csv:
        if len(selected) > 0:
            print(
                "[INFO] selected age stats: "
                f"min={selected['y_true_year'].min():.3f}, "
                f"max={selected['y_true_year'].max():.3f}"
            )
    elif "age_bin" in selected.columns:
        print("[INFO] selected per bin:")
        print(selected.groupby("age_bin", observed=True).size())

    env = os.environ.copy()
    if not args.no_kmp_workaround:
        env["KMP_USE_SHM"] = "0"

    # If reference dataset is provided, auto-supplement missing reference figures
    # by checking analysis_figure/{reference_dataset}/<input_ds(_comparable)>.
    if args.reference_dataset:
        missing_ref = select_missing_reference_figures(
            selected=selected,
            reference_dataset=reference_dataset_resolved,
            views=view_list,
            vmin=args.vmin,
            vmax=args.vmax,
            figure_root=args.figure_root,
        )
        print(
            "[INFO] reference figure supplement check: "
            f"selected={len(selected)}, missing_in_reference={len(missing_ref)}"
        )
        if len(missing_ref) > 0:
            print("[INFO] generating missing reference guided backprop figures...")
            run_guided_bp_batch(
                selected=missing_ref,
                python_bin=args.python_bin,
                guided_script=args.guided_script,
                ckpt=reference_ckpt,
                out_png_stub="/home/yren/code/BA_fmri/guided_bp",
                views=view_list,
                drop_edge_slices=args.drop_edge_slices,
                saliency_scale=args.saliency_scale,
                alpha=args.alpha,
                gamma=args.gamma,
                explain_method=args.explain_method,
                smoothgrad_samples=args.smoothgrad_samples,
                smoothgrad_noise_std=args.smoothgrad_noise_std,
                ig_steps=args.ig_steps,
                ig_baseline=args.ig_baseline,
                ig_blur_sigma=args.ig_blur_sigma,
                ig_mean_vol_path=args.ig_mean_vol_path,
                ig_use_guided_relu=args.ig_use_guided_relu,
                normalize_sum1=args.normalize_sum1,
                clip_percentile=args.clip_percentile,
                sparsify_percentile=args.sparsify_percentile,
                export_signed=args.export_signed,
                signed_cmap=args.signed_cmap,
                signed_vmin=args.signed_vmin,
                signed_vmax=args.signed_vmax,
                shared_vmax_methods=args.shared_vmax_methods,
                write_saliency_to_db=args.write_saliency_to_db,
                saliency_db_root=args.saliency_db_root,
                export_flip_test=args.export_flip_test,
                flip_axis=args.flip_axis,
                vmin=args.vmin,
                vmax=args.vmax,
                use_mask_inside_brain=args.mask_inside_brain,
                brain_mask_mode=args.brain_mask_mode,
                env=env,
                dry_run=args.dry_run,
            )

    out_png_stub = "/home/yren/code/BA_fmri/guided_bp"
    run_guided_bp_batch(
        selected=selected,
        python_bin=args.python_bin,
        guided_script=args.guided_script,
        ckpt=ckpt,
        out_png_stub=out_png_stub,
        views=view_list,
        drop_edge_slices=args.drop_edge_slices,
        saliency_scale=args.saliency_scale,
        alpha=args.alpha,
        gamma=args.gamma,
        explain_method=args.explain_method,
        smoothgrad_samples=args.smoothgrad_samples,
        smoothgrad_noise_std=args.smoothgrad_noise_std,
        ig_steps=args.ig_steps,
        ig_baseline=args.ig_baseline,
        ig_blur_sigma=args.ig_blur_sigma,
        ig_mean_vol_path=args.ig_mean_vol_path,
        ig_use_guided_relu=args.ig_use_guided_relu,
        normalize_sum1=args.normalize_sum1,
        clip_percentile=args.clip_percentile,
        sparsify_percentile=args.sparsify_percentile,
        export_signed=args.export_signed,
        signed_cmap=args.signed_cmap,
        signed_vmin=args.signed_vmin,
        signed_vmax=args.signed_vmax,
        shared_vmax_methods=args.shared_vmax_methods,
        write_saliency_to_db=args.write_saliency_to_db,
        saliency_db_root=args.saliency_db_root,
        export_flip_test=args.export_flip_test,
        flip_axis=args.flip_axis,
        vmin=args.vmin,
        vmax=args.vmax,
        use_mask_inside_brain=args.mask_inside_brain,
        brain_mask_mode=args.brain_mask_mode,
        env=env,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
