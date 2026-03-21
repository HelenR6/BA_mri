#!/usr/bin/env python3
"""Voxel-wise Mann-Whitney U comparison between two saliency groups."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, norm, rankdata

DEFAULT_ANALYSIS_DIR = Path("analysis/bhb_quasiraw_balanced_all")
DEFAULT_INPUT_ROOT = Path("/space_lin1/BHB/BHB_val/val_quasiraw_roi")
DEFAULT_OUTPUT_ROOT = Path("analysis_voxelwise")
SUBJECT_RE = re.compile(r"(sub-[A-Za-z0-9]+)")
ANALYSIS_SPACE_CHOICES = ("native", "template")
PVAL_TEST_CHOICES = ("mwu_asymptotic", "rank_approx")
PARALLEL_BACKEND_CHOICES = ("none", "multiprocessing", "joblib")

_GLOBAL_GOOD: np.ndarray | None = None
_GLOBAL_BAD: np.ndarray | None = None
_GLOBAL_TEST_MODE: str = "mwu_asymptotic"


def normalize01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mn = float(x.min())
    mx = float(x.max())
    return (x - mn) / (mx - mn + eps)


def build_brain_mask(
    vol_DHW: np.ndarray,
    mode: str = "minmax",
    minmax_thr: float = 0.05,
    nonzero_eps: float = 1e-8,
) -> np.ndarray:
    if mode == "minmax":
        return normalize01(vol_DHW) > float(minmax_thr)
    if mode == "nonzero":
        return np.abs(np.asarray(vol_DHW, dtype=np.float32)) > float(nonzero_eps)
    raise ValueError(f"Unsupported brain_mask_mode: {mode}")


def extract_subject_id(row: dict[str, str]) -> str:
    for key in ("subject", "path"):
        text = str(row.get(key, ""))
        token = Path(text).name
        token = re.sub(r"\.nii(\.gz)?$|\.npy$", "", token)
        if "_preproc-quasiraw" in token:
            token = token.split("_preproc-quasiraw", 1)[0]
        match = SUBJECT_RE.search(token)
        if match:
            return match.group(1)

    fallback = str(row)
    match = SUBJECT_RE.search(fallback)
    if match:
        return match.group(1)
    raise ValueError(f"Cannot infer subject id from row: {row}")


def parse_labels(values: list[str]) -> tuple[str, str]:
    if len(values) != 2:
        raise ValueError("--labels must contain exactly 2 labels: <good_label> <bad_label>")
    return values[0], values[1]


def build_csv_path(analysis_dir: Path, dataset_key: str, min_age: int, max_age: int, label: str) -> Path:
    return analysis_dir / f"{dataset_key}_val_age{min_age}_{max_age}_{label}.csv"


def choose_brain_ref(subject_dir: Path) -> Path:
    candidates = [subject_dir / "t1.npy", subject_dir / "t1.nii.gz", subject_dir / "t1.nii"]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing t1 reference in {subject_dir}")


def choose_nifti_ref(subject_dir: Path) -> Path | None:
    candidates = [subject_dir / "saliency.nii.gz", subject_dir / "t1.nii.gz", subject_dir / "t1.nii"]
    for p in candidates:
        if p.exists():
            return p
    return None


def require_nibabel() -> object:
    try:
        import nibabel as nib  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "nibabel is required for NIfTI/template-space operations. Install it in your BA_fmri environment."
        ) from exc
    return nib


def load_3d_volume(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        nib = require_nibabel()
        arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume in {path}, got shape={arr.shape}")
    return arr


def get_3d_shape(path: Path) -> tuple[int, int, int]:
    if path.suffix == ".npy":
        arr = np.squeeze(np.load(path, mmap_mode="r"))
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array in {path}, got shape={arr.shape}")
        return tuple(int(x) for x in arr.shape)
    nib = require_nibabel()
    img = nib.load(str(path))
    shape = tuple(int(x) for x in img.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected 3D NIfTI in {path}, got shape={shape}")
    return shape


def load_group_subjects(
    csv_path: Path,
    input_root: Path,
    max_subjects: int | None,
    skip_missing: bool,
    analysis_space: str,
    brain_mask_mode: str,
    template_saliency_root: Path | None,
    template_saliency_name: str,
) -> list[dict[str, object]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    records: list[dict[str, object]] = []
    missing: list[str] = []

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        if "path" not in reader.fieldnames and "subject" not in reader.fieldnames:
            raise ValueError(f"CSV must contain at least one of ['path', 'subject']: {csv_path}")

        for row in reader:
            subject_id = extract_subject_id(row)
            if analysis_space == "native":
                subject_dir = input_root / subject_id
                saliency_name = "saliency_non0.npy" if brain_mask_mode == "nonzero" else "saliency.npy"
                saliency_path = subject_dir / saliency_name
                brain_ref_path: Path | None = (
                    choose_brain_ref(subject_dir) if subject_dir.exists() else subject_dir / "t1.npy"
                )
                nifti_ref_path = choose_nifti_ref(subject_dir)
            elif analysis_space == "template":
                if template_saliency_root is None:
                    raise ValueError("--template_saliency_root is required when --analysis_space template.")
                subject_dir = template_saliency_root / subject_id
                saliency_path = subject_dir / template_saliency_name
                brain_ref_path = None
                nifti_ref_path = saliency_path if saliency_path.suffix != ".npy" else None
            else:
                raise ValueError(f"Unknown analysis_space: {analysis_space}")

            missing_parts: list[str] = []
            if not saliency_path.exists():
                missing_parts.append(f"saliency={saliency_path}")
            if analysis_space == "native" and (brain_ref_path is None or not brain_ref_path.exists()):
                missing_parts.append(f"brain_ref={brain_ref_path}")

            if missing_parts:
                missing.append(f"subject={subject_id} " + " ".join(missing_parts))
                if skip_missing:
                    continue
                continue

            rec: dict[str, object] = {
                "subject_id": subject_id,
                "saliency_path": saliency_path,
                "brain_ref_path": brain_ref_path,
                "nifti_ref_path": nifti_ref_path,
                "y_true_year": float(row["y_true_year"]) if row.get("y_true_year") else None,
                "y_pred_year": float(row["y_pred_year"]) if row.get("y_pred_year") else None,
            }
            records.append(rec)
            if max_subjects is not None and len(records) >= max_subjects:
                break

    if missing and not skip_missing:
        raise FileNotFoundError(
            "Missing per-subject files (use --skip_missing to continue):\n" + "\n".join(missing[:20])
        )

    if not records:
        raise ValueError(f"No valid subjects loaded from {csv_path}")
    return records


def build_overlap_mask(
    subjects: list[dict[str, object]],
    brain_mask_thr: float,
    brain_mask_mode: str,
    brain_mask_eps: float,
    analysis_space: str,
    template_mask: Path | None,
    check_affine_strict: bool,
    affine_tol: float,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    overlap: np.ndarray | None = None
    ref_shape: tuple[int, int, int] | None = None

    if analysis_space == "template":
        if template_mask is None:
            raise ValueError("--template_mask is required when --analysis_space template.")
        template_mask_arr = load_3d_volume(template_mask) > 0
        ref_shape = tuple(int(x) for x in template_mask_arr.shape)
        overlap = template_mask_arr

        if check_affine_strict and template_mask.suffix != ".npy":
            nib = require_nibabel()
            ref_img = nib.load(str(template_mask))
            ref_affine = np.asarray(ref_img.affine, dtype=np.float64)
            ref_codes = nib.aff2axcodes(ref_affine)
            for rec in subjects:
                sal_path = Path(rec["saliency_path"])
                if sal_path.suffix == ".npy":
                    continue
                sal_img = nib.load(str(sal_path))
                sal_affine = np.asarray(sal_img.affine, dtype=np.float64)
                sal_codes = nib.aff2axcodes(sal_affine)
                if sal_codes != ref_codes:
                    raise ValueError(
                        f"Orientation mismatch vs template mask: {sal_path} {sal_codes} != {ref_codes}"
                    )
                if not np.allclose(sal_affine, ref_affine, atol=affine_tol, rtol=0.0):
                    raise ValueError(
                        f"Affine mismatch vs template mask: {sal_path} (tol={affine_tol})."
                    )

        for rec in subjects:
            sal_path = Path(rec["saliency_path"])
            sal_shape = get_3d_shape(sal_path)
            if sal_shape != ref_shape:
                raise ValueError(f"Shape mismatch: expected {ref_shape}, got {sal_shape} in {sal_path}")

        if int(overlap.sum()) == 0:
            raise ValueError("Template mask has 0 voxels.")
        return overlap, ref_shape

    for rec in subjects:
        sal_path = Path(rec["saliency_path"])
        sal_shape = get_3d_shape(sal_path)

        if ref_shape is None:
            ref_shape = sal_shape
        elif sal_shape != ref_shape:
            raise ValueError(f"Shape mismatch: expected {ref_shape}, got {sal_shape} in {sal_path}")

        brain_ref_path = Path(rec["brain_ref_path"])
        brain_ref = load_3d_volume(brain_ref_path)
        if brain_ref.shape != ref_shape:
            raise ValueError(
                f"Brain ref shape mismatch for {brain_ref_path}: {brain_ref.shape} vs expected {ref_shape}"
            )
        brain_mask = build_brain_mask(
            brain_ref,
            mode=str(brain_mask_mode),
            minmax_thr=float(brain_mask_thr),
            nonzero_eps=float(brain_mask_eps),
        )
        overlap = brain_mask if overlap is None else (overlap & brain_mask)

    assert overlap is not None
    assert ref_shape is not None
    if int(overlap.sum()) == 0:
        raise ValueError("Overlap mask has 0 voxels; try lowering --brain_mask_thr.")
    return overlap, ref_shape


def load_group_matrix(subjects: list[dict[str, object]], overlap_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_sub = len(subjects)
    n_vox = int(overlap_mask.sum())
    mat = np.empty((n_sub, n_vox), dtype=np.float32)
    full_sums = np.empty(n_sub, dtype=np.float64)

    for i, rec in enumerate(subjects):
        sal = load_3d_volume(Path(rec["saliency_path"]))
        if sal.shape != overlap_mask.shape:
            raise ValueError(
                f"Saliency shape mismatch: {rec['saliency_path']} shape={sal.shape}, expected={overlap_mask.shape}"
            )
        mat[i, :] = sal[overlap_mask]
        full_sums[i] = float(np.sum(sal, dtype=np.float64))
    return mat, full_sums


def build_qc_rows(
    subjects: list[dict[str, object]],
    group_name: str,
    overlap_sums: np.ndarray,
    full_sums: np.ndarray,
    target: float,
    tol: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, rec in enumerate(subjects):
        full_sum = float(full_sums[i])
        overlap_sum = float(overlap_sums[i])
        frac = float("nan") if full_sum == 0 else float(overlap_sum / full_sum)
        rows.append(
            {
                "group": group_name,
                "subject_id": rec["subject_id"],
                "full_sum": full_sum,
                "overlap_sum": overlap_sum,
                "overlap_fraction_of_full": frac,
                "abs_diff_to_target": abs(overlap_sum - target),
                "close_to_target": int(abs(overlap_sum - target) <= tol),
            }
        )
    return rows


def summarize_qc_rows(rows: list[dict[str, object]], target: float, tol: float) -> dict[str, object]:
    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": float(np.mean(arr)) if arr.size else float("nan"),
            "std": float(np.std(arr)) if arr.size else float("nan"),
            "min": float(np.min(arr)) if arr.size else float("nan"),
            "max": float(np.max(arr)) if arr.size else float("nan"),
        }

    groups = sorted({str(r["group"]) for r in rows})
    group_summary: dict[str, dict[str, object]] = {}
    for g in groups:
        sub = [r for r in rows if str(r["group"]) == g]
        overlap_vals = [float(r["overlap_sum"]) for r in sub]
        frac_vals = [float(r["overlap_fraction_of_full"]) for r in sub]
        close_count = int(sum(int(r["close_to_target"]) for r in sub))
        group_summary[g] = {
            "overlap_sum": _stats(overlap_vals),
            "overlap_fraction_of_full": _stats(frac_vals),
            "close_to_target_count": close_count,
            "close_to_target_ratio": float(close_count / len(sub)) if sub else float("nan"),
        }

    all_overlap = [float(r["overlap_sum"]) for r in rows]
    all_frac = [float(r["overlap_fraction_of_full"]) for r in rows]
    all_close = int(sum(int(r["close_to_target"]) for r in rows))
    return {
        "target_sum": float(target),
        "tolerance": float(tol),
        "overall": {
            "overlap_sum": _stats(all_overlap),
            "overlap_fraction_of_full": _stats(all_frac),
            "close_to_target_count": all_close,
            "close_to_target_ratio": float(all_close / len(rows)) if rows else float("nan"),
        },
        "by_group": group_summary,
    }


def bh_fdr(pvals: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]

    thresh = alpha * np.arange(1, n + 1, dtype=np.float64) / float(n)
    passed = ranked <= thresh
    reject = np.zeros(n, dtype=bool)
    if np.any(passed):
        k = int(np.max(np.where(passed)[0]))
        cutoff = ranked[k]
        reject = p <= cutoff

    qvals = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        qvals[order[i]] = min(prev, 1.0)

    return reject, qvals


def _compute_chunk_pvals_mwu(good_chunk: np.ndarray, bad_chunk: np.ndarray) -> np.ndarray:
    res = mannwhitneyu(
        good_chunk,
        bad_chunk,
        alternative="two-sided",
        axis=0,
        method="asymptotic",
    )
    return np.asarray(res.pvalue, dtype=np.float64)


def _compute_chunk_pvals_rank_approx(good_chunk: np.ndarray, bad_chunk: np.ndarray) -> np.ndarray:
    n1 = int(good_chunk.shape[0])
    n2 = int(bad_chunk.shape[0])
    n = n1 + n2
    if n1 < 1 or n2 < 1:
        raise ValueError(f"Each group must have at least 1 subject, got n1={n1}, n2={n2}")

    pooled = np.concatenate([good_chunk, bad_chunk], axis=0)
    ranks = rankdata(pooled, axis=0, method="average")
    r1 = np.sum(ranks[:n1, :], axis=0, dtype=np.float64)

    u1 = r1 - (n1 * (n1 + 1) / 2.0)
    mu = (n1 * n2) / 2.0
    sigma = float(np.sqrt((n1 * n2 * (n + 1)) / 12.0))
    if sigma == 0.0:
        return np.ones(good_chunk.shape[1], dtype=np.float64)

    z = (np.abs(u1 - mu) - 0.5) / sigma
    z = np.maximum(z, 0.0)
    pvals = 2.0 * norm.sf(z)
    return np.clip(pvals, 0.0, 1.0)


def _compute_chunk_pvals(good_chunk: np.ndarray, bad_chunk: np.ndarray, test_mode: str) -> np.ndarray:
    if test_mode == "mwu_asymptotic":
        return _compute_chunk_pvals_mwu(good_chunk, bad_chunk)
    if test_mode == "rank_approx":
        return _compute_chunk_pvals_rank_approx(good_chunk, bad_chunk)
    raise ValueError(f"Unknown test_mode: {test_mode}")


def _chunk_bounds(n_vox: int, chunk_size: int) -> list[tuple[int, int]]:
    return [(start, min(start + chunk_size, n_vox)) for start in range(0, n_vox, chunk_size)]


def _compute_pvals_worker(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    start, end = bounds
    if _GLOBAL_GOOD is None or _GLOBAL_BAD is None:
        raise RuntimeError("Worker globals are not initialized.")
    pvals = _compute_chunk_pvals(_GLOBAL_GOOD[:, start:end], _GLOBAL_BAD[:, start:end], _GLOBAL_TEST_MODE)
    return start, end, pvals


def compute_voxelwise_pvals(
    good: np.ndarray,
    bad: np.ndarray,
    chunk_size: int,
    test_mode: str,
    n_jobs: int,
    parallel_backend: str,
) -> np.ndarray:
    if test_mode not in PVAL_TEST_CHOICES:
        raise ValueError(f"Unsupported test_mode={test_mode}, choices={PVAL_TEST_CHOICES}")
    if parallel_backend not in PARALLEL_BACKEND_CHOICES:
        raise ValueError(
            f"Unsupported parallel_backend={parallel_backend}, choices={PARALLEL_BACKEND_CHOICES}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    n_vox = int(good.shape[1])
    pvals = np.ones(n_vox, dtype=np.float64)
    bounds = _chunk_bounds(n_vox, chunk_size)

    if n_jobs <= 1 or parallel_backend == "none":
        for start, end in bounds:
            pvals[start:end] = _compute_chunk_pvals(good[:, start:end], bad[:, start:end], test_mode)
        return pvals

    n_jobs_eff = mp.cpu_count() if n_jobs < 0 else n_jobs
    n_jobs_eff = max(1, int(n_jobs_eff))

    if parallel_backend == "joblib":
        try:
            from joblib import Parallel, delayed
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("joblib is required when --parallel_backend joblib.") from exc

        results = Parallel(n_jobs=n_jobs_eff, backend="threading")(
            delayed(_compute_chunk_pvals)(good[:, start:end], bad[:, start:end], test_mode)
            for start, end in bounds
        )
        for (start, end), chunk_p in zip(bounds, results):
            pvals[start:end] = np.asarray(chunk_p, dtype=np.float64)
        return pvals

    global _GLOBAL_GOOD, _GLOBAL_BAD, _GLOBAL_TEST_MODE
    _GLOBAL_GOOD = good
    _GLOBAL_BAD = bad
    _GLOBAL_TEST_MODE = test_mode
    try:
        ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
        try:
            with ctx.Pool(processes=n_jobs_eff) as pool:
                for start, end, chunk_p in pool.imap(_compute_pvals_worker, bounds):
                    pvals[start:end] = np.asarray(chunk_p, dtype=np.float64)
        except PermissionError:
            print("[WARN] multiprocessing backend unavailable in this environment; fallback to serial.")
            for start, end in bounds:
                pvals[start:end] = _compute_chunk_pvals(good[:, start:end], bad[:, start:end], test_mode)
    finally:
        _GLOBAL_GOOD = None
        _GLOBAL_BAD = None
        _GLOBAL_TEST_MODE = "mwu_asymptotic"
    return pvals


def save_nifti(
    data: np.ndarray,
    out_path: Path,
    affine: np.ndarray,
    header: object | None,
    dtype: np.dtype,
) -> None:
    import nibabel as nib

    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header.copy() if header is not None else None
    if hdr is not None:
        hdr.set_data_dtype(dtype)
    img = nib.Nifti1Image(data.astype(dtype, copy=False), affine, hdr)
    nib.save(img, str(out_path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis_dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    p.add_argument(
        "--dataset_key",
        type=str,
        default=None,
        help="CSV filename prefix. Default: analysis_dir folder name.",
    )
    p.add_argument(
        "--out_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Default parent directory for auto-generated out_dir when --out_dir is not set.",
    )
    p.add_argument("--input_root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument(
        "--analysis_space",
        type=str,
        default="native",
        choices=ANALYSIS_SPACE_CHOICES,
        help=(
            "native: use subject native saliency under input_root/sub-*/saliency.npy. "
            "template: use pre-registered saliency in template space."
        ),
    )
    p.add_argument(
        "--template_saliency_root",
        type=Path,
        default=None,
        help="Required in template mode. Root containing subject folders with template-space saliency files.",
    )
    p.add_argument(
        "--template_saliency_name",
        type=str,
        default="saliency_mni.nii.gz",
        help="Template-space saliency filename inside each subject folder.",
    )
    p.add_argument(
        "--template_mask",
        type=Path,
        default=None,
        help="Required in template mode. Binary brain mask in template space.",
    )
    p.add_argument(
        "--check_affine_strict",
        action="store_true",
        help="In template mode, enforce orientation/affine match to template_mask.",
    )
    p.add_argument(
        "--affine_tol",
        type=float,
        default=1e-4,
        help="Absolute tolerance for strict affine match.",
    )
    p.add_argument("--min_age", type=int, required=True)
    p.add_argument("--max_age", type=int, required=True)
    p.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Exactly two labels: first is good group, second is bad group.",
    )
    p.add_argument("--fdr_alpha", type=float, default=0.05)
    p.add_argument(
        "--brain_mask_mode",
        type=str,
        default="minmax",
        choices=["minmax", "nonzero"],
        help="Native-space brain mask mode: minmax (normalize01>thr) or nonzero (abs(x)>eps).",
    )
    p.add_argument("--brain_mask_thr", type=float, default=0.05)
    p.add_argument(
        "--brain_mask_eps",
        type=float,
        default=1e-8,
        help="Used when --brain_mask_mode nonzero: abs(x) > eps.",
    )
    p.add_argument("--chunk_size", type=int, default=50000)
    p.add_argument(
        "--test_mode",
        type=str,
        default="mwu_asymptotic",
        choices=PVAL_TEST_CHOICES,
        help=(
            "mwu_asymptotic: scipy Mann-Whitney U (asymptotic). "
            "rank_approx: rank-transform normal approximation (faster, ignores tie correction)."
        ),
    )
    p.add_argument("--n_jobs", type=int, default=1, help="Parallel workers. -1 means all CPU cores.")
    p.add_argument(
        "--parallel_backend",
        type=str,
        default="none",
        choices=PARALLEL_BACKEND_CHOICES,
        help="Parallel backend used when n_jobs!=1.",
    )
    p.add_argument("--max_subjects_per_group", type=int, default=None)
    p.add_argument("--skip_missing", action="store_true")
    p.add_argument(
        "--qc_overlap_sum",
        action="store_true",
        help="Compute per-subject saliency sum QC under overlap mask and save QC CSV/JSON.",
    )
    p.add_argument(
        "--qc_only",
        action="store_true",
        help="Run QC only (requires loading saliency), then exit before voxel-wise statistics.",
    )
    p.add_argument(
        "--qc_sum_target",
        type=float,
        default=1.0,
        help="Target overlap sum used in QC close-to-target check.",
    )
    p.add_argument(
        "--qc_sum_tol",
        type=float,
        default=0.05,
        help="Absolute tolerance for QC close-to-target check.",
    )
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--out_dir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    good_label, bad_label = parse_labels(args.labels)

    analysis_dir = args.analysis_dir.resolve()
    dataset_key = args.dataset_key or analysis_dir.name
    out_root = args.out_root.resolve()
    input_root = args.input_root.resolve()
    analysis_space = args.analysis_space
    template_saliency_root = (
        args.template_saliency_root.resolve() if args.template_saliency_root is not None else None
    )
    template_mask = args.template_mask.resolve() if args.template_mask is not None else None

    good_csv = build_csv_path(analysis_dir, dataset_key, args.min_age, args.max_age, good_label)
    bad_csv = build_csv_path(analysis_dir, dataset_key, args.min_age, args.max_age, bad_label)

    if args.out_dir is None:
        out_dir = out_root / dataset_key / (
            f"{dataset_key}_{analysis_space}_voxelwise_mwu_age{args.min_age}_{args.max_age}_{good_label}_vs_{bad_label}"
        )
    else:
        out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    good_subjects = load_group_subjects(
        csv_path=good_csv,
        input_root=input_root,
        max_subjects=args.max_subjects_per_group,
        skip_missing=args.skip_missing,
        analysis_space=analysis_space,
        brain_mask_mode=args.brain_mask_mode,
        template_saliency_root=template_saliency_root,
        template_saliency_name=args.template_saliency_name,
    )
    bad_subjects = load_group_subjects(
        csv_path=bad_csv,
        input_root=input_root,
        max_subjects=args.max_subjects_per_group,
        skip_missing=args.skip_missing,
        analysis_space=analysis_space,
        brain_mask_mode=args.brain_mask_mode,
        template_saliency_root=template_saliency_root,
        template_saliency_name=args.template_saliency_name,
    )

    combined_subjects = good_subjects + bad_subjects
    overlap_mask, ref_shape = build_overlap_mask(
        combined_subjects,
        brain_mask_thr=args.brain_mask_thr,
        brain_mask_mode=args.brain_mask_mode,
        brain_mask_eps=args.brain_mask_eps,
        analysis_space=analysis_space,
        template_mask=template_mask,
        check_affine_strict=args.check_affine_strict,
        affine_tol=float(args.affine_tol),
    )
    n_overlap_vox = int(overlap_mask.sum())

    print(f"good_csv: {good_csv}")
    print(f"bad_csv: {bad_csv}")
    print(f"analysis_space: {analysis_space}")
    if analysis_space == "template":
        print(f"template_saliency_root: {template_saliency_root}")
        print(f"template_saliency_name: {args.template_saliency_name}")
        print(f"template_mask: {template_mask}")
        print(f"check_affine_strict: {args.check_affine_strict} (tol={args.affine_tol})")
    else:
        print(f"input_root: {input_root}")
        print(f"brain_mask_mode(native): {args.brain_mask_mode}")
        print(f"brain_mask_thr(native): {args.brain_mask_thr}")
        print(f"brain_mask_eps(native): {args.brain_mask_eps}")
    print(f"good_subjects: {len(good_subjects)}")
    print(f"bad_subjects: {len(bad_subjects)}")
    print(f"reference_shape: {ref_shape}")
    print(f"overlap_voxels: {n_overlap_vox}")
    print(f"test_mode: {args.test_mode}")
    print(f"n_jobs: {args.n_jobs}")
    print(f"parallel_backend: {args.parallel_backend}")
    print(f"out_dir: {out_dir.resolve()}")

    if args.dry_run:
        return
    if analysis_space == "template":
        require_nibabel()

    good_mat, good_full_sums = load_group_matrix(good_subjects, overlap_mask=overlap_mask)
    bad_mat, bad_full_sums = load_group_matrix(bad_subjects, overlap_mask=overlap_mask)

    qc_csv_path: Path | None = None
    qc_summary_path: Path | None = None
    if args.qc_overlap_sum or args.qc_only:
        good_overlap_sums = np.sum(good_mat, axis=1, dtype=np.float64)
        bad_overlap_sums = np.sum(bad_mat, axis=1, dtype=np.float64)
        qc_rows = []
        qc_rows.extend(
            build_qc_rows(
                subjects=good_subjects,
                group_name=good_label,
                overlap_sums=good_overlap_sums,
                full_sums=good_full_sums,
                target=float(args.qc_sum_target),
                tol=float(args.qc_sum_tol),
            )
        )
        qc_rows.extend(
            build_qc_rows(
                subjects=bad_subjects,
                group_name=bad_label,
                overlap_sums=bad_overlap_sums,
                full_sums=bad_full_sums,
                target=float(args.qc_sum_target),
                tol=float(args.qc_sum_tol),
            )
        )

        qc_csv_path = out_dir / "qc_overlap_sum_per_subject.csv"
        with qc_csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "group",
                    "subject_id",
                    "full_sum",
                    "overlap_sum",
                    "overlap_fraction_of_full",
                    "abs_diff_to_target",
                    "close_to_target",
                ],
            )
            writer.writeheader()
            writer.writerows(qc_rows)

        qc_summary = summarize_qc_rows(
            qc_rows,
            target=float(args.qc_sum_target),
            tol=float(args.qc_sum_tol),
        )
        qc_summary_path = out_dir / "qc_overlap_sum_summary.json"
        qc_summary_path.write_text(json.dumps(qc_summary, indent=2))
        print(f"Saved QC per-subject CSV: {qc_csv_path.resolve()}")
        print(f"Saved QC summary JSON: {qc_summary_path.resolve()}")
        print(
            "QC overall overlap_sum: "
            f"mean={qc_summary['overall']['overlap_sum']['mean']:.6f}, "
            f"min={qc_summary['overall']['overlap_sum']['min']:.6f}, "
            f"max={qc_summary['overall']['overlap_sum']['max']:.6f}, "
            f"close_ratio={qc_summary['overall']['close_to_target_ratio']:.3f}"
        )

        if args.qc_only:
            print("qc_only=True, exiting before voxel-wise MWU.")
            return

    require_nibabel()

    effect = good_mat.mean(axis=0, dtype=np.float64) - bad_mat.mean(axis=0, dtype=np.float64)
    pvals = compute_voxelwise_pvals(
        good_mat,
        bad_mat,
        chunk_size=args.chunk_size,
        test_mode=args.test_mode,
        n_jobs=args.n_jobs,
        parallel_backend=args.parallel_backend,
    )
    reject, qvals = bh_fdr(pvals, alpha=float(args.fdr_alpha))
    neglog10p = -np.log10(np.clip(pvals, 1e-300, 1.0))

    p_map = np.ones(ref_shape, dtype=np.float32)
    neglog10p_map = np.zeros(ref_shape, dtype=np.float32)
    effect_map = np.zeros(ref_shape, dtype=np.float32)
    significance_mask = np.zeros(ref_shape, dtype=np.uint8)
    q_map = np.ones(ref_shape, dtype=np.float32)

    p_map[overlap_mask] = pvals.astype(np.float32)
    neglog10p_map[overlap_mask] = neglog10p.astype(np.float32)
    effect_map[overlap_mask] = effect.astype(np.float32)
    significance_mask[overlap_mask] = reject.astype(np.uint8)
    q_map[overlap_mask] = qvals.astype(np.float32)

    first_nifti_ref = None
    if analysis_space == "template" and template_mask is not None and template_mask.suffix != ".npy":
        first_nifti_ref = template_mask
    for rec in combined_subjects:
        if first_nifti_ref is not None:
            break
        candidate = rec["nifti_ref_path"]
        if candidate is not None:
            first_nifti_ref = Path(candidate)
            break

    affine = np.eye(4, dtype=np.float32)
    header: object | None = None
    if first_nifti_ref is not None:
        nib = require_nibabel()
        ref_img = nib.load(str(first_nifti_ref))
        affine = ref_img.affine
        header = ref_img.header.copy()

    p_path = out_dir / "p_map.nii.gz"
    neglog_path = out_dir / "neglog10p_map.nii.gz"
    effect_path = out_dir / "effect_direction_map.nii.gz"
    sig_path = out_dir / "significance_mask_fdr.nii.gz"
    q_path = out_dir / "q_map_fdr.nii.gz"

    save_nifti(p_map, p_path, affine, header, np.float32)
    save_nifti(neglog10p_map, neglog_path, affine, header, np.float32)
    save_nifti(effect_map, effect_path, affine, header, np.float32)
    save_nifti(significance_mask, sig_path, affine, header, np.uint8)
    save_nifti(q_map, q_path, affine, header, np.float32)

    summary = {
        "analysis_dir": str(analysis_dir),
        "dataset_key": dataset_key,
        "input_root": str(input_root),
        "analysis_space": analysis_space,
        "template_saliency_root": str(template_saliency_root) if template_saliency_root is not None else None,
        "template_saliency_name": args.template_saliency_name,
        "template_mask": str(template_mask) if template_mask is not None else None,
        "check_affine_strict": bool(args.check_affine_strict),
        "affine_tol": float(args.affine_tol),
        "min_age": int(args.min_age),
        "max_age": int(args.max_age),
        "good_label": good_label,
        "bad_label": bad_label,
        "good_csv": str(good_csv),
        "bad_csv": str(bad_csv),
        "good_n_subjects": len(good_subjects),
        "bad_n_subjects": len(bad_subjects),
        "shape": list(ref_shape),
        "overlap_voxels": n_overlap_vox,
        "fdr_alpha": float(args.fdr_alpha),
        "brain_mask_mode": args.brain_mask_mode,
        "brain_mask_thr": float(args.brain_mask_thr),
        "brain_mask_eps": float(args.brain_mask_eps),
        "chunk_size": int(args.chunk_size),
        "test_mode": args.test_mode,
        "n_jobs": int(args.n_jobs),
        "parallel_backend": args.parallel_backend,
        "qc_overlap_sum": bool(args.qc_overlap_sum),
        "qc_only": bool(args.qc_only),
        "qc_sum_target": float(args.qc_sum_target),
        "qc_sum_tol": float(args.qc_sum_tol),
        "qc_overlap_sum_per_subject_csv": str(qc_csv_path) if qc_csv_path is not None else None,
        "qc_overlap_sum_summary_json": str(qc_summary_path) if qc_summary_path is not None else None,
        "p_map": str(p_path),
        "neglog10p_map": str(neglog_path),
        "effect_direction_map": str(effect_path),
        "significance_mask_fdr": str(sig_path),
        "q_map_fdr": str(q_path),
        "significant_voxels_fdr": int(reject.sum()),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
