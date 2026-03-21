#!/usr/bin/env python3
"""Register saliency maps to a common template space using ANTs or FSL."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SUBJECT_RE = re.compile(r"(sub-[A-Za-z0-9]+)")
DEFAULT_ANALYSIS_DIR = Path("analysis/bhb_quasiraw_balanced_all")
DEFAULT_INPUT_ROOT = Path("/space_lin1/BHB/BHB_val/val_quasiraw_roi")
BACKEND_CHOICES = ("ants", "fsl")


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
    match = SUBJECT_RE.search(str(row))
    if match:
        return match.group(1)
    raise ValueError(f"Cannot infer subject id from row: {row}")


def build_csv_path(analysis_dir: Path, dataset_key: str, min_age: int, max_age: int, label: str) -> Path:
    return analysis_dir / f"{dataset_key}_val_age{min_age}_{max_age}_{label}.csv"


def load_subjects_from_csv(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    subjects: list[str] = []
    seen: set[str] = set()
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = extract_subject_id(row)
            if sid not in seen:
                subjects.append(sid)
                seen.add(sid)
    if not subjects:
        raise ValueError(f"No subjects found in {csv_path}")
    return subjects


def collect_subjects(args: argparse.Namespace) -> list[str]:
    if args.subjects_csv is not None:
        return load_subjects_from_csv(args.subjects_csv.resolve())

    if args.min_age is None or args.max_age is None or not args.labels:
        raise ValueError(
            "When --subjects_csv is not provided, you must set --min_age --max_age --labels."
        )

    analysis_dir = args.analysis_dir.resolve()
    dataset_key = args.dataset_key or analysis_dir.name
    subjects: list[str] = []
    seen: set[str] = set()
    for label in args.labels:
        csv_path = build_csv_path(analysis_dir, dataset_key, args.min_age, args.max_age, label)
        for sid in load_subjects_from_csv(csv_path):
            if sid not in seen:
                subjects.append(sid)
                seen.add(sid)
    return subjects


def run_cmd(cmd: list[str], dry_run: bool) -> None:
    print("[CMD]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _config_exists_in_fsldir(name: str) -> bool:
    fsldir = os.environ.get("FSLDIR")
    if not fsldir:
        return False
    base = Path(fsldir) / "etc" / "flirtsch"
    return (base / name).exists() or (base / f"{name}.cnf").exists()


def resolve_fnirt_config(config_arg: str, template_path: Path) -> str | None:
    cfg = str(config_arg).strip()
    if cfg.lower() in {"", "none", "null", "off"}:
        return None
    if cfg.lower() != "auto":
        return cfg

    tpl = template_path.name.lower()
    candidates: list[str]
    if "1mm" in tpl:
        candidates = ["T1_2_MNI152_1mm", "T1_2_MNI152_2mm"]
    elif "2mm" in tpl:
        candidates = ["T1_2_MNI152_2mm", "T1_2_MNI152_1mm"]
    else:
        candidates = ["T1_2_MNI152_2mm", "T1_2_MNI152_1mm"]

    for cand in candidates:
        if _config_exists_in_fsldir(cand):
            return cand
    return None


def resolve_t1_path(subject_dir: Path) -> Path:
    candidates = [subject_dir / "t1.nii.gz", subject_dir / "t1.nii"]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing t1 NIfTI in {subject_dir}.")


def required_output_paths(out_dir: Path, args: argparse.Namespace) -> list[Path]:
    out_sal = out_dir / args.output_saliency_name
    out_t1 = out_dir / args.output_t1_name
    if args.backend == "ants":
        warp = out_dir / f"{args.transform_prefix}1Warp.nii.gz"
        affine = out_dir / f"{args.transform_prefix}0GenericAffine.mat"
        return [out_sal, out_t1, warp, affine]
    if args.backend == "fsl":
        affine = out_dir / f"{args.transform_prefix}affine.mat"
        affine_t1 = out_dir / f"{args.transform_prefix}t1_affine.nii.gz"
        warp_coef = out_dir / f"{args.transform_prefix}warpcoef.nii.gz"
        return [out_sal, out_t1, affine, affine_t1, warp_coef]
    raise ValueError(f"Unsupported backend: {args.backend}")


def is_subject_complete(out_dir: Path, args: argparse.Namespace) -> bool:
    if not out_dir.exists():
        return False
    required = required_output_paths(out_dir, args)
    return all(p.exists() for p in required)


def process_subject(subject_id: str, args: argparse.Namespace) -> tuple[str, str]:
    in_dir = args.input_root / subject_id
    out_dir = args.output_root / subject_id
    if not args.force and is_subject_complete(out_dir, args):
        return subject_id, "skip_complete"
    out_dir.mkdir(parents=True, exist_ok=True)

    moving_t1 = resolve_t1_path(in_dir)
    moving_sal = in_dir / args.input_saliency_name
    if not moving_sal.exists():
        raise FileNotFoundError(f"Missing saliency NIfTI: {moving_sal}")

    out_sal = out_dir / args.output_saliency_name
    out_t1 = out_dir / args.output_t1_name
    if args.backend == "ants":
        prefix = str(out_dir / args.transform_prefix)
        warp = out_dir / f"{args.transform_prefix}1Warp.nii.gz"
        affine = out_dir / f"{args.transform_prefix}0GenericAffine.mat"

        reg_cmd = [
            args.ants_registration_cmd,
            "-d",
            "3",
            "-f",
            str(args.template),
            "-m",
            str(moving_t1),
            "-o",
            prefix,
            "-t",
            args.transform_type,
        ]
        if args.reg_threads is not None:
            reg_cmd.extend(["-n", str(args.reg_threads)])
        run_cmd(reg_cmd, dry_run=args.dry_run)

        apply_sal_cmd = [
            args.ants_apply_cmd,
            "-d",
            "3",
            "-i",
            str(moving_sal),
            "-r",
            str(args.template),
            "-o",
            str(out_sal),
            "-n",
            args.saliency_interp,
            "-t",
            str(warp),
            "-t",
            str(affine),
        ]
        run_cmd(apply_sal_cmd, dry_run=args.dry_run)

        apply_t1_cmd = [
            args.ants_apply_cmd,
            "-d",
            "3",
            "-i",
            str(moving_t1),
            "-r",
            str(args.template),
            "-o",
            str(out_t1),
            "-n",
            "Linear",
            "-t",
            str(warp),
            "-t",
            str(affine),
        ]
        run_cmd(apply_t1_cmd, dry_run=args.dry_run)
        return subject_id, "ok"

    if args.backend == "fsl":
        affine = out_dir / f"{args.transform_prefix}affine.mat"
        affine_t1 = out_dir / f"{args.transform_prefix}t1_affine.nii.gz"
        warp_coef = out_dir / f"{args.transform_prefix}warpcoef.nii.gz"

        flirt_cmd = [
            args.flirt_cmd,
            "-in",
            str(moving_t1),
            "-ref",
            str(args.template),
            "-omat",
            str(affine),
            "-out",
            str(affine_t1),
            "-dof",
            str(args.flirt_dof),
            "-interp",
            args.flirt_interp,
        ]
        run_cmd(flirt_cmd, dry_run=args.dry_run)

        fnirt_cmd = [
            args.fnirt_cmd,
            f"--in={moving_t1}",
            f"--aff={affine}",
            f"--cout={warp_coef}",
            f"--iout={out_t1}",
            f"--ref={args.template}",
        ]
        if args.fnirt_config_resolved:
            fnirt_cmd.append(f"--config={args.fnirt_config_resolved}")
        if args.fnirt_refmask is not None:
            fnirt_cmd.append(f"--refmask={args.fnirt_refmask}")
        run_cmd(fnirt_cmd, dry_run=args.dry_run)

        apply_sal_cmd = [
            args.applywarp_cmd,
            f"--in={moving_sal}",
            f"--ref={args.template}",
            f"--warp={warp_coef}",
            f"--out={out_sal}",
            f"--interp={args.applywarp_interp}",
        ]
        run_cmd(apply_sal_cmd, dry_run=args.dry_run)
        return subject_id, "ok"

    raise ValueError(f"Unsupported backend: {args.backend}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects_csv", type=Path, default=None, help="Optional CSV with path/subject columns.")
    p.add_argument("--analysis_dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    p.add_argument("--dataset_key", type=str, default=None)
    p.add_argument("--min_age", type=int, default=None)
    p.add_argument("--max_age", type=int, default=None)
    p.add_argument("--labels", nargs="+", default=None)

    p.add_argument("--input_root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--output_root", type=Path, required=True)
    p.add_argument("--template", type=Path, required=True, help="Target template NIfTI (e.g., MNI152 1mm).")
    p.add_argument(
        "--backend",
        type=str,
        default="ants",
        choices=BACKEND_CHOICES,
        help="Registration backend: ants (antsRegistrationSyNQuick) or fsl (flirt+fnirt+applywarp).",
    )

    p.add_argument("--input_saliency_name", type=str, default="saliency.nii.gz")
    p.add_argument("--output_saliency_name", type=str, default="saliency_mni.nii.gz")
    p.add_argument("--output_t1_name", type=str, default="t1_mni.nii.gz")
    p.add_argument("--transform_prefix", type=str, default="ants_")
    p.add_argument("--transform_type", type=str, default="s", help="ANTs SyNQuick transform type (s/a/r).")
    p.add_argument("--saliency_interp", type=str, default="Linear", help="ANTs interpolation for saliency.")
    p.add_argument("--reg_threads", type=int, default=1, help="ANTs registration threads per subject.")
    p.add_argument("--n_jobs", type=int, default=1, help="Subjects in parallel.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")

    # ANTs backend
    p.add_argument("--ants_registration_cmd", type=str, default="antsRegistrationSyNQuick.sh")
    p.add_argument("--ants_apply_cmd", type=str, default="antsApplyTransforms")
    # FSL backend
    p.add_argument("--flirt_cmd", type=str, default="flirt")
    p.add_argument("--fnirt_cmd", type=str, default="fnirt")
    p.add_argument("--applywarp_cmd", type=str, default="applywarp")
    p.add_argument("--flirt_dof", type=int, default=12)
    p.add_argument("--flirt_interp", type=str, default="trilinear")
    p.add_argument(
        "--fnirt_config",
        type=str,
        default="auto",
        help=(
            "FNIRT config. Use auto to infer from template (preferred), or set explicit name/path "
            "(e.g., T1_2_MNI152_2mm). Use none/empty to disable config argument."
        ),
    )
    p.add_argument("--fnirt_refmask", type=Path, default=None)
    p.add_argument("--applywarp_interp", type=str, default="trilinear")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.backend == "fsl" and args.transform_prefix == "ants_":
        args.transform_prefix = "fsl_"
    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    args.template = args.template.resolve()
    if args.fnirt_refmask is not None:
        args.fnirt_refmask = args.fnirt_refmask.resolve()
    args.fnirt_config_resolved = None

    if not args.template.exists():
        raise FileNotFoundError(f"Template not found: {args.template}")
    if not args.input_root.exists():
        raise FileNotFoundError(f"Input root not found: {args.input_root}")
    if args.fnirt_refmask is not None and not args.fnirt_refmask.exists():
        raise FileNotFoundError(f"fnirt_refmask not found: {args.fnirt_refmask}")

    if args.backend == "ants":
        if shutil.which(args.ants_registration_cmd) is None and not args.dry_run:
            raise FileNotFoundError(f"Cannot find ANTs command: {args.ants_registration_cmd}")
        if shutil.which(args.ants_apply_cmd) is None and not args.dry_run:
            raise FileNotFoundError(f"Cannot find ANTs command: {args.ants_apply_cmd}")
    elif args.backend == "fsl":
        args.fnirt_config_resolved = resolve_fnirt_config(args.fnirt_config, args.template)
        tpl = args.template.name.lower()
        cfg = (args.fnirt_config_resolved or "").lower()
        if "1mm" in tpl and "2mm" in cfg:
            raise ValueError(
                "Template is 1mm but fnirt_config resolves to 2mm. "
                "Use --fnirt_config auto/none or switch template to MNI152_T1_2mm."
            )
        if "2mm" in tpl and "1mm" in cfg:
            raise ValueError(
                "Template is 2mm but fnirt_config resolves to 1mm. "
                "Use --fnirt_config auto/none or switch template to MNI152_T1_1mm."
            )
        if shutil.which(args.flirt_cmd) is None and not args.dry_run:
            raise FileNotFoundError(f"Cannot find FSL command: {args.flirt_cmd}")
        if shutil.which(args.fnirt_cmd) is None and not args.dry_run:
            raise FileNotFoundError(f"Cannot find FSL command: {args.fnirt_cmd}")
        if shutil.which(args.applywarp_cmd) is None and not args.dry_run:
            raise FileNotFoundError(f"Cannot find FSL command: {args.applywarp_cmd}")
    else:
        raise ValueError(f"Unsupported backend: {args.backend}")

    subjects = collect_subjects(args)
    print(f"subjects: {len(subjects)}")
    print(f"backend: {args.backend}")
    print(f"input_root: {args.input_root}")
    print(f"output_root: {args.output_root}")
    print(f"template: {args.template}")
    if args.backend == "fsl":
        print(f"fnirt_config_resolved: {args.fnirt_config_resolved}")
    print(f"n_jobs: {args.n_jobs}")
    print(f"dry_run: {args.dry_run}")

    def _run_one(sid: str) -> tuple[str, str]:
        return process_subject(sid, args)

    if args.n_jobs == 1:
        results = [_run_one(sid) for sid in subjects]
    else:
        n_jobs_eff = max(1, args.n_jobs)
        with ThreadPoolExecutor(max_workers=n_jobs_eff) as ex:
            results = list(ex.map(_run_one, subjects))

    status_count: dict[str, int] = {}
    for _, st in results:
        status_count[st] = status_count.get(st, 0) + 1
    print("status_count:", status_count)


if __name__ == "__main__":
    main()
