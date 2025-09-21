#!/usr/bin/env python3
"""Baseline evaluation harness for VGGT-SLAM drift diagnostics.

This script replays a fixed "office_loop" sequence alongside an optional
user-provided dataset in both SL(4) and Sim(3) modes. It collects the
metrics emitted by :meth:`GraphMap.write_poses_to_file` as well as the
optimizer diagnostics from :class:`PoseGraph`, produces accumulated drift
plots, and writes structured runtime summaries that can be used for
regressions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

import main as slam_main


@dataclass(frozen=True)
class EvalRunConfig:
    name: str
    use_sim3: bool
    overrides: Dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baseline SLAM drift diagnostics in SL(4) and Sim(3) modes",
    )
    parser.add_argument(
        "--office-loop",
        type=str,
        default="assets/office_loop",
        help="Path to the office_loop image directory (extracted).",
    )
    parser.add_argument(
        "--extra-dataset",
        type=str,
        default=None,
        help="Optional additional dataset directory to evaluate.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="assets/diagnostics",
        help="Directory where drift plots and summaries will be written.",
    )
    parser.add_argument(
        "--submap-size",
        type=int,
        default=None,
        help="Override the default submap size used by the pipeline.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help="Override the overlapping window size.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Override the confidence percentile for filtering points.",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help="Comma-separated list of evaluation config names to run (default runs all).",
    )
    parser.add_argument(
        "--calibration-json",
        type=str,
        default=None,
        help="Optional calibration JSON used for fixed-intrinsics configs.",
    )
    parser.add_argument(
        "--intrinsics-alpha",
        type=float,
        default=0.1,
        help="Default EMA coefficient used in the smoothing config.",
    )
    parser.add_argument(
        "--shared-threshold",
        type=float,
        default=5e-4,
        help="L2 threshold for shared-intrinsics adjustments in regression configs.",
    )
    return parser.parse_args()


def ensure_dataset(path: Path) -> Optional[Path]:
    """Return a directory containing images or ``None`` if unavailable."""
    if path.is_dir():
        if list(path.glob("*.png")) or list(path.glob("*.jpg")):
            return path
        # Search recursively for a directory with image files.
        for candidate in path.rglob("*.png"):
            return candidate.parent
        for candidate in path.rglob("*.jpg"):
            return candidate.parent
    return None


def default_evaluation_configs(args: argparse.Namespace) -> List[EvalRunConfig]:
    calib_path: Optional[str] = None
    if args.calibration_json:
        path = Path(args.calibration_json).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Calibration file not found: {path}")
        calib_path = str(path)

    configs = [
        EvalRunConfig("sl4_raw", use_sim3=False, overrides={}),
        EvalRunConfig(
            "sl4_ema",
            use_sim3=False,
            overrides={"intrinsics_alpha": args.intrinsics_alpha},
        ),
        EvalRunConfig(
            "sl4_shared",
            use_sim3=False,
            overrides={
                "intrinsics_alpha": args.intrinsics_alpha,
                "shared_intrinsics": True,
                "shared_intrinsics_threshold": args.shared_threshold,
            },
        ),
        EvalRunConfig("sim3", use_sim3=True, overrides={}),
    ]

    if calib_path is not None:
        configs.append(
            EvalRunConfig(
                "sl4_fixed",
                use_sim3=False,
                overrides={"fix_intrinsics": calib_path},
            )
        )

    if args.configs:
        requested = {name.strip() for name in args.configs.split(",") if name.strip()}
        config_map = {cfg.name: cfg for cfg in configs}
        missing = requested - set(config_map)
        if missing:
            raise ValueError(f"Unknown config names requested: {sorted(missing)}")
        configs = [config_map[name] for name in requested]

    return configs


def prepare_datasets(args: argparse.Namespace) -> List[Tuple[str, Path]]:
    datasets: List[Tuple[str, Path]] = []

    office_dir = ensure_dataset(Path(args.office_loop))
    if office_dir is None:
        zip_path = Path("office_loop.zip")
        target_root = Path(args.office_loop)
        if zip_path.exists():
            target_root.mkdir(parents=True, exist_ok=True)
            import zipfile

            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(target_root)
            office_dir = ensure_dataset(target_root)
    if office_dir is not None:
        datasets.append(("office_loop", office_dir))

    if args.extra_dataset:
        extra_path = ensure_dataset(Path(args.extra_dataset))
        if extra_path is None:
            raise FileNotFoundError(
                f"Could not find images in provided dataset: {args.extra_dataset}"
            )
        datasets.append((Path(args.extra_dataset).stem, extra_path))

    if not datasets:
        raise RuntimeError(
            "No datasets available. Provide --office-loop or --extra-dataset with valid images."
        )

    return datasets


def build_run_args(
    dataset_path: Path,
    config: EvalRunConfig,
    log_path: Path,
    script_args: argparse.Namespace,
) -> argparse.Namespace:
    cli_defaults = slam_main.parser.parse_args([])
    cli_defaults.image_folder = str(dataset_path)
    cli_defaults.use_sim3 = config.use_sim3
    cli_defaults.log_results = True
    cli_defaults.log_metrics = True
    cli_defaults.log_path = str(log_path)
    cli_defaults.skip_dense_log = True
    cli_defaults.vis_map = False
    cli_defaults.vis_flow = False
    cli_defaults.plot_focal_lengths = False

    if script_args.submap_size is not None:
        cli_defaults.submap_size = script_args.submap_size
    if script_args.overlap is not None:
        cli_defaults.overlapping_window_size = script_args.overlap
    if script_args.conf_threshold is not None:
        cli_defaults.conf_threshold = script_args.conf_threshold

    for key, value in config.overrides.items():
        if value is None:
            continue
        setattr(cli_defaults, key, value)

    return cli_defaults


def load_pose_metrics(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Expected pose log at {path}")
    data = np.loadtxt(path, comments="#")
    if data.ndim == 1:
        data = data[np.newaxis, :]
    return data


def accumulate_drift(metrics: np.ndarray) -> Dict[str, np.ndarray]:
    singular_vals = metrics[:, 8:11]
    proj_norm_xyz = metrics[:, 11]
    proj_row_w = metrics[:, 13]

    scale_drift = np.abs(singular_vals - 1.0).max(axis=1)
    shear_drift = proj_norm_xyz
    projective_bias = np.abs(proj_row_w - 1.0)

    return {
        "scale": np.cumsum(scale_drift),
        "shear": np.cumsum(shear_drift),
        "projective_bias": np.cumsum(projective_bias),
    }


def plot_drift(
    frame_ids: np.ndarray,
    accumulated: Dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, values in accumulated.items():
        if len(values) == 0:
            continue
        ax.plot(frame_ids, values, label=label.replace("_", " "))
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Accumulated drift")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_evaluations(args: argparse.Namespace) -> List[Dict[str, object]]:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = prepare_datasets(args)
    configs = default_evaluation_configs(args)
    summaries: List[Dict[str, object]] = []

    for dataset_name, dataset_path in datasets:
        for config in configs:
            run_dir = output_root / dataset_name / config.name
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "poses_with_metrics.txt"

            run_args = build_run_args(dataset_path, config, log_path, args)

            start = time.perf_counter()
            run_summary = slam_main.run_pipeline(run_args)
            runtime_sec = time.perf_counter() - start

            run_summary.update(
                {
                    "dataset": dataset_name,
                    "dataset_path": str(dataset_path),
                    "config": config.name,
                    "use_sim3": config.use_sim3,
                    "runtime_sec": runtime_sec,
                    "metrics_log": str(log_path),
                    "output_dir": str(run_dir),
                }
            )

            metrics = load_pose_metrics(log_path)
            frame_ids = metrics[:, 0]
            accumulated = accumulate_drift(metrics)
            drift_plot_path = run_dir / "drift.png"
            plot_drift(
                frame_ids,
                accumulated,
                drift_plot_path,
                title=f"{dataset_name} ({config.name}) drift",
            )

            run_summary["drift_plot"] = str(drift_plot_path)
            run_summary["drift_final"] = {
                label: float(values[-1]) if len(values) else math.nan
                for label, values in accumulated.items()
            }
            run_summary["num_frames"] = int(frame_ids.size)

            summary_path = run_dir / "summary.json"
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(run_summary, fh, indent=2)

            summaries.append(run_summary)

    master_summary_path = output_root / "baseline_eval_summary.json"
    with open(master_summary_path, "w", encoding="utf-8") as fh:
        json.dump(summaries, fh, indent=2)

    write_summary_tables(summaries, output_root)

    return summaries


def write_summary_tables(summaries: List[Dict[str, object]], output_root: Path) -> None:
    if not summaries:
        return

    csv_path = output_root / "baseline_eval_summary.csv"
    md_path = output_root / "baseline_eval_summary.md"

    fieldnames = [
        "dataset",
        "config",
        "use_sim3",
        "num_frames",
        "runtime_sec",
        "loop_closures",
        "loop_success",
        "scale_drift",
        "shear_drift",
        "projective_bias",
        "intrinsics_mode",
        "intrinsics_adjustments",
        "metrics_log",
    ]

    def to_row(summary: Dict[str, object]) -> Dict[str, object]:
        drift = summary.get("drift_final", {}) or {}
        num_closures = int(summary.get("num_loop_closures", 0))
        adjustments = summary.get("intrinsics_adjustments", []) or []
        return {
            "dataset": summary.get("dataset"),
            "config": summary.get("config"),
            "use_sim3": bool(summary.get("use_sim3", False)),
            "num_frames": int(summary.get("num_frames", 0)),
            "runtime_sec": float(summary.get("runtime_sec", float("nan"))),
            "loop_closures": num_closures,
            "loop_success": bool(num_closures > 0),
            "scale_drift": float(drift.get("scale", float("nan"))),
            "shear_drift": float(drift.get("shear", float("nan"))),
            "projective_bias": float(drift.get("projective_bias", float("nan"))),
            "intrinsics_mode": summary.get("intrinsics_mode"),
            "intrinsics_adjustments": len(adjustments),
            "metrics_log": summary.get("metrics_log"),
        }

    rows = [to_row(summary) for summary in summaries]

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(fieldnames) + " |\n")
        fh.write("|" + "|".join([" --- " for _ in fieldnames]) + "|\n")
        for row in rows:
            formatted = []
            for name in fieldnames:
                value = row[name]
                if isinstance(value, float):
                    formatted.append(f"{value:.4f}" if math.isfinite(value) else "nan")
                else:
                    formatted.append(str(value))
            fh.write("| " + " | ".join(formatted) + " |\n")


def main() -> None:
    args = parse_args()
    summaries = run_evaluations(args)
    print(f"Wrote {len(summaries)} evaluation summaries under {args.output_root}")


if __name__ == "__main__":
    main()
