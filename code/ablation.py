"""ablation.py - Reproducible ablation & robustness experiment runner.

Measures how reconstruction and detection performance change when:
  1) Virtual-sensor count is reduced (e.g. 20 -> 14 -> 10).
  2) Additive Gaussian noise is injected into pressure inputs.

Produces:
  * ``ablation_summary.csv``    - one row per (sensor_count, noise_level)
  * Summary plots (metric vs noise, metric vs sensors)
  * Per-condition example reconstructions and error histograms

Example - full run::

    python code/ablation.py \\
        --recon-path outputs/models/recon_best.pt \\
        --direct-path outputs/models/direct_best.pt \\
        --mode to20 --out-dir outputs/ablation \\
        --sensor-sets 20,14,10 --noise-levels 0.0,0.005,0.01,0.02 \\
        --batch-size 16

Example - quick debug::

    python code/ablation.py \\
        --recon-path outputs/models/recon_best.pt \\
        --mode to20 --out-dir outputs/ablation_debug \\
        --sensor-sets 20,14 --noise-levels 0.0,0.01 \\
        --max-samples 50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- project imports ------------------------------------------------------
_project_root = str(Path(__file__).resolve().parent.parent)

# When invoked as `python code/ablation.py`, Python puts code/ on sys.path[0]
# and the stdlib 'code' module can shadow our local package.  Fix:
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
# Force reload our package in case the stdlib 'code' was cached
if "code" in sys.modules:
    del sys.modules["code"]

from code.models import get_model, ReconSmall, DirectCNN
from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.detect_improved import detect_leading_edge_improved
from code.utils import (
    psnr,
    ssim,
    pearson_corr,
    load_checkpoint,
    save_prediction_grid,
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Sensor-reduction & noise helpers
# ---------------------------------------------------------------------------

def compute_keep_indices(total: int, keep: int) -> np.ndarray:
    """Return *keep* evenly-spaced indices in ``[0, total-1]``."""
    return np.round(np.linspace(0, total - 1, keep)).astype(int)


def simulate_sensor_reduction(
    pressures: torch.Tensor,
    keep_indices: np.ndarray,
    total_sensors: int = 20,
    fill: str = "zero",
) -> torch.Tensor:
    """Zero-out or interpolate virtual sensors not in *keep_indices*.

    Parameters
    ----------
    pressures : Tensor, shape ``(B, 1, 2, 10)`` for to20 mode.
    keep_indices : 1-D array of sensor indices to keep (0..19).
    total_sensors : int (default 20).
    fill : ``'zero'`` (default) sets dropped sensors to 0.

    Returns
    -------
    Modified pressure tensor (same shape, cloned).
    """
    p = pressures.clone()
    B = p.shape[0]
    # Reshape to (B, 20) for easy indexing
    flat = p.view(B, -1)  # (B, 20) if (B,1,2,10)
    n_features = flat.shape[1]

    if n_features != total_sensors:
        # If shape doesn't match expected sensor count, return unmodified
        return p

    mask = np.zeros(total_sensors, dtype=bool)
    mask[keep_indices] = True
    drop_indices = np.where(~mask)[0]

    if fill == "zero":
        flat[:, drop_indices] = 0.0
    # Could add 'nearest' fill here in the future

    return flat.view_as(p)


def add_gaussian_noise(
    pressures: torch.Tensor,
    sigma: float,
    clip: bool = True,
) -> torch.Tensor:
    """Add Gaussian noise with std *sigma* to *pressures*.

    Assumes pressures are normalised to [0, 1].  If *clip* is True, clamps
    the result back to [0, 1].
    """
    if sigma <= 0.0:
        return pressures
    p = pressures.clone()
    noise = torch.randn_like(p) * sigma
    p = p + noise
    if clip:
        p = p.clamp(0.0, 1.0)
    return p


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _rms(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def _mae(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    return float(np.mean(np.abs(arr)))


# ---------------------------------------------------------------------------
# Per-condition evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_condition(
    recon_model: ReconSmall,
    direct_model: Optional[DirectCNN],
    loader: DataLoader,
    sensor_count: int,
    noise_sigma: float,
    total_sensors: int,
    device: torch.device,
    mm_per_pixel: float,
    max_samples: Optional[int],
    example_dir: Path,
    seed: int,
) -> Dict[str, float]:
    """Run inference for one (sensor_count, noise_sigma) condition.

    Returns a dict of aggregated metrics.
    """
    _set_seed(seed)  # ensure reproducibility per condition

    keep = compute_keep_indices(total_sensors, sensor_count)
    do_reduce = sensor_count < total_sensors

    all_ssim: List[float] = []
    all_psnr: List[float] = []
    all_corr: List[float] = []
    indirect_errors: List[float] = []
    direct_errors: List[float] = []
    n_processed = 0

    example_preds: List[torch.Tensor] = []
    example_gts: List[torch.Tensor] = []

    for batch in loader:
        pressures = batch[0].to(device).float()
        gt_imgs = batch[1].to(device).float()
        labels = batch[2]   # may be None
        B = pressures.size(0)

        # --- perturbations -------------------------------------------------
        if do_reduce:
            pressures = simulate_sensor_reduction(pressures, keep, total_sensors)
        pressures = add_gaussian_noise(pressures, noise_sigma)

        # --- reconstruction ------------------------------------------------
        pred_imgs = recon_model(pressures).clamp(0, 1)

        for i in range(B):
            p = pred_imgs[i: i + 1]
            g = gt_imgs[i: i + 1]
            all_ssim.append(ssim(p, g))
            all_psnr.append(psnr(p, g))
            all_corr.append(pearson_corr(p, g))

        # --- indirect detection --------------------------------------------
        if labels is not None:
            for i in range(B):
                lbl = labels[i]
                if lbl is None or (isinstance(lbl, torch.Tensor) and torch.isnan(lbl)):
                    continue
                gt_px = float(lbl)
                try:
                    pred_px = detect_leading_edge_improved(pred_imgs[i])
                    if pred_px is not None:
                        indirect_errors.append(float(pred_px) - gt_px)
                except Exception:
                    pass  # skip bad samples

        # --- direct detection ----------------------------------------------
        if direct_model is not None and labels is not None:
            direct_preds = direct_model(pressures).cpu()
            for i in range(B):
                lbl = labels[i]
                if lbl is None or (isinstance(lbl, torch.Tensor) and torch.isnan(lbl)):
                    continue
                gt_px = float(lbl)
                direct_errors.append(float(direct_preds[i]) - gt_px)

        # --- examples (first 5) -------------------------------------------
        if len(example_preds) < 5:
            need = 5 - len(example_preds)
            example_preds.append(pred_imgs[:need].cpu())
            example_gts.append(gt_imgs[:need].cpu())

        n_processed += B
        if max_samples and n_processed >= max_samples:
            break

    # --- save examples -----------------------------------------------------
    example_dir.mkdir(parents=True, exist_ok=True)
    if example_preds:
        ep = torch.cat(example_preds)[:5]
        eg = torch.cat(example_gts)[:5]
        save_prediction_grid(ep, eg, example_dir / "recon_examples.png", nrow=5)

    # --- save error histogram if errors exist ------------------------------
    ind_err = np.array(indirect_errors)
    dir_err = np.array(direct_errors)

    if len(ind_err) > 0:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(ind_err * mm_per_pixel, bins=max(10, len(ind_err) // 5), edgecolor="k", alpha=0.7)
        ax.set_xlabel("Error (mm)")
        ax.set_title(f"Indirect error | sensors={sensor_count} noise={noise_sigma}")
        fig.tight_layout()
        fig.savefig(str(example_dir / "error_hist_indirect.png"), dpi=100)
        plt.close(fig)

    if len(dir_err) > 0:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(dir_err * mm_per_pixel, bins=max(10, len(dir_err) // 5), edgecolor="k", alpha=0.7, color="orange")
        ax.set_xlabel("Error (mm)")
        ax.set_title(f"Direct error | sensors={sensor_count} noise={noise_sigma}")
        fig.tight_layout()
        fig.savefig(str(example_dir / "error_hist_direct.png"), dpi=100)
        plt.close(fig)

    # --- aggregate ---------------------------------------------------------
    safe_psnr = [v for v in all_psnr if v != float("inf")]
    metrics: Dict[str, float] = {
        "sensor_count": sensor_count,
        "noise_level": noise_sigma,
        "n_samples": n_processed,
        "mean_SSIM": float(np.mean(all_ssim)) if all_ssim else 0.0,
        "std_SSIM": float(np.std(all_ssim)) if all_ssim else 0.0,
        "mean_PSNR": float(np.mean(safe_psnr)) if safe_psnr else 0.0,
        "std_PSNR": float(np.std(safe_psnr)) if safe_psnr else 0.0,
        "mean_CORR": float(np.mean(all_corr)) if all_corr else 0.0,
        "std_CORR": float(np.std(all_corr)) if all_corr else 0.0,
        "indirect_RMS_px": _rms(ind_err),
        "indirect_RMS_mm": _rms(ind_err) * mm_per_pixel,
        "indirect_MAE_px": _mae(ind_err),
        "direct_RMS_px": _rms(dir_err) if len(dir_err) > 0 else float("nan"),
        "direct_RMS_mm": _rms(dir_err) * mm_per_pixel if len(dir_err) > 0 else float("nan"),
        "direct_MAE_px": _mae(dir_err) if len(dir_err) > 0 else float("nan"),
    }
    return metrics


# ---------------------------------------------------------------------------
# Summary plots
# ---------------------------------------------------------------------------

def _plot_metric_vs_noise(
    rows: List[Dict],
    sensor_sets: List[int],
    out_dir: Path,
) -> None:
    """For each sensor count, plot metrics vs noise level."""
    metric_keys = ["mean_SSIM", "mean_PSNR", "mean_CORR", "indirect_RMS_mm", "direct_RMS_mm"]
    labels = ["SSIM", "PSNR (dB)", "Pearson CORR", "Indirect RMS (mm)", "Direct RMS (mm)"]

    fig, axes = plt.subplots(1, len(metric_keys), figsize=(4 * len(metric_keys), 4))
    if len(metric_keys) == 1:
        axes = [axes]

    for ax, mkey, lab in zip(axes, metric_keys, labels):
        for sc in sensor_sets:
            sub = [r for r in rows if int(r["sensor_count"]) == sc]
            if not sub:
                continue
            xs = [float(r["noise_level"]) for r in sub]
            ys = [float(r[mkey]) if not math.isnan(float(r[mkey])) else None for r in sub]
            valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if valid:
                ax.plot(*zip(*valid), "o-", label=f"{sc} sensors", markersize=4)
        ax.set_xlabel("Noise sigma")
        ax.set_ylabel(lab)
        ax.set_title(lab)
        ax.legend(fontsize=7)
    fig.suptitle("Metrics vs Noise Level", fontsize=11)
    fig.tight_layout()
    fig.savefig(str(out_dir / "metric_vs_noise.png"), dpi=150)
    plt.close(fig)


def _plot_metric_vs_sensors(
    rows: List[Dict],
    noise_levels: List[float],
    out_dir: Path,
) -> None:
    """For each noise level, plot metrics vs sensor count."""
    metric_keys = ["mean_SSIM", "mean_PSNR", "mean_CORR", "indirect_RMS_mm", "direct_RMS_mm"]
    labels = ["SSIM", "PSNR (dB)", "Pearson CORR", "Indirect RMS (mm)", "Direct RMS (mm)"]

    fig, axes = plt.subplots(1, len(metric_keys), figsize=(4 * len(metric_keys), 4))
    if len(metric_keys) == 1:
        axes = [axes]

    for ax, mkey, lab in zip(axes, metric_keys, labels):
        for nl in noise_levels:
            sub = [r for r in rows if abs(float(r["noise_level"]) - nl) < 1e-9]
            if not sub:
                continue
            xs = [int(r["sensor_count"]) for r in sub]
            ys = [float(r[mkey]) if not math.isnan(float(r[mkey])) else None for r in sub]
            valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if valid:
                ax.plot(*zip(*valid), "s--", label=f"sigma={nl}", markersize=4)
        ax.set_xlabel("Sensor count")
        ax.set_ylabel(lab)
        ax.set_title(lab)
        ax.legend(fontsize=7)
    fig.suptitle("Metrics vs Sensor Count", fontsize=11)
    fig.tight_layout()
    fig.savefig(str(out_dir / "metric_vs_sensors.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main ablation runner
# ---------------------------------------------------------------------------

def run_ablation(args: argparse.Namespace) -> None:
    """Execute the full ablation experiment grid."""
    t_start = time.time()
    _set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    plots_dir = out_dir / "plots"
    examples_dir = out_dir / "examples"
    plots_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)

    sensor_sets = [int(s.strip()) for s in args.sensor_sets.split(",")]
    noise_levels = [float(n.strip()) for n in args.noise_levels.split(",")]
    total_sensors = 20 if args.mode == "to20" else 3
    mm_per_pixel: float = args.mm_per_pixel

    if args.max_samples:
        print(f"WARNING: quick mode - max_samples={args.max_samples}")

    # ---- Dataset ----------------------------------------------------------
    print("Loading dataset ...")
    try:
        ds = FlowPressureDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            mode=args.mode,
            mm_per_pixel=mm_per_pixel,
        )
    except ValueError:
        print("Row mismatch - using interpolated dataset ...")
        interp_ds = FlowPressureInterpolatedDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            output_sensor_mode=args.mode,
        )
        ds = FlowPressureDataset(
            images_dir=args.images,
            preloaded_pressures=interp_ds.pressures,
            preloaded_times=interp_ds.frame_times,
            mode=args.mode,
            pressure_file=args.pressures,
            mm_per_pixel=mm_per_pixel,
        )

    # Limit test set if requested
    if args.max_samples and args.max_samples < len(ds):
        indices = list(range(args.max_samples))
        ds = Subset(ds, indices)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    # ---- Models -----------------------------------------------------------
    print(f"Loading recon model from {args.recon_path}")
    recon_model: ReconSmall = get_model(mode=args.mode, direct=False)
    load_checkpoint(args.recon_path, recon_model, device=device)
    recon_model = recon_model.to(device).eval()

    direct_model: Optional[DirectCNN] = None
    if args.direct_path:
        print(f"Loading direct model from {args.direct_path}")
        direct_model = get_model(mode=args.mode, direct=True)
        load_checkpoint(args.direct_path, direct_model, device=device)
        direct_model = direct_model.to(device).eval()

    # ---- CSV setup --------------------------------------------------------
    csv_path = out_dir / "ablation_summary.csv"
    fieldnames = [
        "sensor_count", "noise_level", "n_samples",
        "mean_SSIM", "std_SSIM",
        "mean_PSNR", "std_PSNR",
        "mean_CORR", "std_CORR",
        "indirect_RMS_px", "indirect_RMS_mm", "indirect_MAE_px",
        "direct_RMS_px", "direct_RMS_mm", "direct_MAE_px",
    ]
    # Write header
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    all_rows: List[Dict] = []
    n_conditions = len(sensor_sets) * len(noise_levels)
    cond_idx = 0

    # ---- Experiment grid --------------------------------------------------
    for sc in sensor_sets:
        for nl in noise_levels:
            cond_idx += 1
            tag = f"s{sc}_n{nl}"
            cond_dir = examples_dir / tag
            print(
                f"\n[{cond_idx}/{n_conditions}] sensors={sc}  noise_sigma={nl}  "
                f"(elapsed {time.time() - t_start:.1f}s)"
            )

            metrics = evaluate_condition(
                recon_model=recon_model,
                direct_model=direct_model,
                loader=loader,
                sensor_count=sc,
                noise_sigma=nl,
                total_sensors=total_sensors,
                device=device,
                mm_per_pixel=mm_per_pixel,
                max_samples=args.max_samples,
                example_dir=cond_dir,
                seed=args.seed,
            )

            # Format floats for CSV
            row = {}
            for k, v in metrics.items():
                if isinstance(v, float):
                    row[k] = f"{v:.6f}" if not math.isnan(v) else "NaN"
                else:
                    row[k] = v
            all_rows.append(row)

            # Append to CSV
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)

            print(
                f"  SSIM={metrics['mean_SSIM']:.4f}  "
                f"PSNR={metrics['mean_PSNR']:.2f}  "
                f"CORR={metrics['mean_CORR']:.4f}  "
                f"ind_RMS_mm={metrics['indirect_RMS_mm']:.3f}"
            )

    # ---- Summary plots ----------------------------------------------------
    print("\nGenerating summary plots ...")
    _plot_metric_vs_noise(all_rows, sensor_sets, plots_dir)
    print(f"  Saved {plots_dir / 'metric_vs_noise.png'}")
    _plot_metric_vs_sensors(all_rows, noise_levels, plots_dir)
    print(f"  Saved {plots_dir / 'metric_vs_sensors.png'}")

    # ---- Final summary ----------------------------------------------------
    elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"Ablation complete: {n_conditions} conditions, {elapsed:.1f}s total")
    print(f"CSV: {csv_path}")
    print(f"Plots: {plots_dir}")
    print(f"Examples: {examples_dir}")

    # Best / worst by SSIM
    valid_rows = [r for r in all_rows if r.get("mean_SSIM") not in (None, "NaN")]
    if valid_rows:
        best = max(valid_rows, key=lambda r: float(r["mean_SSIM"]))
        worst = min(valid_rows, key=lambda r: float(r["mean_SSIM"]))
        print(
            f"\nBest  SSIM: {best['mean_SSIM']}  "
            f"(sensors={best['sensor_count']}, noise={best['noise_level']})"
        )
        print(
            f"Worst SSIM: {worst['mean_SSIM']}  "
            f"(sensors={worst['sensor_count']}, noise={worst['noise_level']})"
        )
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ablation & robustness experiment runner"
    )
    p.add_argument("--recon-path", required=True, help="Path to ReconSmall checkpoint")
    p.add_argument("--direct-path", default=None, help="Path to DirectCNN checkpoint (optional)")
    p.add_argument("--mode", choices=["raw", "to20"], default="to20")
    p.add_argument("--images", default="data/images")
    p.add_argument("--pressures", default="data/pressures/ABCpressure.xlsx")
    p.add_argument("--out-dir", default="outputs/ablation")
    p.add_argument("--sensor-sets", default="20,14,10",
                    help="Comma-separated sensor counts (default: 20,14,10)")
    p.add_argument("--noise-levels", default="0.0,0.005,0.01,0.02,0.05",
                    help="Comma-separated noise sigma values (default: 0.0,0.005,0.01,0.02,0.05)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mm-per-pixel", type=float, default=1.016)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=None,
                    help="Limit number of test samples (for quick debugging)")
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


if __name__ == "__main__":
    run_ablation(parse_args())
