"""extra_pca_sensor_study.py -- Standalone PCA-guided sensor study (extra experiment).

This script is intentionally separate from the paper-reproduction workflow.
It runs an additional experiment to test whether selecting 14 sensors from
high PCA-energy regions improves reconstruction versus selecting 14 sensors
from low PCA-energy regions.

Outputs are written to a dedicated folder (default: outputs/extra_pca_sensor_study):
  - selected_sensor_sets.json
  - sensor_scores.csv
  - condition_metrics.csv
  - summary.json
  - figs/pca_energy_map.png
  - figs/sensor_scores.png
  - examples/full20_recon_examples.png
  - examples/high14_recon_examples.png
  - examples/low14_recon_examples.png

Example:

    python code/extra_pca_sensor_study.py \
        --recon-path outputs/models/recon_best.pt \
        --mode to20 --keep-sensors 14 \
        --out-dir outputs/extra_pca_sensor_study
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
import sysconfig
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _load_stdlib_code_module() -> None:
    """Ensure stdlib `code` is present before importing torch.

    On Python 3.13, importing torch may transitively import `pdb`, which imports
    module name `code`. Because this project package is also named `code`, we
    temporarily preload the stdlib module to avoid shadowing.
    """
    stdlib_code = Path(sysconfig.get_paths()["stdlib"]) / "code.py"
    spec = importlib.util.spec_from_file_location("code", stdlib_code)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not resolve stdlib code.py module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module


_load_stdlib_code_module()

import torch
from torch.utils.data import DataLoader, Subset

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---- project imports ------------------------------------------------------
_project_root = str(Path(__file__).resolve().parent.parent)
_script_dir = str(Path(__file__).resolve().parent)

# When invoked as `python code/extra_pca_sensor_study.py`, ensure local package
# import resolves to workspace package, not stdlib `code`.
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if "code" in sys.modules:
    del sys.modules["code"]

from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.models import ReconSmall, get_model
from code.utils import load_checkpoint, pearson_corr, psnr, save_prediction_grid, ssim


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_mean(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.mean(values))


def _safe_std(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.std(values))


def _build_dataset(args: argparse.Namespace) -> FlowPressureDataset:
    try:
        return FlowPressureDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            mode=args.mode,
        )
    except ValueError:
        print("Row mismatch detected; using interpolated pressure alignment.")
        interp_ds = FlowPressureInterpolatedDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            output_sensor_mode=args.mode,
        )
        return FlowPressureDataset(
            images_dir=args.images,
            preloaded_pressures=interp_ds.pressures,
            preloaded_times=interp_ds.frame_times,
            pressure_file=args.pressures,
            mode=args.mode,
        )


def _make_fit_eval_indices(
    n_total: int,
    fit_fraction: float,
    eval_split: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if n_total < 4:
        raise ValueError("Need at least 4 samples for PCA fit + evaluation.")

    idx = np.arange(n_total)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_fit = int(round(fit_fraction * n_total))
    n_fit = max(2, min(n_fit, n_total - 1))
    fit_idx = idx[:n_fit]

    if eval_split == "holdout":
        eval_idx = idx[n_fit:]
        if len(eval_idx) == 0:
            eval_idx = idx.copy()
    else:
        eval_idx = idx.copy()

    return fit_idx, eval_idx


def _collect_images_for_pca(
    ds: FlowPressureDataset,
    indices: np.ndarray,
    max_samples: int | None,
) -> np.ndarray:
    if max_samples is not None and max_samples > 0:
        indices = indices[:max_samples]
    if len(indices) < 2:
        raise ValueError("Need at least 2 images to run PCA.")

    imgs: List[np.ndarray] = []
    for i in indices:
        _, img_t, _, _ = ds[int(i)]
        imgs.append(img_t.squeeze(0).numpy().astype(np.float64))
    return np.stack(imgs, axis=0)


def _compute_pca_energy_map(
    images: np.ndarray,
    variance_threshold: float,
    max_components: int | None,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    n, h, w = images.shape
    flat = images.reshape(n, h * w)
    flat = flat - flat.mean(axis=0, keepdims=True)

    # Full SVD is stable and avoids introducing extra dependencies.
    _, singular_values, vt = np.linalg.svd(flat, full_matrices=False)
    explained_var = (singular_values ** 2) / max(n - 1, 1)
    total_var = float(explained_var.sum())

    if total_var <= 0:
        raise ValueError("PCA variance is zero; images appear constant.")

    if max_components is not None:
        k = max(1, min(int(max_components), vt.shape[0]))
    else:
        csum = np.cumsum(explained_var) / total_var
        k = int(np.searchsorted(csum, variance_threshold, side="left") + 1)
        k = max(1, min(k, vt.shape[0]))

    comps = vt[:k].reshape(k, h, w)
    energy = np.sum(comps ** 2 * explained_var[:k, None, None], axis=0)
    return energy.astype(np.float32), explained_var.astype(np.float64), k, total_var


def _sensor_positions(
    h: int,
    w: int,
    x_min_frac: float,
    x_max_frac: float,
    y_top_frac: float,
    y_bottom_frac: float,
) -> List[Tuple[float, float]]:
    xs = np.linspace(x_min_frac * (w - 1), x_max_frac * (w - 1), 10)
    y_top = float(y_top_frac * (h - 1))
    y_bottom = float(y_bottom_frac * (h - 1))

    # Index mapping follows flatten order of (2, 10): top[0..9], bottom[10..19].
    pos: List[Tuple[float, float]] = []
    for x in xs:
        pos.append((float(x), y_top))
    for x in xs:
        pos.append((float(x), y_bottom))
    return pos


def _score_sensors(
    energy_map: np.ndarray,
    positions: Sequence[Tuple[float, float]],
    radius: int,
) -> np.ndarray:
    h, w = energy_map.shape
    r = max(0, int(radius))
    scores = np.zeros(len(positions), dtype=np.float64)

    for i, (x, y) in enumerate(positions):
        xi = int(round(x))
        yi = int(round(y))
        xi = max(0, min(xi, w - 1))
        yi = max(0, min(yi, h - 1))

        x0 = max(0, xi - r)
        x1 = min(w, xi + r + 1)
        y0 = max(0, yi - r)
        y1 = min(h, yi + r + 1)

        patch = energy_map[y0:y1, x0:x1]
        scores[i] = float(np.mean(patch)) if patch.size > 0 else float(energy_map[yi, xi])

    return scores


def _select_sensor_sets(scores: np.ndarray, keep: int) -> Tuple[List[int], List[int]]:
    n = int(scores.size)
    if keep <= 0 or keep > n:
        raise ValueError(f"keep must be in [1, {n}], got {keep}")

    order_desc = np.argsort(scores)[::-1]
    order_asc = np.argsort(scores)
    high = order_desc[:keep].astype(int).tolist()
    low = order_asc[:keep].astype(int).tolist()
    return high, low


def _apply_keep_indices(pressures: torch.Tensor, keep_indices: Sequence[int]) -> torch.Tensor:
    p = pressures.clone()
    flat = p.view(p.shape[0], -1)
    n_features = flat.shape[1]
    if n_features != 20:
        raise ValueError(
            f"Expected 20 pressure features in to20 mode; got {n_features}."
        )

    mask = torch.zeros(n_features, dtype=torch.bool, device=flat.device)
    mask[list(keep_indices)] = True
    flat[:, ~mask] = 0.0
    return flat.view_as(p)


@torch.no_grad()
def _evaluate_condition(
    model: ReconSmall,
    loader: DataLoader,
    device: torch.device,
    keep_indices: Sequence[int] | None,
    max_samples: int | None,
    example_path: Path,
) -> Dict[str, float]:
    all_ssim: List[float] = []
    all_psnr: List[float] = []
    all_corr: List[float] = []
    all_mse: List[float] = []

    ex_pred: List[torch.Tensor] = []
    ex_gt: List[torch.Tensor] = []

    n_processed = 0
    for batch in loader:
        pressures = batch[0].to(device).float()
        gt_imgs = batch[1].to(device).float()

        if max_samples is not None:
            remaining = max_samples - n_processed
            if remaining <= 0:
                break
            if pressures.shape[0] > remaining:
                pressures = pressures[:remaining]
                gt_imgs = gt_imgs[:remaining]

        if keep_indices is not None:
            pressures = _apply_keep_indices(pressures, keep_indices)

        pred_imgs = model(pressures).clamp(0.0, 1.0)
        mse_batch = torch.mean((pred_imgs - gt_imgs) ** 2, dim=(1, 2, 3))

        for i in range(pred_imgs.shape[0]):
            pred_i = pred_imgs[i : i + 1]
            gt_i = gt_imgs[i : i + 1]
            all_ssim.append(ssim(pred_i, gt_i))
            all_psnr.append(psnr(pred_i, gt_i))
            all_corr.append(pearson_corr(pred_i, gt_i))
            all_mse.append(float(mse_batch[i].item()))

        if len(ex_pred) < 5:
            need = 5 - len(ex_pred)
            ex_pred.append(pred_imgs[:need].cpu())
            ex_gt.append(gt_imgs[:need].cpu())

        n_processed += pred_imgs.shape[0]

    if ex_pred:
        example_path.parent.mkdir(parents=True, exist_ok=True)
        save_prediction_grid(
            pred=torch.cat(ex_pred, dim=0)[:5],
            gt=torch.cat(ex_gt, dim=0)[:5],
            out_path=example_path,
            nrow=5,
        )

    finite_psnr = [v for v in all_psnr if v != float("inf")]
    return {
        "n_samples": float(n_processed),
        "mean_MSE": _safe_mean(all_mse),
        "std_MSE": _safe_std(all_mse),
        "mean_SSIM": _safe_mean(all_ssim),
        "std_SSIM": _safe_std(all_ssim),
        "mean_PSNR": _safe_mean(finite_psnr),
        "std_PSNR": _safe_std(finite_psnr),
        "mean_CORR": _safe_mean(all_corr),
        "std_CORR": _safe_std(all_corr),
    }


def _plot_energy_map(
    energy_map: np.ndarray,
    positions: Sequence[Tuple[float, float]],
    high_idx: Sequence[int],
    low_idx: Sequence[int],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.2))
    im = ax.imshow(energy_map, cmap="magma", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="PCA energy")

    x_all = [p[0] for p in positions]
    y_all = [p[1] for p in positions]
    ax.scatter(x_all, y_all, s=32, c="white", edgecolors="black", linewidths=0.5, label="all sensors")

    hx = [positions[i][0] for i in high_idx]
    hy = [positions[i][1] for i in high_idx]
    lx = [positions[i][0] for i in low_idx]
    ly = [positions[i][1] for i in low_idx]

    ax.scatter(hx, hy, s=66, c="#ff5252", edgecolors="black", linewidths=0.6, label="high-14")
    ax.scatter(lx, ly, s=66, c="#3db7ff", edgecolors="black", linewidths=0.6, label="low-14")

    for i, (x, y) in enumerate(positions):
        ax.text(x + 0.7, y + 0.6, str(i), color="white", fontsize=7)

    ax.set_title("PCA energy map with sensor locations")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)


def _plot_scores(scores: np.ndarray, out_path: Path) -> None:
    idx = np.arange(scores.size)
    order = np.argsort(scores)[::-1]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))

    axes[0].bar(idx, scores, color="#4f81bd")
    axes[0].set_title("Sensor scores (PCA energy at sensor neighborhoods)")
    axes[0].set_xlabel("sensor index")
    axes[0].set_ylabel("score")

    axes[1].bar(np.arange(scores.size), scores[order], color="#f39c12")
    axes[1].set_title("Sensor scores sorted descending")
    axes[1].set_xlabel("rank")
    axes[1].set_ylabel("score")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)


def _write_sensor_scores_csv(
    out_path: Path,
    positions: Sequence[Tuple[float, float]],
    scores: np.ndarray,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sensor_index", "x", "y", "score"])
        writer.writeheader()
        for i, ((x, y), sc) in enumerate(zip(positions, scores)):
            writer.writerow(
                {
                    "sensor_index": i,
                    "x": f"{x:.4f}",
                    "y": f"{y:.4f}",
                    "score": f"{float(sc):.10f}",
                }
            )


def _write_condition_metrics_csv(out_path: Path, rows: List[Dict[str, str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "condition",
        "n_samples",
        "mean_MSE",
        "std_MSE",
        "mean_SSIM",
        "std_SSIM",
        "mean_PSNR",
        "std_PSNR",
        "mean_CORR",
        "std_CORR",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(args: argparse.Namespace) -> None:
    if args.mode != "to20":
        raise ValueError("This extra study requires mode='to20' (20 virtual sensors).")

    _set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    figs_dir = out_dir / "figs"
    examples_dir = out_dir / "examples"
    figs_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    ds = _build_dataset(args)
    fit_idx, eval_idx = _make_fit_eval_indices(
        n_total=len(ds),
        fit_fraction=args.pca_fit_fraction,
        eval_split=args.eval_split,
        seed=args.seed,
    )

    print(f"Dataset samples: total={len(ds)}, pca_fit={len(fit_idx)}, eval={len(eval_idx)}")

    print("Computing PCA energy map from fit split images...")
    pca_images = _collect_images_for_pca(ds, fit_idx, args.pca_max_samples)
    energy_map, explained_var, k_used, total_var = _compute_pca_energy_map(
        pca_images,
        variance_threshold=args.pca_variance_threshold,
        max_components=args.pca_components,
    )
    h, w = energy_map.shape
    explained_ratio = explained_var / total_var
    captured = float(explained_ratio[:k_used].sum())
    print(f"PCA components used: {k_used}, captured variance={captured:.4f}")

    positions = _sensor_positions(
        h=h,
        w=w,
        x_min_frac=args.x_min_frac,
        x_max_frac=args.x_max_frac,
        y_top_frac=args.y_top_frac,
        y_bottom_frac=args.y_bottom_frac,
    )
    scores = _score_sensors(energy_map, positions, args.window_radius)
    high14, low14 = _select_sensor_sets(scores, args.keep_sensors)
    overlap = sorted(set(high14).intersection(set(low14)))

    print(f"High-{args.keep_sensors} sensors: {high14}")
    print(f"Low-{args.keep_sensors} sensors:  {low14}")
    if overlap:
        print(f"Overlap ({len(overlap)} sensors): {overlap}")

    _plot_energy_map(
        energy_map=energy_map,
        positions=positions,
        high_idx=high14,
        low_idx=low14,
        out_path=figs_dir / "pca_energy_map.png",
    )
    _plot_scores(scores=scores, out_path=figs_dir / "sensor_scores.png")
    _write_sensor_scores_csv(
        out_path=out_dir / "sensor_scores.csv",
        positions=positions,
        scores=scores,
    )

    with open(out_dir / "selected_sensor_sets.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "keep_sensors": args.keep_sensors,
                "high_energy_indices": high14,
                "low_energy_indices": low14,
                "overlap_indices": overlap,
                "pca_components_used": k_used,
                "captured_variance": captured,
                "sensor_layout": {
                    "x_min_frac": args.x_min_frac,
                    "x_max_frac": args.x_max_frac,
                    "y_top_frac": args.y_top_frac,
                    "y_bottom_frac": args.y_bottom_frac,
                    "window_radius": args.window_radius,
                },
            },
            f,
            indent=2,
        )

    print(f"Loading reconstruction model: {args.recon_path}")
    recon_model: ReconSmall = get_model(mode=args.mode, direct=False)
    load_checkpoint(args.recon_path, recon_model, device=device)
    recon_model = recon_model.to(device).eval()

    eval_ds = Subset(ds, [int(i) for i in eval_idx.tolist()])
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    print("Evaluating conditions: full20 vs high14 vs low14...")
    cond_metrics = {
        "full20": _evaluate_condition(
            model=recon_model,
            loader=loader,
            device=device,
            keep_indices=None,
            max_samples=args.max_eval_samples,
            example_path=examples_dir / "full20_recon_examples.png",
        ),
        "high14": _evaluate_condition(
            model=recon_model,
            loader=loader,
            device=device,
            keep_indices=high14,
            max_samples=args.max_eval_samples,
            example_path=examples_dir / "high14_recon_examples.png",
        ),
        "low14": _evaluate_condition(
            model=recon_model,
            loader=loader,
            device=device,
            keep_indices=low14,
            max_samples=args.max_eval_samples,
            example_path=examples_dir / "low14_recon_examples.png",
        ),
    }

    metric_rows: List[Dict[str, str]] = []
    for cond, met in cond_metrics.items():
        row: Dict[str, str] = {"condition": cond}
        for key, val in met.items():
            if key == "n_samples":
                row[key] = str(int(round(val)))
            else:
                row[key] = "NaN" if math.isnan(val) else f"{val:.6f}"
        metric_rows.append(row)
        print(
            f"{cond:>6s} | SSIM={met['mean_SSIM']:.4f} "
            f"PSNR={met['mean_PSNR']:.2f} CORR={met['mean_CORR']:.4f}"
        )

    _write_condition_metrics_csv(out_dir / "condition_metrics.csv", metric_rows)

    summary = {
        "note": "Extra PCA-guided sensor experiment (not part of paper reproduction).",
        "config": {
            "recon_path": args.recon_path,
            "images": args.images,
            "pressures": args.pressures,
            "mode": args.mode,
            "device": args.device,
            "keep_sensors": args.keep_sensors,
            "pca_fit_fraction": args.pca_fit_fraction,
            "eval_split": args.eval_split,
            "pca_components": args.pca_components,
            "pca_variance_threshold": args.pca_variance_threshold,
            "window_radius": args.window_radius,
            "x_min_frac": args.x_min_frac,
            "x_max_frac": args.x_max_frac,
            "y_top_frac": args.y_top_frac,
            "y_bottom_frac": args.y_bottom_frac,
            "max_eval_samples": args.max_eval_samples,
            "pca_max_samples": args.pca_max_samples,
            "seed": args.seed,
        },
        "pca": {
            "components_used": k_used,
            "captured_variance": captured,
            "total_variance": total_var,
        },
        "selected_sets": {
            "high_energy_indices": high14,
            "low_energy_indices": low14,
            "overlap_indices": overlap,
        },
        "results": cond_metrics,
        "delta_high14_minus_low14": {
            "mean_SSIM": cond_metrics["high14"]["mean_SSIM"] - cond_metrics["low14"]["mean_SSIM"],
            "mean_PSNR": cond_metrics["high14"]["mean_PSNR"] - cond_metrics["low14"]["mean_PSNR"],
            "mean_CORR": cond_metrics["high14"]["mean_CORR"] - cond_metrics["low14"]["mean_CORR"],
            "mean_MSE": cond_metrics["high14"]["mean_MSE"] - cond_metrics["low14"]["mean_MSE"],
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved standalone experiment outputs:")
    print(f"  {out_dir / 'selected_sensor_sets.json'}")
    print(f"  {out_dir / 'sensor_scores.csv'}")
    print(f"  {out_dir / 'condition_metrics.csv'}")
    print(f"  {out_dir / 'summary.json'}")
    print(f"  {figs_dir / 'pca_energy_map.png'}")
    print(f"  {figs_dir / 'sensor_scores.png'}")
    print(f"  {examples_dir / 'full20_recon_examples.png'}")
    print(f"  {examples_dir / 'high14_recon_examples.png'}")
    print(f"  {examples_dir / 'low14_recon_examples.png'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone PCA-guided sensor study (extra experiment)",
    )
    p.add_argument("--recon-path", required=True, help="Path to ReconSmall checkpoint (.pt)")
    p.add_argument("--images", default="data/images")
    p.add_argument("--pressures", default="data/pressures/ABCpressure.xlsx")
    p.add_argument("--mode", choices=["raw", "to20"], default="to20")
    p.add_argument("--out-dir", default="outputs/extra_pca_sensor_study")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep-sensors", type=int, default=14)
    p.add_argument("--window-radius", type=int, default=2)

    p.add_argument("--x-min-frac", type=float, default=0.05)
    p.add_argument("--x-max-frac", type=float, default=0.95)
    p.add_argument("--y-top-frac", type=float, default=0.20)
    p.add_argument("--y-bottom-frac", type=float, default=0.80)

    p.add_argument("--pca-fit-fraction", type=float, default=0.70)
    p.add_argument("--eval-split", choices=["holdout", "all"], default="holdout")
    p.add_argument("--pca-components", type=int, default=None)
    p.add_argument("--pca-variance-threshold", type=float, default=0.95)
    p.add_argument(
        "--pca-max-samples",
        type=int,
        default=None,
        help="Optional cap on number of PCA-fit images (for quick runs)",
    )
    p.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional cap on evaluation samples (for quick runs)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = p.parse_args()

    if not (0.0 < args.pca_fit_fraction < 1.0):
        raise ValueError("--pca-fit-fraction must be in (0, 1)")
    if not (0.0 < args.pca_variance_threshold <= 1.0):
        raise ValueError("--pca-variance-threshold must be in (0, 1]")
    if not (0.0 <= args.x_min_frac < args.x_max_frac <= 1.0):
        raise ValueError("x fractions must satisfy 0 <= x-min < x-max <= 1")
    if not (0.0 <= args.y_top_frac <= 1.0 and 0.0 <= args.y_bottom_frac <= 1.0):
        raise ValueError("y fractions must be in [0, 1]")
    return args


if __name__ == "__main__":
    run(parse_args())
