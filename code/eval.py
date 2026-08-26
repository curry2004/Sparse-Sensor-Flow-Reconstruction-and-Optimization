"""eval.py — Evaluation scripts: compute metrics, generate comparison plots.

PHASE 5 — Evaluate reconstruction & detection models and produce paper-style plots.

Loads trained checkpoints, runs inference on the test split, computes
aggregated metrics (SSIM, PSNR, CORR, RMS, MAE), and saves:

  * ``recon_vs_gt.png``       — reconstruction vs GT example grid  (cf. Fig. 8)
  * ``error_heatmap.png``     — absolute-error heatmap              (cf. Fig. 9)
  * ``pixel_scatter.png``     — predicted vs GT pixel scatter       (cf. Fig. 10)
  * ``edge_comparison.png``   — leading-edge comparison over time   (cf. Fig. 12/14)
  * ``error_histogram.png``   — histogram of detection errors
  * ``results_summary.json``  — machine-readable metric summary
  * ``detection_errors.csv``  — per-sample detection errors
  * ``dataset_info.json``      — dataset counts and conversion factors

Usage::

    python code/eval.py \\
        --recon-path outputs/models/recon_best_loss.pt \\
        --direct-path outputs/models/direct_best.pt \\
        --images data/images \\
        --pressures data/pressures/ABCpressure.xlsx \\
        --mode raw --batch-size 8 --out outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

# ---- project imports ------------------------------------------------------
_project_root = str(Path(__file__).resolve().parent.parent)
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if "code" in sys.modules:
    del sys.modules["code"]

from code.models import get_model, ReconSmall, DirectCNN
from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.detect import detect_leading_edge, detect_leading_edge_batch
from code.utils import (
    psnr,
    ssim,
    pearson_corr,
    load_checkpoint,
)

# Matplotlib — use Agg backend so it works on headless machines
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _load_fullres_gray(path) -> "np.ndarray":
    """Load an image file as a float32 grayscale array normalised to [0, 1]."""
    from PIL import Image as _PIL
    img = _PIL.open(path).convert("L")  # greyscale
    return np.asarray(img, dtype=np.float32) / 255.0


def _enhance_recon_image(pil_img):
    """Enhance reconstructed image for readability (display only).

    Provide a mild improvement over the raw output without introducing
    noticeable artifacts or oversharpening.
    """
    from PIL import ImageOps, ImageEnhance

    # Stretch contrast to use the full dynamic range.
    enhanced = ImageOps.autocontrast(pil_img, cutoff=1)

    # Gentle gamma correction to make midtones more visible (e.g. 0.9).
    enhancer = ImageEnhance.Brightness(enhanced)
    enhanced = enhancer.enhance(1.0)

    return enhanced


def _roi_to_pixels(roi, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert ROI (normalized or pixel) to clamped pixel coordinates."""
    x0, x1, y0, y1 = [float(v) for v in roi]

    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
        # Normalized ROI in [0, 1].
        px0 = int(round(x0 * width))
        py0 = int(round(y0 * height))
        px1 = int(round(x1 * width))
        py1 = int(round(y1 * height))
    else:
        # Absolute pixel ROI.
        px0, py0, px1, py1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))

    px0 = max(0, min(px0, width - 1))
    py0 = max(0, min(py0, height - 1))
    px1 = max(px0 + 1, min(px1, width))
    py1 = max(py0 + 1, min(py1, height))
    return px0, py0, px1, py1


def _crop_array_by_roi(arr: np.ndarray, roi) -> np.ndarray:
    """Crop a 2-D image array by ROI if provided."""
    if roi is None:
        return arr
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = _roi_to_pixels(roi, w, h)
    return arr[y0:y1, x0:x1]


def plot_recon_vs_gt(
    pred_imgs: np.ndarray,
    gt_imgs: np.ndarray,
    out_path: Path,
    n: int = 6,
    image_paths: list | None = None,
    roi=None,
) -> None:
    """Save a grid of *n* reconstruction vs GT examples.

    If *image_paths* is supplied the original full-resolution images are used
    for the GT row, giving dataset-like quality. The recon row is upscaled to
    match with Lanczos.

    Parameters
    ----------
    pred_imgs, gt_imgs : (N, H, W) float32 [0,1]
    image_paths        : list of Path/str — original source files (optional)
    """
    from PIL import Image as _PIL

    n = min(n, len(pred_imgs))
    # We want a wide figure so each strip gets enough vertical pixels to be readable
    fig_w = max(14, 14 * n)
    fig_h = 4.5 * n          # generous height per row pair
    fig, axes = plt.subplots(2 * n, 1, figsize=(fig_w, fig_h))
    if 2 * n == 2:           # n==1 gives a plain ndarray, not a list
        axes = list(axes)

    for i in range(n):
        ax_gt   = axes[2 * i]
        ax_pred = axes[2 * i + 1]

        # --- GT: prefer original full-res file ----------------------------
        if image_paths is not None and i < len(image_paths):
            gt_arr = _load_fullres_gray(image_paths[i])
        else:
            gt_arr = gt_imgs[i]

        # --- Recon: scale model output to match GT display size -----------
        pred_u8 = (np.clip(pred_imgs[i], 0.0, 1.0) * 255).round().astype(np.uint8)
        pred_pil = _PIL.fromarray(pred_u8, mode="L")
        target_h, target_w = gt_arr.shape[:2]
        pred_pil = pred_pil.resize((target_w, target_h), resample=_PIL.Resampling.LANCZOS)
        pred_arr = np.asarray(pred_pil, dtype=np.float32) / 255.0

        gt_arr = _crop_array_by_roi(gt_arr, roi)
        pred_arr = _crop_array_by_roi(pred_arr, roi)

        ax_gt.imshow(gt_arr, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="none")
        ax_gt.set_title(f"Ground Truth {i}", fontsize=11, fontweight="bold", pad=4)
        ax_gt.axis("off")

        ax_pred.imshow(pred_arr, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="none")
        ax_pred.set_title(f"Reconstruction {i}", fontsize=11, fontweight="bold", pad=4, color="#c0392b")
        ax_pred.axis("off")

    fig.suptitle("Reconstruction vs Ground Truth", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_recon_vs_gt_enhanced(
    pred_imgs: np.ndarray,
    gt_imgs: np.ndarray,
    out_path: Path,
    n: int = 6,
    image_paths: list | None = None,
    roi=None,
) -> None:
    """Save a grid with enhanced recon row for better visual clarity."""
    from PIL import Image as _PIL

    n = min(n, len(pred_imgs))
    fig_w = max(14, 14 * n)
    fig_h = 4.5 * n
    fig, axes = plt.subplots(2 * n, 1, figsize=(fig_w, fig_h))
    if 2 * n == 2:
        axes = list(axes)

    for i in range(n):
        ax_gt = axes[2 * i]
        ax_pred = axes[2 * i + 1]

        if image_paths is not None and i < len(image_paths):
            gt_arr = _load_fullres_gray(image_paths[i])
        else:
            gt_arr = gt_imgs[i]

        pred_u8 = (np.clip(pred_imgs[i], 0.0, 1.0) * 255).round().astype(np.uint8)
        pred_pil = _PIL.fromarray(pred_u8, mode="L")
        target_h, target_w = gt_arr.shape[:2]
        pred_pil = pred_pil.resize((target_w, target_h), resample=_PIL.Resampling.LANCZOS)
        pred_pil = _enhance_recon_image(pred_pil)
        pred_arr = np.asarray(pred_pil, dtype=np.float32) / 255.0

        gt_arr = _crop_array_by_roi(gt_arr, roi)
        pred_arr = _crop_array_by_roi(pred_arr, roi)

        ax_gt.imshow(gt_arr, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="none")
        ax_gt.set_title(f"Ground Truth {i}", fontsize=11, fontweight="bold", pad=4)
        ax_gt.axis("off")

        ax_pred.imshow(pred_arr, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="none")
        ax_pred.set_title(f"Reconstruction {i} (Enhanced)", fontsize=11, fontweight="bold", pad=4, color="#c0392b")
        ax_pred.axis("off")

    fig.suptitle("Reconstruction vs Ground Truth (Enhanced Recon)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_single_recon_gt_images(
    pred_imgs: np.ndarray,
    out_dir: Path,
    idx: int = 0,
    image_paths: list | None = None,
    roi=None,
    suffix: str = "",
) -> None:
    """Save individual full-quality GT and Recon PNGs for the given sample index."""
    from PIL import Image as _PIL

    if len(pred_imgs) == 0:
        return

    idx = max(0, min(idx, len(pred_imgs) - 1))
    pred_u8 = (np.clip(pred_imgs[idx], 0.0, 1.0) * 255).round().astype(np.uint8)
    pred_pil = _PIL.fromarray(pred_u8, mode="L")

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- GT: use original full-res file when available --------------------
    if image_paths is not None and idx < len(image_paths):
        gt_original = _PIL.open(image_paths[idx]).convert("L")
        if roi is not None:
            x0, y0, x1, y1 = _roi_to_pixels(roi, gt_original.width, gt_original.height)
            gt_original = gt_original.crop((x0, y0, x1, y1))
        gt_original.save(out_dir / f"gt_{idx}{suffix}.png")
        # Upscale recon to match original resolution
        target_size = gt_original.size  # (W, H)
        pred_pil = pred_pil.resize(target_size, resample=_PIL.Resampling.LANCZOS)
    else:
        # Upscale by 8× so it's usable on screen
        w, h = pred_pil.size
        pred_pil = pred_pil.resize((w * 8, h * 8), resample=_PIL.Resampling.LANCZOS)

    if roi is not None and image_paths is None:
        pred_np = np.asarray(pred_pil, dtype=np.uint8)
        pred_np = _crop_array_by_roi(pred_np, roi)
        pred_pil = _PIL.fromarray(pred_np, mode="L")

    pred_pil.save(out_dir / f"recon_{idx}{suffix}.png")

    # Display-enhanced version for better visual clarity.
    recon_enhanced = _enhance_recon_image(pred_pil)
    recon_enhanced.save(out_dir / f"recon_{idx}{suffix}_enhanced.png")


def plot_error_heatmap(
    pred_imgs: np.ndarray,
    gt_imgs: np.ndarray,
    out_path: Path,
) -> None:
    """Save mean absolute-error heatmap across all test samples (cf. Fig. 9)."""
    abs_err = np.mean(np.abs(pred_imgs - gt_imgs), axis=0)  # (H, W)
    fig, ax = plt.subplots(figsize=(8, 2))
    im = ax.imshow(abs_err, cmap="hot", aspect="auto")
    ax.set_title("Mean Absolute Error Heatmap")
    ax.set_xlabel("Pixel x")
    ax.set_ylabel("Pixel y")
    fig.colorbar(im, ax=ax, label="MAE")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_cfd_style_with_axes(
    img: np.ndarray,
    out_path: Path,
    title: str = "",
    roi=None,
) -> None:
    """Plot an image reproducing the exact square-ish CFD plot formatting from the paper/dataset."""
    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # Based on 838x745 physical ratio
    x_span = 0.34
    y_span = 0.302
    if roi is not None:
        x0, x1, y0, y1 = [float(v) for v in roi]
        if max(abs(x0), abs(x1), abs(y0), abs(y1)) <= 1.5:
            x_span = 0.34 * max(1e-6, (x1 - x0))
            y_span = 0.302 * max(1e-6, (y1 - y0))

    # We display the image in that physical bounding box
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="auto", extent=(0, x_span, 0, y_span))

    # Copy exact CFD plot ticks and font weights
    ax.set_xlabel("X", fontsize=18, fontweight="bold")
    ax.set_ylabel("Y", fontsize=18, fontweight="bold")
    ax.set_xlim(0, x_span)
    y_top = y_span * 1.05
    ax.set_ylim(-0.01 * y_span, y_top)

    if x_span >= 0.3:
        ax.set_xticks([0, 0.1, 0.2, 0.3])
    else:
        ax.set_xticks(np.linspace(0, x_span, 5))

    # Use denser y ticks in cropped channel-view mode.
    if y_span <= 0.08:
        step = 0.01
        ax.set_yticks(np.arange(0.0, y_span + 1e-9, step))
    else:
        ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])

    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.tick_params(axis="both", which="both", direction="in", length=7, width=1.5)

    # Box borders to match CFD plot export
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    
    # Add top and right inward ticks like Tecplot
    ax.tick_params(top=True, right=True, direction="in")

    if title:
        ax.set_title(title, fontsize=16, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=250)
    plt.close(fig)


def plot_pixel_scatter(
    pred_px: np.ndarray,
    gt_px: np.ndarray,
    out_path: Path,
    label: str = "indirect",
) -> None:
    """Scatter plot: predicted vs GT pixel position (cf. Fig. 10)."""
    corr = np.corrcoef(pred_px, gt_px)[0, 1] if len(pred_px) > 1 else 0.0
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(gt_px, pred_px, s=8, alpha=0.6, label=f"{label} (r={corr:.3f})")
    lims = [
        min(gt_px.min(), pred_px.min()) - 5,
        max(gt_px.max(), pred_px.max()) + 5,
    ]
    ax.plot(lims, lims, "k--", lw=0.8, label="ideal")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("GT pixel")
    ax.set_ylabel("Predicted pixel")
    ax.set_title(f"Leading-Edge Scatter ({label})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_edge_comparison(
    gt_px: np.ndarray,
    indirect_px: Optional[np.ndarray],
    direct_px: Optional[np.ndarray],
    times: Optional[np.ndarray],
    out_path: Path,
) -> None:
    """Line plot comparing leading-edge position over samples/time (cf. Fig. 12/14)."""
    x_axis = times if times is not None else np.arange(len(gt_px))
    x_label = "Time (ms)" if times is not None else "Sample index"

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_axis, gt_px, "k-", lw=1, label="GT")
    if indirect_px is not None:
        ax.plot(x_axis, indirect_px, "b--", lw=0.8, alpha=0.7, label="Indirect (recon+detect)")
    if direct_px is not None:
        ax.plot(x_axis, direct_px, "r:", lw=0.8, alpha=0.7, label="Direct CNN")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Leading-edge pixel x")
    ax.set_title("Leading-Edge Position Comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_error_histogram(
    errors_px: np.ndarray,
    mm_per_pixel: float,
    out_path: Path,
    label: str = "",
) -> None:
    """Histogram of detection errors in pixels and mm."""
    errors_mm = errors_px * mm_per_pixel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.hist(errors_px, bins=30, edgecolor="k", alpha=0.7)
    ax1.set_xlabel("Error (pixels)")
    ax1.set_ylabel("Count")
    ax1.set_title(f"Detection Error — pixels {label}")
    ax2.hist(errors_mm, bins=30, edgecolor="k", alpha=0.7, color="orange")
    ax2.set_xlabel("Error (mm)")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Detection Error — mm {label}")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------

def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2)))


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    out_dir = Path(args.out)
    figs_dir = out_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    mm_per_pixel: float = args.mm_per_pixel
    crop_roi = tuple(args.crop_roi) if args.crop_roi is not None else None
    if args.use_reference_crop and crop_roi is None:
        crop_roi = (0.0, 1.0, 0.73, 0.93)
    if crop_roi is not None:
        print(f"Using image crop ROI [x0, x1, y0, y1] = {crop_roi}")

    # ---- Dataset ----------------------------------------------------------
    print("Loading dataset …")
    try:
        ds = FlowPressureDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            mode=args.mode,
            mm_per_pixel=mm_per_pixel,
            crop_roi=crop_roi,
        )
    except ValueError:
        print("Row mismatch — using interpolated dataset …")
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
            crop_roi=crop_roi,
        )

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    has_labels = ds.labels is not None

    # ---- Load models ------------------------------------------------------
    recon_model: Optional[ReconSmall] = None
    direct_model: Optional[DirectCNN] = None

    if args.recon_path:
        print(f"Loading recon model from {args.recon_path}")
        recon_model = get_model(mode=args.mode, direct=False)
        load_checkpoint(args.recon_path, recon_model, device=device)
        recon_model = recon_model.to(device).eval()

    if args.direct_path:
        print(f"Loading direct model from {args.direct_path}")
        direct_model = get_model(mode=args.mode, direct=True)
        load_checkpoint(args.direct_path, direct_model, device=device)
        direct_model = direct_model.to(device).eval()

    if recon_model is None and direct_model is None:
        print("ERROR: provide at least --recon-path or --direct-path")
        return

    # ---- Inference --------------------------------------------------------
    all_pred_imgs: list[np.ndarray] = []
    all_gt_imgs: list[np.ndarray] = []
    all_ssim: list[float] = []
    all_psnr: list[float] = []
    all_corr: list[float] = []
    all_mse: list[float] = []
    all_indirect_px: list[int] = []
    all_direct_px: list[float] = []
    all_gt_px: list[float] = []
    all_times: list[float] = []
    processed = 0
    max_samples = args.max_samples if args.max_samples and args.max_samples > 0 else None

    print(f"Running inference on {len(ds)} samples …")
    for batch in loader:
        if max_samples is not None and processed >= max_samples:
            break

        pressures = batch[0].to(device).float()
        gt_imgs = batch[1].to(device).float()
        labels = batch[2]      # may be None
        times = batch[3]       # may be None

        b = pressures.size(0)
        if max_samples is not None:
            remaining = max_samples - processed
            if remaining <= 0:
                break
            if b > remaining:
                pressures = pressures[:remaining]
                gt_imgs = gt_imgs[:remaining]
                if labels is not None:
                    labels = labels[:remaining]
                if times is not None:
                    times = times[:remaining]
                b = remaining

        # ---- Reconstruction metrics & indirect detection ------------------
        if recon_model is not None:
            pred_imgs = recon_model(pressures).clamp(0, 1)

            for i in range(b):
                p = pred_imgs[i:i+1]
                g = gt_imgs[i:i+1]
                all_ssim.append(ssim(p, g))
                all_psnr.append(psnr(p, g))
                all_corr.append(pearson_corr(p, g))
                all_mse.append(torch.nn.functional.mse_loss(p, g).item())

            # Store images for plotting
            all_pred_imgs.append(pred_imgs[:, 0].cpu().numpy())  # (b, H, W)
            all_gt_imgs.append(gt_imgs[:, 0].cpu().numpy())

            # Indirect detection on reconstructed images
            edges = detect_leading_edge_batch(pred_imgs, method=args.detect_method)
            all_indirect_px.extend(edges)

        else:
            all_gt_imgs.append(gt_imgs[:, 0].cpu().numpy())

        # ---- Direct prediction --------------------------------------------
        if direct_model is not None:
            pred_px = direct_model(pressures).cpu().numpy()
            all_direct_px.extend(pred_px.tolist())

        # ---- Ground-truth labels ------------------------------------------
        if labels is not None:
            for lbl in labels:
                all_gt_px.append(float(lbl))

        if times is not None:
            for t in times:
                all_times.append(float(t))

        processed += b

    # ---- Aggregate --------------------------------------------------------
    results: dict = {}

    if recon_model is not None and len(all_ssim) > 0:
        results["recon"] = {
            "n_samples": len(all_ssim),
            "avg_MSE": float(np.mean(all_mse)),
            "avg_SSIM": float(np.mean(all_ssim)),
            "avg_PSNR_dB": float(np.mean([v for v in all_psnr if v != float("inf")])),
            "avg_CORR": float(np.mean(all_corr)),
        }
        print("\n===  Reconstruction Metrics  ===")
        for k, v in results["recon"].items():
            print(f"  {k:>15s}: {v:.4f}" if isinstance(v, float) else f"  {k:>15s}: {v}")

    gt_px = np.array(all_gt_px) if all_gt_px else None
    indirect_px = np.array(all_indirect_px, dtype=np.float64) if all_indirect_px else None
    direct_px = np.array(all_direct_px, dtype=np.float64) if all_direct_px else None
    times_arr = np.array(all_times) if all_times else None

    # Filter NaNs from gt_px for metric calculation
    valid_gt = gt_px is not None and not np.all(np.isnan(gt_px))

    if valid_gt and indirect_px is not None:
        mask = ~np.isnan(gt_px[:len(indirect_px)])
        gt_valid = gt_px[:len(indirect_px)][mask]
        ind_valid = indirect_px[mask]
        err_ind = ind_valid - gt_valid
        results["indirect_detection"] = {
            "n_valid": int(mask.sum()),
            "RMS_px": _rms(err_ind),
            "RMS_mm": _rms(err_ind) * mm_per_pixel,
            "MAE_px": float(np.mean(np.abs(err_ind))),
        }
        print("\n===  Indirect Detection (recon + detect)  ===")
        for k, v in results["indirect_detection"].items():
            print(f"  {k:>12s}: {v:.3f}" if isinstance(v, float) else f"  {k:>12s}: {v}")

    if valid_gt and direct_px is not None:
        mask = ~np.isnan(gt_px[:len(direct_px)])
        gt_valid = gt_px[:len(direct_px)][mask]
        dir_valid = direct_px[mask]
        err_dir = dir_valid - gt_valid
        results["direct_detection"] = {
            "n_valid": int(mask.sum()),
            "RMS_px": _rms(err_dir),
            "RMS_mm": _rms(err_dir) * mm_per_pixel,
            "MAE_px": float(np.mean(np.abs(err_dir))),
        }
        print("\n===  Direct Detection (DirectCNN)  ===")
        for k, v in results["direct_detection"].items():
            print(f"  {k:>12s}: {v:.3f}" if isinstance(v, float) else f"  {k:>12s}: {v}")

    # If GT labels are unavailable, still report predicted xSTLE statistics.
    if (not valid_gt) and indirect_px is not None and len(indirect_px) > 0:
        results["indirect_detection_unlabeled"] = {
            "n_samples": int(len(indirect_px)),
            "mean_xSTLE_px": float(np.mean(indirect_px)),
            "std_xSTLE_px": float(np.std(indirect_px)),
            "min_xSTLE_px": float(np.min(indirect_px)),
            "max_xSTLE_px": float(np.max(indirect_px)),
            "mean_xSTLE_mm": float(np.mean(indirect_px) * mm_per_pixel),
            "std_xSTLE_mm": float(np.std(indirect_px) * mm_per_pixel),
        }
        print("\n===  Indirect Detection (unlabeled run)  ===")
        print("  Ground-truth xSTLE labels not found; reporting predicted xSTLE statistics.")
        for k, v in results["indirect_detection_unlabeled"].items():
            print(f"  {k:>16s}: {v:.3f}" if isinstance(v, float) else f"  {k:>16s}: {v}")

    # ---- Plots ------------------------------------------------------------
    print("\nGenerating plots …")

    pred_imgs_all = np.concatenate(all_pred_imgs) if all_pred_imgs else None
    gt_imgs_all = np.concatenate(all_gt_imgs)

    # 1. Recon vs GT grid
    img_paths = ds.image_paths if hasattr(ds, "image_paths") and ds.image_paths else None
    display_roi = args.roi if args.roi is not None else crop_roi
    if pred_imgs_all is not None:
        plot_recon_vs_gt(
            pred_imgs_all,
            gt_imgs_all,
            figs_dir / "recon_vs_gt.png",
            n=args.n_recon_examples,
            image_paths=img_paths,
            roi=display_roi,
        )
        plot_recon_vs_gt_enhanced(
            pred_imgs_all,
            gt_imgs_all,
            figs_dir / "recon_vs_gt_enhanced.png",
            n=args.n_recon_examples,
            image_paths=img_paths,
            roi=display_roi,
        )
        print(f"  Saved {figs_dir / 'recon_vs_gt.png'}")
        print(f"  Saved {figs_dir / 'recon_vs_gt_enhanced.png'}")
        single_suffix = "_roi" if display_roi is not None else ""
        save_single_recon_gt_images(
            pred_imgs_all,
            figs_dir,
            idx=0,
            image_paths=img_paths,
            roi=display_roi,
            suffix=single_suffix,
        )
        
        # Render a publication-style figure with axes as in the reference CFD image
        recon_to_plot = plt.imread(str(figs_dir / f"recon_0{single_suffix}_enhanced.png"))
        plot_cfd_style_with_axes(
            recon_to_plot,
            figs_dir / f"recon_0{single_suffix}_axes.png",
            title="Reconstruction" if display_roi is None else "Reconstruction (ROI)",
            roi=display_roi,
        )
        print(f"  Saved {figs_dir / f'recon_0{single_suffix}_axes.png'}")

        if display_roi is None:
            print(f"  Saved {figs_dir / 'gt_0.png'}")
            print(f"  Saved {figs_dir / 'recon_0.png'}")
            print(f"  Saved {figs_dir / 'recon_0_enhanced.png'}")
        else:
            print(f"  Saved {figs_dir / 'gt_0_roi.png'}")
            print(f"  Saved {figs_dir / 'recon_0_roi.png'}")
            print(f"  Saved {figs_dir / 'recon_0_roi_enhanced.png'}")

    # 2. Error heatmap
    if pred_imgs_all is not None and len(pred_imgs_all) == len(gt_imgs_all):
        plot_error_heatmap(pred_imgs_all, gt_imgs_all, figs_dir / "error_heatmap.png")
        print(f"  Saved {figs_dir / 'error_heatmap.png'}")

    # 3. Pixel scatter (indirect)
    if valid_gt and indirect_px is not None:
        mask = ~np.isnan(gt_px[:len(indirect_px)])
        plot_pixel_scatter(
            indirect_px[mask], gt_px[:len(indirect_px)][mask],
            figs_dir / "pixel_scatter_indirect.png", label="indirect",
        )
        print(f"  Saved {figs_dir / 'pixel_scatter_indirect.png'}")

    # 4. Pixel scatter (direct)
    if valid_gt and direct_px is not None:
        mask = ~np.isnan(gt_px[:len(direct_px)])
        plot_pixel_scatter(
            direct_px[mask], gt_px[:len(direct_px)][mask],
            figs_dir / "pixel_scatter_direct.png", label="direct",
        )
        print(f"  Saved {figs_dir / 'pixel_scatter_direct.png'}")

    # 5. Edge comparison
    if valid_gt:
        gt_clean = gt_px.copy()
        ind_clean = indirect_px[:len(gt_clean)] if indirect_px is not None else None
        dir_clean = direct_px[:len(gt_clean)] if direct_px is not None else None
        t_clean = times_arr[:len(gt_clean)] if times_arr is not None and len(times_arr) >= len(gt_clean) else None
        plot_edge_comparison(gt_clean, ind_clean, dir_clean, t_clean, figs_dir / "edge_comparison.png")
        print(f"  Saved {figs_dir / 'edge_comparison.png'}")

    # 6. Error histograms
    if valid_gt and indirect_px is not None:
        mask = ~np.isnan(gt_px[:len(indirect_px)])
        err = indirect_px[mask] - gt_px[:len(indirect_px)][mask]
        plot_error_histogram(err, mm_per_pixel, figs_dir / "error_histogram_indirect.png", label="(indirect)")
        print(f"  Saved {figs_dir / 'error_histogram_indirect.png'}")

    if valid_gt and direct_px is not None:
        mask = ~np.isnan(gt_px[:len(direct_px)])
        err = direct_px[mask] - gt_px[:len(direct_px)][mask]
        plot_error_histogram(err, mm_per_pixel, figs_dir / "error_histogram_direct.png", label="(direct)")
        print(f"  Saved {figs_dir / 'error_histogram_direct.png'}")

    # ---- Save per-sample detection errors CSV -----------------------------
    det_csv_path = out_dir / "detection_errors.csv"
    det_rows: list[dict] = []
    n_max = max(len(all_gt_px), len(all_indirect_px), len(all_direct_px), 1)
    for i in range(n_max):
        row: dict = {"sample_idx": i}
        if i < len(all_gt_px):
            row["gt_px"] = all_gt_px[i]
        if i < len(all_indirect_px):
            row["indirect_px"] = all_indirect_px[i]
            row["indirect_mm"] = all_indirect_px[i] * mm_per_pixel
            if i < len(all_gt_px) and not math.isnan(all_gt_px[i]):
                row["indirect_err_px"] = all_indirect_px[i] - all_gt_px[i]
                row["indirect_err_mm"] = (all_indirect_px[i] - all_gt_px[i]) * mm_per_pixel
        if i < len(all_direct_px):
            row["direct_px"] = all_direct_px[i]
            if i < len(all_gt_px) and not math.isnan(all_gt_px[i]):
                row["direct_err_px"] = all_direct_px[i] - all_gt_px[i]
                row["direct_err_mm"] = (all_direct_px[i] - all_gt_px[i]) * mm_per_pixel
        if i < len(all_times):
            row["time_ms"] = all_times[i]
        if i < len(all_ssim):
            row["ssim"] = all_ssim[i]
        if i < len(all_psnr):
            row["psnr"] = all_psnr[i]
        det_rows.append(row)

    if det_rows:
        cols = list(det_rows[0].keys())
        # Gather all keys across all rows
        for r in det_rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)
        with open(det_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(det_rows)
        print(f"\nPer-sample errors saved to {det_csv_path}")

    # ---- Save dataset_info.json -------------------------------------------
    dataset_info = {
        "n_images": len(ds),
        "mode": args.mode,
        "mm_per_pixel": mm_per_pixel,
        "has_labels": has_labels,
        "images_dir": str(Path(args.images).resolve()),
        "pressure_file": str(Path(args.pressures).resolve()) if args.pressures else None,
    }
    info_path = out_dir / "dataset_info.json"
    with open(info_path, "w") as f:
        json.dump(dataset_info, f, indent=2)
    print(f"Dataset info saved to {info_path}")

    # ---- Save summary JSON ------------------------------------------------
    summary_path = out_dir / "results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {summary_path}")
    print("\n=== Evaluation complete ===")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate reconstruction & detection models")
    p.add_argument("--recon-path", default=None, help="Path to ReconSmall checkpoint (.pt)")
    p.add_argument("--direct-path", default=None, help="Path to DirectCNN checkpoint (.pt)")
    p.add_argument("--images", default="data/images")
    p.add_argument("--pressures", default="data/pressures/ABCpressure.xlsx")
    p.add_argument(
        "--crop-roi",
        type=float,
        nargs=4,
        default=None,
        metavar=("X0", "X1", "Y0", "Y1"),
        help="Crop all images using ROI [x0, x1, y0, y1] (normalized [0,1] or pixels)",
    )
    p.add_argument(
        "--use-reference-crop",
        action="store_true",
        help="Use a fixed thin-channel crop similar to the reference figure",
    )
    p.add_argument("--mode", choices=["raw", "to20"], default="raw")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="outputs", help="Output directory for plots and summary")
    p.add_argument(
        "--n-recon-examples",
        type=int,
        default=6,
        help="Number of reconstruction-vs-GT samples to plot in recon_vs_gt.png",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N samples (useful for quick one-sample comparison)",
    )
    p.add_argument(
        "--roi",
        type=float,
        nargs=4,
        default=None,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Crop ROI for saved comparison images; use normalized [0,1] or absolute pixels",
    )
    p.add_argument("--mm-per-pixel", type=float, default=1.016)
    p.add_argument(
        "--detect-method", choices=["gradient", "threshold", "paper"], default="paper",
        help="Detection method for indirect leading-edge estimation",
    )
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
