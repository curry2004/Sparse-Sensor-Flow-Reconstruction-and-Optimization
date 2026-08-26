"""utils.py - Shared helpers: metrics, visualisation, checkpointing.

Provides:
  - ``psnr(pred, gt)``       - Peak Signal-to-Noise Ratio (dB)
  - ``ssim(pred, gt)``       - Structural Similarity Index
  - ``pearson_corr(pred, gt)``- Pearson correlation (flattened tensors)
  - ``save_checkpoint`` / ``load_checkpoint``
  - ``save_prediction_grid``  - side-by-side pred vs GT image grid
  - ``setup_seed``            - reproducibility helper
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from pytorch_msssim import ssim as _msssim


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def setup_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def psnr(pred: torch.Tensor, gt: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute PSNR in dB between *pred* and *gt* (same shape, values in [0, data_range]).

    Parameters
    ----------
    pred, gt : Tensor
        Arbitrary shape (must match).
    data_range : float
        Dynamic range of the signal (default 1.0 for [0,1] images).

    Returns
    -------
    float - PSNR in dB.  Returns ``inf`` when MSE == 0.
    """
    mse = torch.mean((pred - gt) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(data_range ** 2 / mse)


def ssim(
    pred: torch.Tensor,
    gt: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute mean SSIM between *pred* and *gt* using ``pytorch_msssim``.

    Both tensors should be ``(B, C, H, W)`` with values in ``[0, data_range]``.
    """
    # Ensure 4-D
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        gt = gt.unsqueeze(0)
    val = _msssim(pred, gt, data_range=data_range, size_average=True)
    return val.item()


def pearson_corr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Compute Pearson correlation between flattened *pred* and *gt*."""
    p = pred.detach().flatten().float()
    g = gt.detach().flatten().float()
    p = p - p.mean()
    g = g - g.mean()
    denom = p.norm() * g.norm()
    if denom == 0:
        return 0.0
    return (torch.dot(p, g) / denom).item()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model + optimizer state and epoch number."""
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str | torch.device = "cpu",
) -> int:
    """Load checkpoint into *model* (and optionally *optimizer*). Returns the saved epoch."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("epoch", 0)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_prediction_grid(
    pred: torch.Tensor,
    gt: torch.Tensor,
    out_path: str | Path,
    nrow: int = 5,
) -> None:
    """Save a side-by-side grid of *pred* vs *gt* images as a PNG.

    Each row shows ``[pred_i, gt_i]`` pairs. Both tensors should be
    ``(B, 1, H, W)`` or ``(B, C, H, W)``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(pred.size(0), nrow)
    
    fig, axes = plt.subplots(2, n, figsize=(n * 3, 4))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        orig_np = gt[i].squeeze(0).numpy()
        recon_np = pred[i].squeeze(0).numpy()

        # Handle multichannel
        if orig_np.ndim == 3 and orig_np.shape[0] == 3:
            orig_np = np.transpose(orig_np, (1, 2, 0))
            recon_np = np.transpose(recon_np, (1, 2, 0))

        axes[0, i].imshow(orig_np, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"Original #{i+1}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(recon_np, cmap="gray", vmin=0, vmax=1)
        
        # Compute individual metrics carefully
        p_tensor = pred[i].unsqueeze(0).clamp(0, 1)
        g_tensor = gt[i].unsqueeze(0).clamp(0, 1)
        s = ssim(p_tensor, g_tensor)
        
        axes[1, i].set_title(f"Recon (SSIM={s:.3f})", fontsize=9)
        axes[1, i].axis("off")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CSV logger
# ---------------------------------------------------------------------------

class CSVLogger:
    """Append-mode CSV logger for training metrics."""

    def __init__(self, path: str | Path, fieldnames: list[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        # Write header if file doesn't exist
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        """Append a single row."""
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== utils.py self-test ===\n")

    a = torch.rand(2, 1, 35, 300)
    b = torch.rand(2, 1, 35, 300)

    print(f"PSNR:    {psnr(a, b):.2f} dB")
    print(f"SSIM:    {ssim(a, b):.4f}")
    print(f"Pearson: {pearson_corr(a, b):.4f}")

    # Identity check
    print(f"PSNR(x,x):    {psnr(a, a)}")
    print(f"SSIM(x,x):    {ssim(a, a):.4f}")
    print(f"Pearson(x,x): {pearson_corr(a, a):.4f}")

    print("\n=== all utils OK ===")
