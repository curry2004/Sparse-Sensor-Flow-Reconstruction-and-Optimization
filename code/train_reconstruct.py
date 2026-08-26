"""train_reconstruct.py - Training loop for pressure-to-image reconstruction.

PHASE 4A - Train ``ReconSmall`` to map per-frame pressures -> flowfield images.

Features:
  - Full CLI with argparse
  - Train / val split (70/30)
  - MSE loss + SSIM / PSNR / Pearson CORR validation metrics
  - ReduceLROnPlateau scheduler
  - Checkpoint saving & resume
  - Example pred-vs-GT grids saved every N epochs
  - CSV training log

Example::

    python code/train_reconstruct.py \\
        --images data/images \\
        --pressures data/pressures/ABCpressure.xlsx \\
        --mode raw --batch-size 8 --epochs 50
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import sysconfig
from pathlib import Path


def _load_stdlib_code_module() -> None:
    """Preload stdlib `code` to avoid project-package shadowing during torch import."""
    stdlib_code = Path(sysconfig.get_paths()["stdlib"]) / "code.py"
    spec = importlib.util.spec_from_file_location("code", stdlib_code)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not resolve stdlib code.py module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module


_load_stdlib_code_module()

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from pytorch_msssim import ssim as msssim

# ---- project imports (add project root to path so `code.` works) ----------
_project_root = str(Path(__file__).resolve().parent.parent)
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if "code" in sys.modules:
    del sys.modules["code"]

from code.models import get_model
from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.utils import (
    setup_seed,
    psnr,
    ssim,
    pearson_corr,
    save_checkpoint,
    load_checkpoint,
    save_prediction_grid,
    CSVLogger,
)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge-aware L1 loss on image gradients (x and y finite differences)."""
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)


class CompositeReconLoss(torch.nn.Module):
    """MSE + SSIM + gradient loss to reduce blurry reconstructions."""

    def __init__(self, w_mse: float = 1.0, w_ssim: float = 0.2, w_grad: float = 0.5) -> None:
        super().__init__()
        self.w_mse = float(w_mse)
        self.w_ssim = float(w_ssim)
        self.w_grad = float(w_grad)

        if self.w_mse < 0 or self.w_ssim < 0 or self.w_grad < 0:
            raise ValueError("Loss weights must be non-negative")
        if self.w_mse + self.w_ssim + self.w_grad <= 0:
            raise ValueError("At least one loss weight must be > 0")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse_term = F.mse_loss(pred, target) if self.w_mse > 0 else pred.new_tensor(0.0)

        # SSIM expects a finite value range. Clamp only for this term.
        if self.w_ssim > 0:
            pred_c = pred.clamp(0.0, 1.0)
            tgt_c = target.clamp(0.0, 1.0)
            ssim_term = 1.0 - msssim(pred_c, tgt_c, data_range=1.0, size_average=True)
        else:
            ssim_term = pred.new_tensor(0.0)

        grad_term = _gradient_loss(pred, target) if self.w_grad > 0 else pred.new_tensor(0.0)

        return self.w_mse * mse_term + self.w_ssim * ssim_term + self.w_grad * grad_term

def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch; return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        pressures, imgs = batch[0].to(device).float(), batch[1].to(device).float()
        optimizer.zero_grad()
        pred = model(pressures)
        loss = criterion(pred, imgs)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> dict:
    """Run validation; return dict with avg_loss, ssim, psnr, corr."""
    model.eval()
    total_loss = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_corr = 0.0
    n_batches = 0

    for batch in loader:
        pressures, imgs = batch[0].to(device).float(), batch[1].to(device).float()
        pred = model(pressures)
        loss = criterion(pred, imgs)
        total_loss += loss.item()
        # Clamp predictions for metric computation
        pred_c = pred.clamp(0, 1)
        total_ssim += ssim(pred_c, imgs)
        total_psnr += psnr(pred_c, imgs)
        total_corr += pearson_corr(pred_c, imgs)
        n_batches += 1

    n = max(n_batches, 1)
    return {
        "avg_loss": total_loss / n,
        "ssim": total_ssim / n,
        "psnr": total_psnr / n,
        "corr": total_corr / n,
    }


def save_prediction_examples(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_path: str | Path,
) -> None:
    """Save a grid of the first batch's predictions vs ground truth."""
    model.eval()
    batch = next(iter(loader))
    pressures, imgs = batch[0].to(device).float(), batch[1].to(device).float()
    with torch.no_grad():
        pred = model(pressures).clamp(0, 1)
    save_prediction_grid(pred.cpu(), imgs.cpu(), out_path)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    setup_seed(42)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    # ---- Dataset ----------------------------------------------------------
    print("Loading dataset ...")
    crop_roi = tuple(args.crop_roi) if args.crop_roi is not None else None
    if args.use_reference_crop and crop_roi is None:
        # Matches the thin channel strip style requested by the user.
        crop_roi = (0.0, 1.0, 0.73, 0.93)
    if crop_roi is not None:
        print(f"Using image crop ROI [x0, x1, y0, y1] = {crop_roi}")

    try:
        ds = FlowPressureDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            mode=args.mode,
            crop_roi=crop_roi,
        )
    except ValueError:
        # Row mismatch - fall back to interpolated dataset
        print("Row mismatch detected. Using FlowPressureInterpolatedDataset ...")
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
            crop_roi=crop_roi,
        )

    # ---- Train / val / test split ------------------------------------------------
    n_total = len(ds)
    if n_total == 201:
        n_train, n_val, n_test = 140, 31, 30
        train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test])
        print(f"Split: {n_train} train / {n_val} val / {n_test} test")
    else:
        n_train = int(0.7 * n_total)
        n_val = n_total - n_train
        train_ds, val_ds = random_split(ds, [n_train, n_val])
        test_ds = None
        print(f"Split: {n_train} train / {n_val} val")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True,
        )

    # ---- Model / optimiser ------------------------------------------------
    model = get_model(mode=args.mode, direct=False).to(device)
    criterion = CompositeReconLoss(
        w_mse=args.w_mse,
        w_ssim=args.w_ssim,
        w_grad=args.w_grad,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5,
    )

    start_epoch = 0
    best_val_loss = float("inf")
    best_ssim = -1.0

    # ---- Resume -----------------------------------------------------------
    if args.resume:
        print(f"Resuming from {args.resume}")
        start_epoch = load_checkpoint(args.resume, model, optimizer, device) + 1

    # ---- CSV logger -------------------------------------------------------
    log_fields = ["epoch", "train_loss", "val_loss", "ssim", "psnr", "corr", "lr"]
    logger = CSVLogger(out_dir / "logs" / "recon_training_log.csv", log_fields)

    # ---- Training loop ----------------------------------------------------
    print(f"Training ReconSmall (mode={args.mode}) for {args.epochs} epochs on {device}")
    print(
        "Loss weights: "
        f"MSE={args.w_mse:.3f}, "
        f"SSIM={args.w_ssim:.3f} (using 1-SSIM), "
        f"GRAD={args.w_grad:.3f}"
    )
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        metrics = eval_epoch(model, val_loader, criterion, device)
        val_loss = metrics["avg_loss"]
        cur_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        # Log
        logger.log({
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "ssim": f"{metrics['ssim']:.4f}",
            "psnr": f"{metrics['psnr']:.2f}",
            "corr": f"{metrics['corr']:.4f}",
            "lr": f"{cur_lr:.2e}",
        })

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  "
            f"SSIM={metrics['ssim']:.4f}  PSNR={metrics['psnr']:.2f}  "
            f"CORR={metrics['corr']:.4f}  lr={cur_lr:.2e}"
        )

        # Best-loss checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                out_dir / "models" / "recon_best_loss.pt",
                model, optimizer, epoch,
                extra={"val_loss": val_loss},
            )
            # Also save a convenient alias
            save_checkpoint(
                out_dir / "models" / "recon_best.pt",
                model, optimizer, epoch,
                extra={"val_loss": val_loss},
            )

        # Best-SSIM checkpoint
        if metrics["ssim"] > best_ssim:
            best_ssim = metrics["ssim"]
            save_checkpoint(
                out_dir / "models" / "recon_best_ssim.pt",
                model, optimizer, epoch,
                extra={"ssim": best_ssim},
            )

        # Periodic checkpoint
        save_checkpoint(
            out_dir / "models" / f"recon_epoch{epoch}.pt",
            model, optimizer, epoch,
        )

        # Example images
        if epoch % args.save_epoch == 0:
            save_prediction_examples(
                model, val_loader, device,
                out_dir / "figs" / f"recon_epoch{epoch}_example.png",
            )

    print(f"\nDone. Best val_loss={best_val_loss:.6f}  Best SSIM={best_ssim:.4f}")

    if test_loader is not None:
        print("\n--- Running Evaluation on Test Set ---")
        # Load the best model to run test evaluation
        best_ckpt = out_dir / "models" / "recon_best.pt"
        if best_ckpt.exists():
            load_checkpoint(best_ckpt, model, optimizer, device)
        
        test_metrics = eval_epoch(model, test_loader, criterion, device)
        print(
            f"Test Loss={test_metrics['avg_loss']:.6f}  "
            f"Test SSIM={test_metrics['ssim']:.4f}  Test PSNR={test_metrics['psnr']:.2f}  "
            f"Test CORR={test_metrics['corr']:.4f}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ReconSmall (pressure -> image)")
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
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--w-mse", type=float, default=1.0, help="Weight for pixel MSE term")
    p.add_argument("--w-ssim", type=float, default=0.2, help="Weight for structural term (1-SSIM)")
    p.add_argument("--w-grad", type=float, default=0.5, help="Weight for gradient edge-preservation term")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument("--save-epoch", type=int, default=5, help="Save example images every N epochs")
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
