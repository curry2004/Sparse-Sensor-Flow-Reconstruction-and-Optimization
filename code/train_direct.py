"""train_direct.py - Training loop for direct shock-position regression from pressure.

PHASE 4B - Train ``DirectCNN`` to predict the leading-edge pixel coordinate.

Supports:
  1) Training from scratch.
  2) Fine-tuning from a trained ReconSmall checkpoint - loads encoder weights
     and optionally freezes the encoder for the first N epochs.

Example::

    # From scratch
    python code/train_direct.py \\
        --images data/images \\
        --pressures data/pressures/ABCpressure.xlsx \\
        --mode raw --batch-size 16 --epochs 200

    # Fine-tune from recon checkpoint
    python code/train_direct.py \\
        --recon-checkpoint outputs/models/recon_best_loss.pt \\
        --images data/images \\
        --pressures data/pressures/ABCpressure.xlsx \\
        --freeze-encoder-epochs 10
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# ---- project imports ------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from code.models import get_model, ReconSmall, DirectCNN
from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.utils import (
    setup_seed,
    save_checkpoint,
    load_checkpoint,
    CSVLogger,
)


# ---------------------------------------------------------------------------
# Transfer-learning helpers
# ---------------------------------------------------------------------------

def load_recon_weights_into_direct(
    direct_model: DirectCNN,
    recon_state_dict: dict,
) -> int:
    """Copy matching encoder / bridge weights from a ReconSmall checkpoint.

    Returns the number of parameters successfully transferred.
    """
    own_state = direct_model.state_dict()
    transferred = 0
    for name, param in recon_state_dict.items():
        if name in own_state and own_state[name].shape == param.shape:
            # Skip the decode head - we want a fresh regression head
            if "fc_decode" in name:
                continue
            own_state[name].copy_(param)
            transferred += param.numel()
    direct_model.load_state_dict(own_state)
    return transferred


def freeze_encoder(model: DirectCNN) -> None:
    """Freeze all parameters except ``fc_decode`` (the regression head)."""
    for name, param in model.named_parameters():
        if "fc_decode" not in name:
            param.requires_grad = False


def unfreeze_all(model: DirectCNN) -> None:
    """Unfreeze every parameter."""
    for param in model.parameters():
        param.requires_grad = True


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_rms_px(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Root-mean-square error in pixels."""
    return math.sqrt(torch.mean((preds - targets) ** 2).item())


def compute_rms_mm(preds: torch.Tensor, targets: torch.Tensor, mm_per_pixel: float) -> float:
    """Root-mean-square error in millimetres."""
    return compute_rms_px(preds, targets) * mm_per_pixel


def compute_mae_px(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean absolute error in pixels."""
    return torch.mean(torch.abs(preds - targets)).item()


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch; return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        pressures = batch[0].to(device).float()
        labels = batch[2].to(device).float()
        # Skip batch if all labels are NaN (no ground-truth)
        valid = ~torch.isnan(labels)
        if not valid.any():
            continue
        pressures = pressures[valid]
        labels = labels[valid]

        optimizer.zero_grad()
        pred = model(pressures)  # (B,)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mm_per_pixel: float = 1.016,
) -> dict:
    """Run validation; return dict with avg_loss, rms_px, rms_mm, mae_px."""
    model.eval()
    all_preds = []
    all_targets = []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        pressures = batch[0].to(device).float()
        labels = batch[2].to(device).float()
        valid = ~torch.isnan(labels)
        if not valid.any():
            continue
        pressures = pressures[valid]
        labels = labels[valid]
        pred = model(pressures)
        loss = criterion(pred, labels)
        total_loss += loss.item()
        n_batches += 1
        all_preds.append(pred.cpu())
        all_targets.append(labels.cpu())

    if n_batches == 0:
        return {"avg_loss": 0.0, "rms_px": 0.0, "rms_mm": 0.0, "mae_px": 0.0}

    preds_cat = torch.cat(all_preds)
    targets_cat = torch.cat(all_targets)
    return {
        "avg_loss": total_loss / n_batches,
        "rms_px": compute_rms_px(preds_cat, targets_cat),
        "rms_mm": compute_rms_mm(preds_cat, targets_cat, mm_per_pixel),
        "mae_px": compute_mae_px(preds_cat, targets_cat),
    }


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    setup_seed(42)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    mm_per_pixel: float = args.mm_per_pixel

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
            pressure_file=args.pressures,   # still read labels from file
            mm_per_pixel=mm_per_pixel,
        )

    # Check for labels
    if ds.labels is None:
        print("WARNING: No label column 'xSTLE' found - training will skip batches without labels.")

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

    # ---- Model ------------------------------------------------------------
    model: DirectCNN = get_model(mode=args.mode, direct=True, dropout=args.dropout)
    model = model.to(device)

    # ---- Optional transfer from ReconSmall --------------------------------
    if args.recon_checkpoint:
        print(f"Loading ReconSmall encoder from {args.recon_checkpoint} ...")
        ckpt = torch.load(args.recon_checkpoint, map_location=device, weights_only=False)
        recon_state = ckpt.get("model_state_dict", ckpt)
        n_transferred = load_recon_weights_into_direct(model, recon_state)
        print(f"  Transferred {n_transferred:,} params into DirectCNN encoder")

    # ---- Optimiser / scheduler --------------------------------------------
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5,
    )

    start_epoch = 0
    best_rms_mm = float("inf")

    # ---- Resume -----------------------------------------------------------
    if args.resume:
        print(f"Resuming from {args.resume}")
        start_epoch = load_checkpoint(args.resume, model, optimizer, device) + 1

    # ---- CSV logger -------------------------------------------------------
    log_fields = ["epoch", "train_loss", "val_loss", "rms_px", "rms_mm", "mae_px", "lr", "frozen"]
    logger = CSVLogger(out_dir / "logs" / "direct_training_log.csv", log_fields)

    # ---- Training loop ----------------------------------------------------
    freeze_epochs = args.freeze_encoder_epochs if args.recon_checkpoint else 0
    print(
        f"Training DirectCNN (mode={args.mode}) for {args.epochs} epochs on {device}\n"
        f"  Encoder frozen for first {freeze_epochs} epochs"
    )

    for epoch in range(start_epoch, args.epochs):
        # Freeze / unfreeze logic
        is_frozen = epoch < freeze_epochs
        if is_frozen:
            freeze_encoder(model)
        else:
            unfreeze_all(model)
            # Rebuild optimizer after unfreeze to include all params
            if epoch == freeze_epochs and freeze_epochs > 0:
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=10, factor=0.5,
                )
                print(f"  Epoch {epoch}: encoder unfrozen - optimizer reset")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        metrics = eval_epoch(model, val_loader, criterion, device, mm_per_pixel)
        val_loss = metrics["avg_loss"]
        cur_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        # Log
        logger.log({
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "rms_px": f"{metrics['rms_px']:.3f}",
            "rms_mm": f"{metrics['rms_mm']:.3f}",
            "mae_px": f"{metrics['mae_px']:.3f}",
            "lr": f"{cur_lr:.2e}",
            "frozen": is_frozen,
        })

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  "
            f"RMS_px={metrics['rms_px']:.3f}  RMS_mm={metrics['rms_mm']:.3f}  "
            f"MAE_px={metrics['mae_px']:.3f}  lr={cur_lr:.2e}"
            + ("  [encoder frozen]" if is_frozen else "")
        )

        # Best checkpoint (by RMS in mm)
        if metrics["rms_mm"] < best_rms_mm:
            best_rms_mm = metrics["rms_mm"]
            save_checkpoint(
                out_dir / "models" / "direct_best.pt",
                model, optimizer, epoch,
                extra={"rms_mm": best_rms_mm},
            )

        # Periodic checkpoint
        save_checkpoint(
            out_dir / "models" / f"direct_epoch{epoch}.pt",
            model, optimizer, epoch,
        )

    print(f"\nDone. Best RMS_mm = {best_rms_mm:.3f}")

    if test_loader is not None:
        print("\n--- Running Evaluation on Test Set ---")
        best_ckpt = out_dir / "models" / "direct_best.pt"
        if best_ckpt.exists():
            load_checkpoint(best_ckpt, model, optimizer, device)
        
        test_metrics = eval_epoch(model, test_loader, criterion, device, mm_per_pixel)
        print(
            f"Test Loss={test_metrics['avg_loss']:.6f}  "
            f"Test RMS_px={test_metrics['rms_px']:.3f}  Test RMS_mm={test_metrics['rms_mm']:.3f}  "
            f"Test MAE_px={test_metrics['mae_px']:.3f}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DirectCNN (pressure -> pixel coordinate)")
    p.add_argument("--images", default="data/images")
    p.add_argument("--pressures", default="data/pressures/ABCpressure.xlsx")
    p.add_argument("--mode", choices=["raw", "to20"], default="raw")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--resume", default=None, help="Path to direct checkpoint to resume from")
    p.add_argument("--recon-checkpoint", default=None, help="Path to ReconSmall .pt for transfer")
    p.add_argument("--freeze-encoder-epochs", type=int, default=5,
                    help="Epochs to freeze encoder when fine-tuning (default: 5)")
    p.add_argument("--mm-per-pixel", type=float, default=1.016)
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
