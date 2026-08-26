"""train_autoencoder.py  - Train a CNN autoencoder on processed Schlieren images.

Trains an encoder-decoder model where the input and target are both
processed Schlieren images.  The model learns a compressed latent
representation and reconstructs the image from it.

Features:
  - 70 / 15 / 15  train / val / test split
  - Composite loss: MSE + (1-SSIM) + gradient edge loss
  - SSIM, PSNR, Pearson correlation metrics
  - ReduceLROnPlateau scheduler
  - Training / validation loss curves saved as PNG
  - Per-image reconstruction comparison grids (original vs reconstructed)
  - CSV training log
  - Checkpoint saving & resume

Usage::

    python code/train_autoencoder.py --images data/processed_images --epochs 150
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import random
import sys
import sysconfig
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Fix stdlib `code` shadowing  (same trick as train_reconstruct.py)
# ---------------------------------------------------------------------------

def _load_stdlib_code_module() -> None:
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from pytorch_msssim import ssim as msssim
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---- Add project root to path so `code.` imports work --------------------
_project_root = str(Path(__file__).resolve().parent.parent)
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if "code" in sys.modules:
    del sys.modules["code"]


# ===========================================================================
# Dataset   - loads processed images (no pressure data needed)
# ===========================================================================

class SchlierenImageDataset(Dataset):
    """Dataset that loads processed Schlieren images for autoencoding.

    Each sample returns ``(image_tensor, image_tensor)`` where both are
    identical  - the model learns to reconstruct the input.
    """

    VALID_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

    def __init__(
        self,
        images_dir: str | Path,
        img_size: Tuple[int, int] = (256, 64),
    ) -> None:
        self.images_dir = Path(images_dir)
        self.img_w, self.img_h = img_size

        # Collect image paths
        paths: List[Path] = []
        for ext in self.VALID_EXTENSIONS:
            paths.extend(self.images_dir.glob(ext))
        paths.sort(key=lambda p: p.name)

        if len(paths) == 0:
            raise ValueError(f"No images found in {images_dir}")

        self.image_paths = paths
        self.transform = T.Compose([
            T.Resize((self.img_h, self.img_w)),
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),  # -> (1, H, W), [0, 1]
        ])
        print(f"SchlierenImageDataset: {len(self)} images, resize to ({self.img_h}, {self.img_w})")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        tensor = self.transform(img)
        return tensor, tensor.clone(), self.image_paths[idx].name


# ===========================================================================
# Autoencoder model
# ===========================================================================

class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder for Schlieren flow images.

    Architecture:
        Encoder: 4 conv blocks (Conv2d + BN + LeakyReLU + MaxPool)
        Bottleneck: FC layers with a tunable latent dimension
        Decoder: 4 deconv blocks (ConvTranspose2d + BN + LeakyReLU)
    """

    def __init__(self, img_h: int = 64, img_w: int = 256, latent_dim: int = 256) -> None:
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.latent_dim = latent_dim

        # --- Encoder -------------------------------------------------------
        self.encoder = nn.Sequential(
            # Block 1: (1, H, W) -> (32, H/2, W/2)
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: (32, H/2, W/2) -> (64, H/4, W/4)
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: (64, H/4, W/4) -> (128, H/8, W/8)
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: (128, H/8, W/8) -> (256, H/16, W/16)
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Compute flattened size after encoder
        self._enc_h = img_h // 16
        self._enc_w = img_w // 16
        self._flat_size = 256 * self._enc_h * self._enc_w

        # --- Bottleneck (FC) -----------------------------------------------
        self.fc_encode = nn.Sequential(
            nn.Linear(self._flat_size, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, self._flat_size),
            nn.ReLU(inplace=True),
        )

        # --- Decoder -------------------------------------------------------
        self.decoder = nn.Sequential(
            # Block 1: (256, H/16, W/16) -> (128, H/8, W/8)
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 2: (128, H/8, W/8) -> (64, H/4, W/4)
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 3: (64, H/4, W/4) -> (32, H/2, W/2)
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 4: (32, H/2, W/2) -> (1, H, W)
            nn.ConvTranspose2d(32, 1, 2, stride=2),
            nn.Sigmoid(),  # output in [0, 1]
        )

        # --- Weight init ---------------------------------------------------
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        return self.fc_encode(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z)
        h = h.view(h.size(0), 256, self._enc_h, self._enc_w)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)


# ===========================================================================
# Loss
# ===========================================================================

def _gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)


class CompositeLoss(nn.Module):
    """MSE + (1-SSIM) + gradient loss."""

    def __init__(self, w_mse: float = 1.0, w_ssim: float = 0.3, w_grad: float = 0.3) -> None:
        super().__init__()
        self.w_mse = w_mse
        self.w_ssim = w_ssim
        self.w_grad = w_grad

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=pred.device)
        if self.w_mse > 0:
            loss = loss + self.w_mse * F.mse_loss(pred, target)
        if self.w_ssim > 0:
            ssim_val = msssim(pred.clamp(0, 1), target.clamp(0, 1),
                              data_range=1.0, size_average=True)
            loss = loss + self.w_ssim * (1.0 - ssim_val)
        if self.w_grad > 0:
            loss = loss + self.w_grad * _gradient_loss(pred, target)
        return loss


# ===========================================================================
# Metrics
# ===========================================================================

def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = torch.mean((pred - gt) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> float:
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        gt = gt.unsqueeze(0)
    return msssim(pred, gt, data_range=1.0, size_average=True).item()


def compute_pearson(pred: torch.Tensor, gt: torch.Tensor) -> float:
    p = pred.detach().flatten().float()
    g = gt.detach().flatten().float()
    p = p - p.mean()
    g = g - g.mean()
    denom = p.norm() * g.norm()
    if denom == 0:
        return 0.0
    return (torch.dot(p, g) / denom).item()


# ===========================================================================
# Training / evaluation
# ===========================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n = 0
    for batch in loader:
        imgs = batch[0].to(device)
        target = batch[1].to(device)
        optimizer.zero_grad()
        pred = model(imgs)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_corr = 0.0
    n = 0
    for batch in loader:
        imgs = batch[0].to(device)
        target = batch[1].to(device)
        pred = model(imgs).clamp(0, 1)
        loss = criterion(pred, target)
        total_loss += loss.item()
        total_ssim += compute_ssim(pred, target)
        total_psnr += compute_psnr(pred, target)
        total_corr += compute_pearson(pred, target)
        n += 1
    n = max(n, 1)
    return {
        "loss": total_loss / n,
        "ssim": total_ssim / n,
        "psnr": total_psnr / n,
        "corr": total_corr / n,
    }


# ===========================================================================
# Visualisation helpers
# ===========================================================================

def save_loss_curves(train_losses, val_losses, out_path):
    """Save training & validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, "b-", linewidth=1.5, label="Train Loss")
    ax.plot(epochs, val_losses, "r-", linewidth=1.5, label="Val Loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Saved loss curves -> {out_path}")


def save_metric_curves(ssim_list, psnr_list, corr_list, out_path):
    """Save metric curves (SSIM, PSNR, Pearson) over epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = range(1, len(ssim_list) + 1)

    axes[0].plot(epochs, ssim_list, "g-", linewidth=1.5)
    axes[0].set_title("Validation SSIM", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, psnr_list, "m-", linewidth=1.5)
    axes[1].set_title("Validation PSNR (dB)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, corr_list, "c-", linewidth=1.5)
    axes[2].set_title("Validation Pearson Corr", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Saved metric curves -> {out_path}")


def save_comparison_grid(model, dataset, device, out_path, n_samples=8, title=""):
    """Save side-by-side Original vs Reconstructed image grid."""
    model.eval()
    n = min(n_samples, len(dataset))
    originals = []
    reconstructed = []

    for i in range(n):
        img = dataset[i][0].unsqueeze(0).to(device)
        with torch.no_grad():
            recon = model(img).clamp(0, 1)
        originals.append(dataset[i][0])
        reconstructed.append(recon.squeeze(0).cpu())

    fig, axes = plt.subplots(2, n, figsize=(n * 3, 6))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        orig_np = originals[i].squeeze(0).numpy()
        recon_np = reconstructed[i].squeeze(0).numpy()

        axes[0, i].imshow(orig_np, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"Original #{i+1}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(recon_np, cmap="gray", vmin=0, vmax=1)
        # Per-image SSIM
        s = compute_ssim(reconstructed[i].unsqueeze(0), originals[i].unsqueeze(0))
        p = compute_psnr(reconstructed[i], originals[i])
        axes[1, i].set_title(f"Recon (SSIM={s:.3f})", fontsize=9)
        axes[1, i].axis("off")

    fig.suptitle(title if title else "Original vs Reconstructed", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved comparison grid -> {out_path}")


def save_per_image_metrics(model, dataset, device, out_path):
    """Compute per-image metrics and save as a detailed figure + CSV."""
    model.eval()
    ssim_vals = []
    psnr_vals = []
    corr_vals = []
    names = []

    for i in range(len(dataset)):
        img = dataset[i][0].unsqueeze(0).to(device)
        name = dataset[i][2]
        with torch.no_grad():
            recon = model(img).clamp(0, 1)
        orig = dataset[i][1].unsqueeze(0)

        ssim_vals.append(compute_ssim(recon.cpu(), orig))
        psnr_vals.append(compute_psnr(recon.cpu(), orig))
        corr_vals.append(compute_pearson(recon.cpu(), orig))
        names.append(name)

    # --- Save CSV ---
    csv_path = out_path.with_suffix(".csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "ssim", "psnr_db", "pearson_corr"])
        for name, s, p, c in zip(names, ssim_vals, psnr_vals, corr_vals):
            writer.writerow([name, f"{s:.4f}", f"{p:.2f}", f"{c:.4f}"])
    print(f"  Saved per-image metrics CSV -> {csv_path}")

    # --- Bar chart ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    x = range(len(ssim_vals))
    axes[0].bar(x, ssim_vals, color="steelblue", alpha=0.8)
    axes[0].axhline(y=np.mean(ssim_vals), color="red", linestyle="--", label=f"Mean={np.mean(ssim_vals):.4f}")
    axes[0].set_ylabel("SSIM")
    axes[0].set_title("Per-Image SSIM", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(x, psnr_vals, color="mediumseagreen", alpha=0.8)
    axes[1].axhline(y=np.mean(psnr_vals), color="red", linestyle="--", label=f"Mean={np.mean(psnr_vals):.2f} dB")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Per-Image PSNR", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(x, corr_vals, color="mediumpurple", alpha=0.8)
    axes[2].axhline(y=np.mean(corr_vals), color="red", linestyle="--", label=f"Mean={np.mean(corr_vals):.4f}")
    axes[2].set_ylabel("Pearson Corr")
    axes[2].set_title("Per-Image Pearson Correlation", fontweight="bold")
    axes[2].set_xlabel("Image Index")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Saved per-image metrics chart -> {out_path}")

    return ssim_vals, psnr_vals, corr_vals


# ===========================================================================
# Main
# ===========================================================================

def train(args):
    # --- Reproducibility ---------------------------------------------------
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    # --- Dataset -----------------------------------------------------------
    print("=" * 70)
    print("  AUTOENCODER TRAINING ON PROCESSED SCHLIEREN IMAGES")
    print("=" * 70)
    print(f"\nLoading images from: {args.images}")

    ds = SchlierenImageDataset(
        images_dir=args.images,
        img_size=(args.img_w, args.img_h),
    )

    # --- 70 / 15 / 15 split ------------------------------------------------
    n_total = len(ds)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"\nDataset split:  {n_train} train  /  {n_val} val  /  {n_test} test   (total={n_total})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=False)

    # --- Model -------------------------------------------------------------
    model = ConvAutoencoder(
        img_h=args.img_h, img_w=args.img_w, latent_dim=args.latent_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: ConvAutoencoder  (latent_dim={args.latent_dim})")
    print(f"  Parameters: {n_params:,}")
    print(f"  Device:     {device}")

    criterion = CompositeLoss(w_mse=args.w_mse, w_ssim=args.w_ssim, w_grad=args.w_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-6,
    )

    # --- CSV logger --------------------------------------------------------
    log_path = out_dir / "logs" / "autoencoder_training_log.csv"
    log_fields = ["epoch", "train_loss", "val_loss", "ssim", "psnr", "corr", "lr"]
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writeheader()

    # --- Training loop -----------------------------------------------------
    print(f"\nTraining for {args.epochs} epochs ...")
    print(f"Loss weights: MSE={args.w_mse}, SSIM={args.w_ssim}, GRAD={args.w_grad}")
    print("-" * 90)

    train_losses = []
    val_losses = []
    val_ssims = []
    val_psnrs = []
    val_corrs = []
    best_val_loss = float("inf")
    best_ssim = -1.0

    for epoch in range(args.epochs):
        # Train
        t_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        # Validate
        v_metrics = eval_epoch(model, val_loader, criterion, device)
        v_loss = v_metrics["loss"]
        lr = optimizer.param_groups[0]["lr"]

        scheduler.step(v_loss)

        # Record
        train_losses.append(t_loss)
        val_losses.append(v_loss)
        val_ssims.append(v_metrics["ssim"])
        val_psnrs.append(v_metrics["psnr"])
        val_corrs.append(v_metrics["corr"])

        # Log CSV
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=log_fields)
            writer.writerow({
                "epoch": epoch + 1,
                "train_loss": f"{t_loss:.6f}",
                "val_loss": f"{v_loss:.6f}",
                "ssim": f"{v_metrics['ssim']:.4f}",
                "psnr": f"{v_metrics['psnr']:.2f}",
                "corr": f"{v_metrics['corr']:.4f}",
                "lr": f"{lr:.2e}",
            })

        # Print
        print(
            f"Epoch {epoch+1:4d}/{args.epochs}  "
            f"train={t_loss:.6f}  val={v_loss:.6f}  "
            f"SSIM={v_metrics['ssim']:.4f}  PSNR={v_metrics['psnr']:.2f}  "
            f"CORR={v_metrics['corr']:.4f}  lr={lr:.2e}"
        )

        # --- Checkpoints ---
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": v_loss,
            }, str(out_dir / "models" / "autoencoder_best_loss.pt"))

        if v_metrics["ssim"] > best_ssim:
            best_ssim = v_metrics["ssim"]
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "ssim": best_ssim,
            }, str(out_dir / "models" / "autoencoder_best_ssim.pt"))

        # --- Periodic save examples ---
        if (epoch + 1) % args.save_epoch == 0:
            save_comparison_grid(
                model, val_ds, device,
                out_dir / "figs" / f"ae_epoch{epoch+1}_comparison.png",
                n_samples=min(8, len(val_ds)),
                title=f"Epoch {epoch+1}  - Val Reconstruction",
            )

    print("-" * 90)
    print(f"\nTraining complete!")
    print(f"  Best val loss:  {best_val_loss:.6f}")
    print(f"  Best val SSIM:  {best_ssim:.4f}")

    # --- Save final checkpoint ---------------------------------------------
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, str(out_dir / "models" / "autoencoder_final.pt"))

    # ========================================================================
    # Post-training analysis
    # ========================================================================
    print("\n" + "=" * 70)
    print("  POST-TRAINING ANALYSIS")
    print("=" * 70)

    # 1) Loss curves
    save_loss_curves(train_losses, val_losses, out_dir / "figs" / "ae_loss_curves.png")

    # 2) Metric curves
    save_metric_curves(val_ssims, val_psnrs, val_corrs, out_dir / "figs" / "ae_metric_curves.png")

    # 3) Load best model for evaluation
    ckpt = torch.load(str(out_dir / "models" / "autoencoder_best_ssim.pt"),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nLoaded best SSIM checkpoint (epoch {ckpt['epoch']}, SSIM={ckpt['ssim']:.4f})")

    # 4) Test set evaluation
    print("\n--- Test Set Evaluation ---")
    test_metrics = eval_epoch(model, test_loader, criterion, device)
    print(f"  Test Loss:     {test_metrics['loss']:.6f}")
    print(f"  Test SSIM:     {test_metrics['ssim']:.4f}")
    print(f"  Test PSNR:     {test_metrics['psnr']:.2f} dB")
    print(f"  Test Pearson:  {test_metrics['corr']:.4f}")

    # 5) Comparison grids
    print("\nGenerating comparison grids ...")
    save_comparison_grid(
        model, train_ds, device,
        out_dir / "figs" / "ae_train_comparison.png",
        n_samples=min(8, len(train_ds)),
        title="Train Set  - Original vs Reconstructed",
    )
    save_comparison_grid(
        model, val_ds, device,
        out_dir / "figs" / "ae_val_comparison.png",
        n_samples=min(8, len(val_ds)),
        title="Validation Set  - Original vs Reconstructed",
    )
    save_comparison_grid(
        model, test_ds, device,
        out_dir / "figs" / "ae_test_comparison.png",
        n_samples=min(8, len(test_ds)),
        title="Test Set  - Original vs Reconstructed",
    )

    # 6) Per-image metrics on test set
    print("\nComputing per-image metrics on test set ...")
    ssim_vals, psnr_vals, corr_vals = save_per_image_metrics(
        model, test_ds, device,
        out_dir / "figs" / "ae_test_per_image_metrics.png",
    )

    # 7) Summary table
    print("\n" + "=" * 70)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Split':<12} {'Loss':>10} {'SSIM':>8} {'PSNR(dB)':>10} {'Pearson':>10}")
    print("-" * 52)

    train_final = eval_epoch(model, train_loader, criterion, device)
    val_final = eval_epoch(model, val_loader, criterion, device)

    for name, m in [("Train", train_final), ("Validation", val_final), ("Test", test_metrics)]:
        print(f"{name:<12} {m['loss']:10.6f} {m['ssim']:8.4f} {m['psnr']:10.2f} {m['corr']:10.4f}")

    print("-" * 52)
    print(f"\nTest per-image SSIM:  mean={np.mean(ssim_vals):.4f}  min={np.min(ssim_vals):.4f}  max={np.max(ssim_vals):.4f}")
    print(f"Test per-image PSNR:  mean={np.mean(psnr_vals):.2f}   min={np.min(psnr_vals):.2f}   max={np.max(psnr_vals):.2f}")
    print(f"Test per-image Corr:  mean={np.mean(corr_vals):.4f}  min={np.min(corr_vals):.4f}  max={np.max(corr_vals):.4f}")

    print(f"\nAll outputs saved to: {out_dir.resolve()}")
    print("=" * 70)


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN autoencoder on processed Schlieren images")
    p.add_argument("--images", default="data/processed_images",
                    help="Path to processed images directory")
    p.add_argument("--img-h", type=int, default=64, help="Image height for resizing")
    p.add_argument("--img-w", type=int, default=256, help="Image width for resizing")
    p.add_argument("--latent-dim", type=int, default=256, help="Latent dimension of autoencoder")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 for Windows)")
    p.add_argument("--w-mse", type=float, default=1.0, help="Weight for MSE loss")
    p.add_argument("--w-ssim", type=float, default=0.3, help="Weight for SSIM loss")
    p.add_argument("--w-grad", type=float, default=0.3, help="Weight for gradient loss")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--save-epoch", type=int, default=25, help="Save comparison every N epochs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
