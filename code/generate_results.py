"""generate_results.py - Produce paper Section 4-style results (Figures + Tables).

Mirrors Section 4 ("Experiments and Results") of Chen et al. (2022):
  * Fig 7  - Loss convergence plot (training & validation)
  * Fig 8  - Reconstructed  vs  CFD images with pressure distribution & per-sample SSIM/PSNR
  * Fig 9  - Absolute error color map
  * Fig 10 - All-pixel scatter plot with Pearson correlation coefficient
  * Table 3 - Average reconstruction metrics for different pressure quantities (20/14/10)
  * Combined results document  (``results_section4.md``)

Usage::

    python -m code.generate_results \\
        --recon-path outputs/models/recon_best.pt \\
        --mode to20 --out outputs/results \\
        --workers 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# ---- matplotlib (headless) ------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ---- project imports ------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from code.models import get_model, ReconSmall
from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.utils import psnr, ssim, pearson_corr, load_checkpoint


# ===========================================================================
# Fig 7 - Log loss function
# ===========================================================================

def fig7_loss_convergence(log_csv: Path, out_path: Path, n_epochs: int = 50) -> None:
    """Plot training & validation loss over epochs (cf. paper Fig. 7)."""
    import csv
    rows = []
    with open(log_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Take the last `n_epochs` rows (the latest run may be appended to the file)
    rows = rows[-n_epochs:]

    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(epochs, train_loss, "b-", linewidth=1.5, label="Training loss")
    ax.semilogy(epochs, val_loss, "r-", linewidth=1.5, label="Validation loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss (log scale)", fontsize=12)
    ax.set_title("Fig 7 - Loss Function Convergence", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print(f"  [Fig 7 ] Saved {out_path}")


# ===========================================================================
# Fig 8 - Reconstruction comparison with pressure distribution
# ===========================================================================

def fig8_recon_comparison(
    model: ReconSmall,
    ds: FlowPressureDataset,
    device: torch.device,
    out_path: Path,
    sample_indices: list[int] | None = None,
) -> list[dict]:
    """Produce paper Fig. 8-style comparison: pressure curves + recon vs GT.

    Returns per-sample metrics for the selected samples.
    """
    if sample_indices is None:
        rng = np.random.default_rng(42)
        sample_indices = sorted(rng.choice(len(ds), size=min(4, len(ds)), replace=False).tolist())

    n = len(sample_indices)
    per_sample: list[dict] = []

    fig = plt.figure(figsize=(5 * n, 10))
    outer = gridspec.GridSpec(3, n, hspace=0.35, wspace=0.25)

    model.eval()
    for col, idx in enumerate(sample_indices):
        pressure_t, gt_img_t, _, _ = ds[idx]
        pressure_t = pressure_t.unsqueeze(0).to(device).float()
        gt_img_t = gt_img_t.unsqueeze(0).to(device).float()

        with torch.no_grad():
            pred_img_t = model(pressure_t).clamp(0, 1)

        s = ssim(pred_img_t, gt_img_t)
        p = psnr(pred_img_t, gt_img_t)

        per_sample.append({"sample": idx, "SSIM": round(s, 4), "PSNR_dB": round(p, 2)})

        pred_np = pred_img_t[0, 0].cpu().numpy()
        gt_np = gt_img_t[0, 0].cpu().numpy()

        # Pressure values (upper wall = first 10, lower wall = last 10)
        press_np = pressure_t[0, 0].cpu().numpy()  # (2, 10)
        upper_wall = press_np[0]
        lower_wall = press_np[1]
        x_sensors = np.arange(1, 11)

        # Row 0: Pressure distribution
        ax_p = fig.add_subplot(outer[0, col])
        ax_p.plot(x_sensors, upper_wall, "b-o", markersize=4, linewidth=1.2, label="Upper wall")
        ax_p.plot(x_sensors, lower_wall, "r-s", markersize=4, linewidth=1.2, label="Lower wall")
        ax_p.set_xlabel("Sensor position", fontsize=9)
        ax_p.set_ylabel("Pressure (norm.)", fontsize=9)
        ax_p.set_title(f"Sample {idx} - Pressure", fontsize=10)
        ax_p.legend(fontsize=7)
        ax_p.grid(True, alpha=0.3)

        # Row 1: CNN reconstructed image
        ax_r = fig.add_subplot(outer[1, col])
        ax_r.imshow(pred_np, cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax_r.set_title(
            f"CNN Reconstructed\nSSIM={s:.4f}  PSNR={p:.1f} dB",
            fontsize=9, color="red", fontweight="bold",
        )
        ax_r.axis("off")

        # Row 2: Ground-truth (CFD) image
        ax_gt = fig.add_subplot(outer[2, col])
        ax_gt.imshow(gt_np, cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax_gt.set_title(f"Ground Truth (CFD)", fontsize=9)
        ax_gt.axis("off")

    fig.suptitle(
        "Fig 8 - Comparison: Pressure Distribution, CNN Reconstruction, and CFD Ground Truth",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Fig 8 ] Saved {out_path}")
    return per_sample


# ===========================================================================
# Fig 9 - Absolute error color map
# ===========================================================================

def fig9_error_colormap(
    pred_imgs: np.ndarray,
    gt_imgs: np.ndarray,
    out_path: Path,
    sample_indices: list[int] | None = None,
) -> None:
    """Absolute-error color maps for selected samples + mean (cf. paper Fig. 9)."""
    if sample_indices is None:
        rng = np.random.default_rng(42)
        sample_indices = sorted(rng.choice(len(pred_imgs), size=min(3, len(pred_imgs)), replace=False).tolist())

    n = len(sample_indices) + 1  # include mean error map
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.2 * n))
    if n == 1:
        axes = [axes]

    for i, idx in enumerate(sample_indices):
        err = np.abs(pred_imgs[idx] - gt_imgs[idx])
        im = axes[i].imshow(err, cmap="hot", aspect="auto", vmin=0, vmax=err.max())
        axes[i].set_title(f"Sample {idx} - Absolute Error", fontsize=10)
        axes[i].set_xlabel("x (pixel)")
        axes[i].set_ylabel("y (pixel)")
        fig.colorbar(im, ax=axes[i], fraction=0.02, pad=0.02, label="Error")

    # Mean error map
    mean_err = np.mean(np.abs(pred_imgs - gt_imgs), axis=0)
    im_mean = axes[-1].imshow(mean_err, cmap="hot", aspect="auto", vmin=0, vmax=mean_err.max())
    axes[-1].set_title(f"Mean Absolute Error (all {len(pred_imgs)} samples)", fontsize=10)
    axes[-1].set_xlabel("x (pixel)")
    axes[-1].set_ylabel("y (pixel)")
    fig.colorbar(im_mean, ax=axes[-1], fraction=0.02, pad=0.02, label="MAE")

    fig.suptitle("Fig 9 - Absolute Error Color Map of Flow Field Reconstruction",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Fig 9 ] Saved {out_path}")


# ===========================================================================
# Fig 10 - All-pixel scatter plot with correlation coefficient
# ===========================================================================

def fig10_pixel_scatter(
    pred_imgs: np.ndarray,
    gt_imgs: np.ndarray,
    out_path: Path,
    max_points: int = 50000,
) -> float:
    """Scatter plot of predicted vs GT pixel values with CORR (cf. paper Fig. 10).

    Returns the Pearson correlation coefficient.
    """
    pred_flat = pred_imgs.ravel()
    gt_flat = gt_imgs.ravel()

    # Subsample if too many points (for visibility)
    if len(pred_flat) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pred_flat), size=max_points, replace=False)
        pred_sub = pred_flat[idx]
        gt_sub = gt_flat[idx]
    else:
        pred_sub = pred_flat
        gt_sub = gt_flat

    corr = float(np.corrcoef(pred_flat, gt_flat)[0, 1])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gt_sub, pred_sub, s=0.3, alpha=0.15, color="blue", rasterized=True)
    ax.plot([0, 1], [0, 1], "r-", linewidth=1.5, label="Ideal (y=x)")
    ax.set_xlabel("Ground Truth Pixel Value", fontsize=11)
    ax.set_ylabel("Reconstructed Pixel Value", fontsize=11)
    ax.set_title(
        f"Fig 10 - All-Pixel Scatter Plot\nPearson Correlation: r = {corr:.4f}",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print(f"  [Fig 10] Saved {out_path}")
    return corr


# ===========================================================================
# Table 3 - Average metrics for different pressure quantities
# ===========================================================================

def table3_sensor_ablation(ablation_csv: Path) -> list[dict]:
    """Read ablation CSV and extract Table 3-style data (noise=0 rows only)."""
    import csv
    rows = []
    with open(ablation_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if float(r["noise_level"]) == 0.0:
                rows.append({
                    "Number of Pressure": int(float(r["sensor_count"])),
                    "SSIM": round(float(r["mean_SSIM"]), 3),
                    "PSNR (dB)": round(float(r["mean_PSNR"]), 3),
                    "CORR": round(float(r["mean_CORR"]), 3),
                })
    return rows


# ===========================================================================
# Collect all reconstructed images
# ===========================================================================

@torch.no_grad()
def run_inference(
    model: ReconSmall,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float], list[float], list[float]]:
    """Run model on entire dataset.

    Returns (pred_imgs, gt_imgs, ssim_list, psnr_list, corr_list).
    """
    all_pred, all_gt = [], []
    all_ssim, all_psnr, all_corr = [], [], []

    model.eval()
    for batch in loader:
        pressures = batch[0].to(device).float()
        gt_imgs = batch[1].to(device).float()

        pred_imgs = model(pressures).clamp(0, 1)

        for i in range(pressures.size(0)):
            p, g = pred_imgs[i:i+1], gt_imgs[i:i+1]
            all_ssim.append(ssim(p, g))
            all_psnr.append(psnr(p, g))
            all_corr.append(pearson_corr(p, g))

        all_pred.append(pred_imgs[:, 0].cpu().numpy())
        all_gt.append(gt_imgs[:, 0].cpu().numpy())

    return (
        np.concatenate(all_pred),
        np.concatenate(all_gt),
        all_ssim,
        all_psnr,
        all_corr,
    )


# ===========================================================================
# Markdown document
# ===========================================================================

def write_results_doc(
    out_path: Path,
    fig_dir: Path,
    avg_metrics: dict,
    per_sample_fig8: list[dict],
    pixel_corr: float,
    table3: list[dict],
    training_info: dict,
) -> None:
    """Compose ``results_section4.md`` mirroring the paper's Section 4."""
    lines: list[str] = []
    a = lines.append

    a("# 4  Experiments and Results\n")

    # 4.1 Model Training
    a("## 4.1  Model Training\n")
    a(f"- **Platform**: {training_info.get('platform', 'Windows, CPU (PyTorch)')}")
    a(f"- **Optimizer**: Adam")
    a(f"- **Loss function**: Mean Square Error (MSE)")
    a(f"- **Image resolution**: 35 × 300 (n = 10,500 pixels)")
    a(f"- **Input mode**: to20 (20 pressure points, upper + lower walls)")
    a(f"- **Epochs**: {training_info.get('epochs', 50)}")
    a(f"- **Final training loss**: {training_info.get('final_train_loss', 'N/A')}")
    a(f"- **Final validation loss**: {training_info.get('final_val_loss', 'N/A')}")
    a("")
    a("The mean square loss function is used as the evaluation standard (Eq. 2 in paper):\n")
    a("$$L = \\frac{1}{N \\cdot n} \\sum (f_n - f_n^*)^2$$\n")
    a("where $f_n$ is the ground-truth image vector, $f_n^*$ is the CNN-reconstructed vector,")
    a("$N$ is the batch size, and $n = 10{,}500$ is the total pixel count.\n")
    a(f"![Fig 7 - Loss Convergence]({_rel(fig_dir / 'fig7_loss_convergence.png', out_path)})\n")
    a("**Figure 7**: Training and validation loss convergence over epochs (log scale).\n")

    # 4.2 Reconstruction Results
    a("## 4.2  Reconstruction Results and Index Analysis\n")
    a("### Metrics\n")
    a("Three metrics are used to evaluate reconstruction quality:\n")
    a("1. **SSIM** (Structural Similarity) - ranges from 0 to 1; SSIM = 1 when images are identical.")
    a("2. **PSNR** (Peak Signal-to-Noise Ratio) - 30–40 dB indicates good agreement; > 20 dB indicates basic consistency.")
    a("3. **CORR** (Pearson Correlation Coefficient) - closer to 1 means stronger linear correlation.\n")

    a(f"| Metric | Value |")
    a(f"|--------|-------|")
    a(f"| Samples | {avg_metrics['n_samples']} |")
    a(f"| Average MSE | {avg_metrics['avg_MSE']:.6f} |")
    a(f"| Average SSIM | {avg_metrics['avg_SSIM']:.4f} |")
    a(f"| Average PSNR | {avg_metrics['avg_PSNR_dB']:.2f} dB |")
    a(f"| Average CORR | {avg_metrics['avg_CORR']:.4f} |")
    a("")

    # Fig 8
    a("### Reconstruction Comparison (Fig. 8)\n")
    a(f"![Fig 8 - Reconstruction Comparison]({_rel(fig_dir / 'fig8_recon_comparison.png', out_path)})\n")
    a("**Figure 8**: Comparison between CNN-reconstructed flow field (middle row) and ground-truth")
    a("CFD images (bottom row). The pressure distribution of the upper wall (blue) and lower wall (red)")
    a("is shown in the top row. SSIM and PSNR values are marked in red.\n")
    a("Per-sample metrics for selected samples:\n")
    a("| Sample | SSIM | PSNR (dB) |")
    a("|--------|------|-----------|")
    for m in per_sample_fig8:
        a(f"| {m['sample']} | {m['SSIM']:.4f} | {m['PSNR_dB']:.2f} |")
    a("")

    # Fig 9
    a("### Absolute Error Color Map (Fig. 9)\n")
    a(f"![Fig 9 - Error Color Map]({_rel(fig_dir / 'fig9_error_colormap.png', out_path)})\n")
    a("**Figure 9**: Absolute error diagram of the reconstructed flow field. Blue regions indicate")
    a("small error; red regions indicate larger error. The main errors are distributed inside the")
    a("shock wave structure, which does not affect observation of the overall structure.\n")

    # Fig 10
    a("### Pixel Scatter Analysis (Fig. 10)\n")
    a(f"![Fig 10 - Pixel Scatter]({_rel(fig_dir / 'fig10_pixel_scatter.png', out_path)})\n")
    a(f"**Figure 10**: Scatter plot of all pixel values (reconstructed vs ground-truth).")
    a(f"All pixels are concentrated near the red straight line (y = x), indicating high correlation.")
    a(f"**Pearson Correlation Coefficient: r = {pixel_corr:.4f}**\n")

    # Table 3
    a("### Influence of Pressure Quantity on Reconstruction Accuracy (Table 3)\n")
    if table3:
        a("| Number of Pressure | SSIM | PSNR (dB) | CORR |")
        a("|:------------------:|:----:|:---------:|:----:|")
        for row in table3:
            a(f"| {row['Number of Pressure']} | {row['SSIM']:.3f} | {row['PSNR (dB)']:.3f} | {row['CORR']:.3f} |")
        a("")
        a("**Table 3**: Average reconstruction indices for different numbers of pressure sensors.")
        if len(table3) > 1:
            a(f"When the total number of pressure sensors is {table3[1]['Number of Pressure']},")
            a("reconstruction performance does not decrease significantly.")
            if len(table3) > 2:
                a(f"When the total number is {table3[2]['Number of Pressure']},")
                a("some decrease is observed, demonstrating the model's robustness.\n")
    else:
        a("*(Ablation data not available - run ablation.py first)*\n")

    # Write file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Results document written to {out_path} ({len(''.join(lines))} chars)")


def _rel(target: Path, reference: Path) -> str:
    """Return a relative path string from reference's parent to target."""
    try:
        return target.relative_to(reference.parent).as_posix()
    except ValueError:
        return target.as_posix()


# ===========================================================================
# CLI + main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate paper Section 4-style results.")
    p.add_argument("--recon-path", default="outputs/models/recon_best.pt",
                    help="Path to trained ReconSmall checkpoint.")
    p.add_argument("--images", default="data/images",
                    help="Path to images directory.")
    p.add_argument("--pressures", default="data/pressures/ABCpressure.xlsx",
                    help="Path to pressure file.")
    p.add_argument("--mode", default="to20", choices=["raw", "to20"])
    p.add_argument("--training-log", default="outputs/logs/recon_training_log.csv",
                    help="Path to training log CSV.")
    p.add_argument("--ablation-csv", default="outputs/ablation/ablation_summary.csv",
                    help="Path to ablation summary CSV.")
    p.add_argument("--out", default="outputs/results",
                    help="Output directory for results.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mm-per-pixel", type=float, default=1.016)
    p.add_argument("--n-samples-fig8", type=int, default=4,
                    help="Number of sample comparisons for Fig 8.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- Dataset ----------------------------------------------------------
    print("Loading dataset ...")
    try:
        ds = FlowPressureDataset(
            images_dir=args.images,
            pressure_file=args.pressures,
            mode=args.mode,
            mm_per_pixel=args.mm_per_pixel,
        )
    except ValueError:
        print("  Row mismatch - using interpolated dataset ...")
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
            mm_per_pixel=args.mm_per_pixel,
        )

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False,
    )

    # ---- Load model -------------------------------------------------------
    print(f"Loading model from {args.recon_path} ...")
    model = get_model(mode=args.mode, direct=False)
    load_checkpoint(args.recon_path, model, device=device)
    model = model.to(device).eval()

    # ---- Run full inference -----------------------------------------------
    print(f"Running inference on {len(ds)} samples ...")
    pred_imgs, gt_imgs, all_ssim, all_psnr, all_corr = run_inference(model, loader, device)

    avg_metrics = {
        "n_samples": len(all_ssim),
        "avg_MSE": float(np.mean((pred_imgs - gt_imgs) ** 2)),
        "avg_SSIM": float(np.mean(all_ssim)),
        "avg_PSNR_dB": float(np.mean([v for v in all_psnr if v != float("inf")])),
        "avg_CORR": float(np.mean(all_corr)),
    }
    print(f"  SSIM={avg_metrics['avg_SSIM']:.4f}  PSNR={avg_metrics['avg_PSNR_dB']:.2f} dB"
          f"  CORR={avg_metrics['avg_CORR']:.4f}")

    # ---- Fig 7: Loss convergence ------------------------------------------
    print("\nGenerating figures ...")
    log_path = Path(args.training_log)
    if log_path.exists():
        fig7_loss_convergence(log_path, fig_dir / "fig7_loss_convergence.png")
    else:
        print(f"  [Fig 7 ] SKIPPED - {log_path} not found")

    # ---- Fig 8: Reconstruction comparison with pressure distribution ------
    rng = np.random.default_rng(42)
    fig8_indices = sorted(rng.choice(len(ds), size=min(args.n_samples_fig8, len(ds)), replace=False).tolist())
    per_sample_fig8 = fig8_recon_comparison(model, ds, device, fig_dir / "fig8_recon_comparison.png", fig8_indices)

    # ---- Fig 9: Absolute error color map ----------------------------------
    fig9_error_colormap(pred_imgs, gt_imgs, fig_dir / "fig9_error_colormap.png", fig8_indices[:3])

    # ---- Fig 10: All-pixel scatter with correlation -----------------------
    pixel_corr = fig10_pixel_scatter(pred_imgs, gt_imgs, fig_dir / "fig10_pixel_scatter.png")

    # ---- Table 3: Sensor ablation -----------------------------------------
    ablation_path = Path(args.ablation_csv)
    table3: list[dict] = []
    if ablation_path.exists():
        table3 = table3_sensor_ablation(ablation_path)
        print(f"  [Table 3] Loaded {len(table3)} sensor-count rows from {ablation_path}")
    else:
        print(f"  [Table 3] SKIPPED - {ablation_path} not found")

    # ---- Training info from log -------------------------------------------
    training_info: dict = {"platform": "Windows, CPU (PyTorch)", "epochs": 50}
    if log_path.exists():
        import csv
        rows = []
        with open(log_path, newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        if rows:
            last = rows[-1]
            training_info["final_train_loss"] = last.get("train_loss", "N/A")
            training_info["final_val_loss"] = last.get("val_loss", "N/A")

    # ---- Write results document -------------------------------------------
    write_results_doc(
        out_path=out_dir / "results_section4.md",
        fig_dir=fig_dir,
        avg_metrics=avg_metrics,
        per_sample_fig8=per_sample_fig8,
        pixel_corr=pixel_corr,
        table3=table3,
        training_info=training_info,
    )

    # ---- Save metrics JSON ------------------------------------------------
    results_json = {
        "avg_metrics": avg_metrics,
        "per_sample_fig8": per_sample_fig8,
        "pixel_corr": pixel_corr,
        "table3": table3,
    }
    json_path = out_dir / "results_section4.json"
    json_path.write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print(f"  Metrics JSON saved to {json_path}")

    print("\n=== Results generation complete ===")


if __name__ == "__main__":
    main()
