import sys
import torch
import numpy as np
from pathlib import Path
import sysconfig
import importlib.util

def _load_stdlib_code_module() -> None:
    stdlib_code = Path(sysconfig.get_paths()["stdlib"]) / "code.py"
    spec = importlib.util.spec_from_file_location("code", stdlib_code)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not resolve stdlib code.py module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["code"] = module

_load_stdlib_code_module()

sys.path.insert(0, str(Path(".").resolve()))
if "code" in sys.modules:
    del sys.modules["code"]

from code.dataset import FlowPressureDataset
from code.dataset_interpolate import FlowPressureInterpolatedDataset
from code.utils import ssim, psnr, pearson_corr

def get_sensor_coords(mode_img, num_sensors: int, maximize: bool, exclude_radius: int = 15):
    h, w = mode_img.shape
    coords = []
    
    if maximize:
        scores = np.abs(mode_img).copy()
    else:
        scores = -np.abs(mode_img).copy()
        
    for _ in range(num_sensors):
        flat_idx = np.argmax(scores)
        y, x = int(flat_idx // w), int(flat_idx % w)
        coords.append((y, x))
        
        # Mask out surrounding region
        ymin = max(0, y - exclude_radius)
        ymax = min(h, y + exclude_radius + 1)
        xmin = max(0, x - exclude_radius)
        xmax = min(w, x + exclude_radius + 1)
        scores[ymin:ymax, xmin:xmax] = -np.inf
        
    return coords

def main():
    try:
        ds = FlowPressureDataset(
            images_dir="data/processed_images",
            pressure_file="data/pressures/ABCpressure.xlsx",
            mode="to20",
        )
    except ValueError:
        interp_ds = FlowPressureInterpolatedDataset(
            images_dir="data/processed_images",
            pressure_file="data/pressures/ABCpressure.xlsx",
            output_sensor_mode="to20",
        )
        ds = FlowPressureDataset(
            images_dir="data/processed_images",
            preloaded_pressures=interp_ds.pressures,
            preloaded_times=interp_ds.frame_times,
            pressure_file="data/pressures/ABCpressure.xlsx",
            mode="to20",
        )
        
    torch.manual_seed(42)
    np.random.seed(42)
    
    train_size = int(0.8 * len(ds))
    test_size = len(ds) - train_size
    train_ds, test_ds = torch.utils.data.random_split(ds, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    
    print(f"Num Train: {len(train_ds)}, Num Test: {len(test_ds)}")
    
    # Collect train images
    train_imgs = []
    for i in range(len(train_ds)):
        img = train_ds[i][1].numpy().squeeze(0)  # 35 x 300
        train_imgs.append(img.flatten())
    
    train_X = np.stack(train_imgs, axis=1) # 10500 x N
    X_mean = np.mean(train_X, axis=1, keepdims=True)
    X_fluct = train_X - X_mean
    
    # PCA
    U, S, Vt = np.linalg.svd(X_fluct, full_matrices=False)
    
    # Mode 1 is U[:, 0]
    mode1 = U[:, 0].reshape(35, 300)
    
    # 10 High absolute value sensors
    high_coords = get_sensor_coords(mode1, 10, maximize=True, exclude_radius=10)
    print(f"High-10 (Red/Blue Patches) Sensor Coordinates (y, x):")
    print(high_coords)
    
    # 10 Low absolute value sensors
    low_coords = get_sensor_coords(mode1, 10, maximize=False, exclude_radius=10)
    print(f"\nLow-10 (Green Regions) Sensor Coordinates (y, x):")
    print(low_coords)
    
    # Evaluate Gappy POD on test set
    K = 5
    U_r = U[:, :K]
    
    import matplotlib.pyplot as plt
    out_dir = Path("outputs/gappy_test_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the mode1 plot with points
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(np.abs(mode1), cmap='viridis', aspect='auto')
    plt.colorbar(im, label="Mode 1 Absolute Magnitude")
    hy, hx = zip(*high_coords)
    ly, lx = zip(*low_coords)
    ax.scatter(hx, hy, c='red', marker='x', label='High-10')
    ax.scatter(lx, ly, c='blue', marker='o', label='Low-10')
    ax.legend(loc='upper right')
    ax.set_title("Unconstrained Sensor Placements on Mode 1")
    plt.tight_layout()
    plt.savefig(out_dir / "mode1_placements.png", dpi=150)
    plt.close()

    def evaluate_sensors(coords, name, prefix):
        flat_indices = [y * 300 + x for y, x in coords]
        M = U_r[flat_indices, :]
        M_pinv = np.linalg.pinv(M)
        
        ssims = []
        psnrs = []
        corrs = []
        
        ex_preds = []
        ex_gts = []

        for i in range(len(test_ds)):
            gt_img_t = test_ds[i][1]
            gt_flat = gt_img_t.numpy().flatten()
            
            y_meas = gt_flat[flat_indices]
            y_mean = X_mean.flatten()[flat_indices]
            
            a = M_pinv @ (y_meas - y_mean)
            x_recon = X_mean.flatten() + U_r @ a
            x_recon = np.clip(x_recon, 0.0, 1.0).astype(np.float32)
            
            pred_t = torch.from_numpy(x_recon.reshape(1, 1, 35, 300))
            gt_t = gt_img_t.unsqueeze(0)
            
            if i < 5:
                ex_preds.append(x_recon.reshape(35, 300))
                ex_gts.append(gt_img_t.numpy().reshape(35, 300))

            ssims.append(ssim(pred_t, gt_t))
            psnr_val = psnr(pred_t, gt_t)
            if psnr_val != float('inf'):
                psnrs.append(psnr_val)
            corrs.append(pearson_corr(pred_t, gt_t))
            
        print(f"\n{name} Sensors Test Set Results:")
        print(f"Mean SSIM: {np.mean(ssims):.4f}")
        print(f"Mean PSNR: {np.mean(psnrs):.2f} dB")
        print(f"Mean Corr: {np.mean(corrs):.4f}")
        
        # Save examples
        fig, axes = plt.subplots(5, 2, figsize=(12, 8))
        for i in range(5):
            axes[i, 0].imshow(ex_gts[i], cmap='gray', aspect='auto')
            axes[i, 1].imshow(ex_preds[i], cmap='gray', aspect='auto')
            axes[i, 0].axis('off')
            axes[i, 1].axis('off')
            if i == 0:
                axes[0, 0].set_title(f"Ground Truth")
                axes[0, 1].set_title(f"{name} Reconstruction")
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefix}_reconstructions.png", dpi=150)
        plt.close()
        
    evaluate_sensors(high_coords, "High-10", "high10")
    evaluate_sensors(low_coords, "Low-10", "low10")

if __name__ == "__main__":
    main()