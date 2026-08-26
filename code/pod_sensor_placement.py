import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import qr

def main():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(".").resolve()))
    from code.dataset import FlowPressureDataset
    from code.dataset_interpolate import FlowPressureInterpolatedDataset

    interp_ds = FlowPressureInterpolatedDataset(
        images_dir="data/processed_images",
        pressure_file="data/pressures/ABCpressure.xlsx",
        output_sensor_mode="to20",
    )
    ds = FlowPressureDataset(
        images_dir="data/processed_images",
        preloaded_pressures=interp_ds.pressures,
        preloaded_times=interp_ds.frame_times,
        mode="to20",
    )

    imgs = [ds[i][1].numpy().squeeze(0) for i in range(len(ds))]
    X = np.stack(imgs, axis=0)
    
    X_flat = X.reshape(201, 10500).T
    
    X_mean = np.mean(X_flat, axis=1, keepdims=True)
    X_fluct = X_flat - X_mean
    
    U, S, Vt = np.linalg.svd(X_fluct, full_matrices=False)
    
    eigenvalues = S ** 2
    total_energy = np.sum(eigenvalues)
    
    individual_energy = (eigenvalues[:5] / total_energy) * 100
    cumulative_energy = np.cumsum(individual_energy)
    
    print("Mode | Individual Energy (%) | Cumulative Energy (%)")
    for i in range(5):
        print(f"{i+1:4d} | {individual_energy[i]:19.2f} | {cumulative_energy[i]:21.2f}")
    
    U_r = U[:, :5]
    
    top_indices = np.arange(0, 300)
    bottom_indices = np.arange(34 * 300, 35 * 300)
    wall_indices = np.concatenate([top_indices, bottom_indices])
    
    U_wall = U_r[wall_indices, :]
    
    _, _, P = qr(U_wall.T, pivoting=True)
    
    sensor_counts = [20, 14, 10, 8, 6, 4, 3]
    optimal_sensors = {}
    
    for n in sensor_counts:
        n_indices = P[:n]
        global_indices = wall_indices[n_indices]
        coords = [(idx // 300, idx % 300) for idx in global_indices]
        optimal_sensors[n] = coords
        print(f"\n{n} Sensors Optimal Coordinates (y, x):")
        print(coords)
    
    fig_modes, axes_modes = plt.subplots(7, 1, figsize=(10, 12))
    idx = 100
    orig_img = X_flat[:, idx].reshape(35, 300)
    axes_modes[0].imshow(orig_img, cmap='gray', aspect='auto')
    axes_modes[0].set_title(f"Original Dataset Image (Snapshot {idx})")
    axes_modes[0].axis('off')
    
    recon_flat = X_mean.flatten() + U[:, :5] @ (U[:, :5].T @ X_fluct[:, idx])
    recon_img = recon_flat.reshape(35, 300)
    axes_modes[1].imshow(recon_img, cmap='gray', aspect='auto')
    axes_modes[1].set_title("PCA Reconstruction (Leading 5 Modes)")
    axes_modes[1].axis('off')
    
    for i in range(5):
        mode_img = U[:, i].reshape(35, 300)
        axes_modes[i+2].imshow(mode_img, cmap='jet', aspect='auto')
        axes_modes[i+2].set_title(f"Mode {i+1}")
        axes_modes[i+2].axis('off')
    plt.tight_layout()
    plt.savefig('eigen_modes.png', dpi=150)
    plt.close()
    
    cum_energy_50 = np.cumsum((eigenvalues[:50] / total_energy) * 100)
    plt.figure()
    plt.plot(range(1, 51), cum_energy_50, marker='o')
    plt.title("Cumulative Energy of first 50 modes")
    plt.xlabel("Mode")
    plt.ylabel("Cumulative Energy (%)")
    plt.grid(True)
    plt.savefig('cumulative_energy_50.png', dpi=150)
    plt.close()
    
    fig_sensors, axes_sensors = plt.subplots(2, 1, figsize=(10, 6))
    mean_img = X_mean.reshape(35, 300)
    
    for idx, n in enumerate([8, 10]):
        ax = axes_sensors[idx]
        ax.imshow(mean_img, cmap='gray', aspect='auto')
        coords = optimal_sensors[n]
        
        top_xs = [c[1] for c in coords if c[0] == 0]
        top_ys = [c[0] for c in coords if c[0] == 0]
        bottom_xs = [c[1] for c in coords if c[0] == 34]
        bottom_ys = [c[0] for c in coords if c[0] == 34]
        
        ax.scatter(top_xs, top_ys, color='red', marker='v', label='Top Wall')
        ax.scatter(bottom_xs, bottom_ys, color='blue', marker='^', label='Bottom Wall')
        ax.set_title(f"Optimal Sensor Placement - {n} Sensors")
        ax.legend(loc='upper right')
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig('sensor_placement_8_10.png', dpi=150)
    plt.close()

if __name__ == "__main__":
    main()
