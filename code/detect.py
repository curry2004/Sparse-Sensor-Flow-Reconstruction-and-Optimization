"""detect.py — Shock-train leading-edge detection on reconstructed images.

Provides multiple methods for locating the shock-train leading edge (xSTLE)
in a single-channel Schlieren-like image.

Main entry point::

    px = detect_leading_edge(image_tensor)   # returns pixel x-coordinate

Methods
-------
``'gradient'``
    Compute column-wise mean intensity, take first-order finite differences,
    and return the column index of the maximum absolute gradient.

``'threshold'``
    Compute column-wise mean intensity, scan left→right, and return the
    first column where intensity drops below ``mean - k * std``.

``'paper'``
    Indirect method inspired by Chen et al. (2022): detect upper/lower wall
    shock-separation points and use the upstream (smaller x) point as xSTLE.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Core detection functions
# ---------------------------------------------------------------------------

def _columnwise_mean(img: np.ndarray) -> np.ndarray:
    """Return column-wise mean intensity.  *img* shape ``(H, W)``."""
    return img.mean(axis=0)  # (W,)


def _to_float_hw(image: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert input image to ``(H, W)`` float array in [0, 1] where possible."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected image shape (H,W) compatible; got {arr.shape}")

    # Normalise robustly for mixed ranges (e.g. 0..255)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _smooth_1d(x: np.ndarray, k: int = 9) -> np.ndarray:
    """Simple moving-average smoothing for noisy column profiles."""
    if k <= 1:
        return x
    k = int(max(1, k))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(x_pad, ker, mode="valid")


def _first_significant_peak(
    profile: np.ndarray,
    guard_cols: int = 6,
    z_thresh: float = 1.0,
) -> Optional[int]:
    """Return first significant local peak index in a 1-D profile.

    The guard region avoids inlet-boundary artifacts near image borders.
    """
    w = len(profile)
    if w < 5:
        return None

    left = max(1, guard_cols)
    right = max(left + 2, w - guard_cols)
    p = profile[left:right]
    if p.size < 3:
        return None

    mu = float(np.mean(p))
    sigma = float(np.std(p)) + 1e-8
    thresh = mu + z_thresh * sigma

    # First local maximum above threshold
    for i in range(1, len(p) - 1):
        if p[i] >= thresh and p[i] >= p[i - 1] and p[i] >= p[i + 1]:
            return int(i + left)

    # If none found, use first index above threshold
    idx = np.where(p >= thresh)[0]
    if len(idx) > 0:
        return int(idx[0] + left)
    return None


def detect_gradient(img: np.ndarray) -> int:
    """Detect leading edge via maximum absolute intensity gradient.

    Parameters
    ----------
    img : ndarray, shape (H, W), values in [0, 1].

    Returns
    -------
    int — pixel x-coordinate (column index) of the detected edge.
    """
    col_mean = _columnwise_mean(img)
    grad = np.abs(np.diff(col_mean))
    return int(np.argmax(grad))


def detect_threshold(
    img: np.ndarray,
    k: float = 1.5,
    direction: str = "left",
) -> int:
    """Detect leading edge via intensity threshold.

    Scans from *direction* and returns the first column where the
    column-mean intensity drops below ``mean - k * std``.

    Parameters
    ----------
    img : ndarray, shape (H, W).
    k : float
        Number of standard deviations below the mean to set threshold.
    direction : str
        ``'left'`` (default) scans left→right; ``'right'`` scans right→left.

    Returns
    -------
    int — pixel x-coordinate.  Returns 0 (or W-1) if no crossing found.
    """
    col_mean = _columnwise_mean(img)

    # Use a running-difference approach:
    # Scan and find the first column whose intensity drops significantly
    # below the running average of previous columns.
    if direction == "left":
        running = col_mean[0]
        for i in range(1, len(col_mean)):
            if col_mean[i] < running - k * col_mean.std():
                return int(i)
            running = 0.9 * running + 0.1 * col_mean[i]  # EMA
        return len(col_mean) - 1  # fallback
    else:
        running = col_mean[-1]
        for i in range(len(col_mean) - 2, -1, -1):
            if col_mean[i] < running - k * col_mean.std():
                return int(i)
            running = 0.9 * running + 0.1 * col_mean[i]
        return 0  # fallback


def detect_paper_indirect(
    img: np.ndarray,
    wall_band_ratio: float = 0.22,
    smooth_k: int = 9,
    guard_cols: int = 6,
    z_thresh: float = 1.0,
) -> int:
    """Paper-style indirect STLE detection from reconstructed flow field.

    Steps:
      1. Compute horizontal gradient magnitude.
      2. Detect shock-separation peaks near upper/lower wall bands.
      3. Use the upstream point (smaller x) as xSTLE.

    Returns
    -------
    int — pixel x-coordinate of inferred xSTLE.
    """
    H, W = img.shape
    band_h = max(2, int(round(H * wall_band_ratio)))

    # Horizontal gradient magnitude (shape -> H x W)
    grad_x = np.abs(np.diff(img, axis=1))
    grad_x = np.pad(grad_x, ((0, 0), (0, 1)), mode="edge")

    upper_profile = grad_x[:band_h, :].mean(axis=0)
    lower_profile = grad_x[H - band_h :, :].mean(axis=0)

    upper_profile = _smooth_1d(upper_profile, k=smooth_k)
    lower_profile = _smooth_1d(lower_profile, k=smooth_k)

    upper_x = _first_significant_peak(upper_profile, guard_cols=guard_cols, z_thresh=z_thresh)
    lower_x = _first_significant_peak(lower_profile, guard_cols=guard_cols, z_thresh=z_thresh)

    if upper_x is not None and lower_x is not None:
        return int(min(upper_x, lower_x))
    if upper_x is not None:
        return int(upper_x)
    if lower_x is not None:
        return int(lower_x)

    # Last-resort fallback for very smooth frames
    edge = detect_gradient(img)
    return int(np.clip(edge, 0, W - 1))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_leading_edge(
    image: torch.Tensor | np.ndarray,
    method: str = "gradient",
    **kwargs,
) -> int:
    """Detect the shock-train leading-edge x-coordinate in *image*.

    Parameters
    ----------
    image : Tensor or ndarray
        Accepts shapes ``(1, H, W)``, ``(H, W)``, or ``(B, 1, H, W)`` (uses
        first sample).  Values should be in [0, 1].
    method : str
        ``'gradient'`` (default) or ``'threshold'``.
    **kwargs
        Forwarded to the chosen detection function.

    Returns
    -------
    int — pixel x-coordinate of the leading edge.
    """
    # Convert to numpy (H, W)
    image = _to_float_hw(image)

    if method == "gradient":
        return detect_gradient(image, **kwargs)
    elif method == "threshold":
        return detect_threshold(image, **kwargs)
    elif method == "paper":
        return detect_paper_indirect(image, **kwargs)
    else:
        raise ValueError(
            f"Unknown detection method '{method}'. Use 'gradient', 'threshold', or 'paper'."
        )


def detect_leading_edge_batch(
    images: torch.Tensor | np.ndarray,
    method: str = "gradient",
    **kwargs,
) -> list[int]:
    """Run ``detect_leading_edge`` on every sample in a batch.

    Parameters
    ----------
    images : shape ``(B, 1, H, W)`` or ``(B, H, W)``

    Returns
    -------
    list of int — one x-coordinate per sample.
    """
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    if images.ndim == 3:
        images = images[:, np.newaxis, :, :]  # (B, 1, H, W)
    return [detect_leading_edge(images[i], method=method, **kwargs) for i in range(images.shape[0])]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== detect.py self-test ===\n")

    # Synthetic image: mostly bright, with a sharp dark region starting at col 150
    H, W = 35, 300
    img = np.ones((H, W), dtype=np.float32) * 0.8
    img[:, 150:] = 0.2  # dark region after column 150

    edge_g = detect_leading_edge(torch.from_numpy(img).unsqueeze(0), method="gradient")
    print(f"Gradient method:  detected edge at pixel {edge_g}  (expected ~149)")
    assert abs(edge_g - 149) <= 2, f"gradient detection off: {edge_g}"

    # Threshold test with a more realistic image (90% bright, 10% dark)
    img2 = np.ones((H, W), dtype=np.float32) * 0.8
    img2[:, 270:] = 0.2  # small dark shock region at right
    edge_t = detect_leading_edge(torch.from_numpy(img2).unsqueeze(0), method="threshold")
    print(f"Threshold method: detected edge at pixel {edge_t}  (expected ~270)")
    assert abs(edge_t - 270) <= 5, f"threshold detection off: {edge_t}"

    # Paper-style indirect method test
    img3 = np.ones((H, W), dtype=np.float32) * 0.8
    img3[:6, 135:] = 0.25   # upper-wall separation-like transition
    img3[-6:, 145:] = 0.25  # lower-wall separation-like transition
    edge_p = detect_leading_edge(torch.from_numpy(img3).unsqueeze(0), method="paper")
    print(f"Paper method: detected edge at pixel {edge_p}  (expected ~135)")
    assert abs(edge_p - 135) <= 6, f"paper detection off: {edge_p}"

    # Batch test
    batch = torch.rand(4, 1, H, W)
    edges = detect_leading_edge_batch(batch)
    assert len(edges) == 4
    print(f"Batch detection:  {edges}")

    print("\n=== all detect tests passed ===")
