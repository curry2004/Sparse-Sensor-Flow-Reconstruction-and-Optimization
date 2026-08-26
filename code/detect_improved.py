"""detect_improved.py — Robust shock-train leading-edge detector using OpenCV.

Uses horizontal Sobel gradients, Otsu / percentile thresholding, morphological
cleanup, and contour analysis to locate the shock-train leading edge in
Schlieren-like images.

Example::

    from code.detect_improved import detect_leading_edge_improved
    px = detect_leading_edge_improved(image_array, debug=True)
    print(f"Leading edge at column {px}")

CLI::

    python code/detect_improved.py --image outputs/figs/recon_example.png --debug
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import List, Optional, Sequence

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Conversion helper
# ---------------------------------------------------------------------------

def _to_gray_uint8(img) -> np.ndarray:
    """Convert *img* (numpy array or torch Tensor) to a 2-D uint8 grayscale array.

    Accepted input shapes / types:
      * ``(H, W)`` — grayscale
      * ``(1, H, W)`` or ``(H, W, 1)`` — single-channel with extra dim
      * ``(H, W, 3)`` or ``(3, H, W)`` — colour (converted to gray)
      * ``torch.Tensor`` equivalents of the above
    """
    # Handle torch tensors
    try:
        import torch
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
    except ImportError:
        pass

    arr = np.asarray(img, dtype=np.float64)

    # Squeeze trivial leading/trailing dims
    if arr.ndim == 4:
        arr = arr[0]  # drop batch dim
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3):
            # Channel-first: (C, H, W) -> (H, W, C)
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] == 3:
            # Simple luminance conversion (avoids cv2 colour dependency)
            arr = 0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]

    if arr.ndim != 2:
        raise ValueError(f"Cannot convert shape {img.shape} to 2-D grayscale")

    # Scale [0, 1] floats to [0, 255]
    if arr.max() <= 1.0 and arr.min() >= 0.0:
        arr = arr * 255.0

    return np.clip(arr, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Morphological cleanup
# ---------------------------------------------------------------------------

def _morph_clean(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply opening then closing to remove noise from a binary mask."""
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    return mask


# ---------------------------------------------------------------------------
# Contour helper
# ---------------------------------------------------------------------------

def _first_strong_contour_x(
    mask: np.ndarray,
    min_area: int = 10,
) -> Optional[int]:
    """Return the minimum bounding-box x among contours with area >= *min_area*.

    Returns ``None`` if no qualifying contour is found.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[int] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, _y, _w, _h = cv2.boundingRect(cnt)
        candidates.append(x)
    if candidates:
        return int(min(candidates))
    return None


# ---------------------------------------------------------------------------
# Column-gradient fallback
# ---------------------------------------------------------------------------

def _column_gradient_fallback(
    grad_abs: np.ndarray,
    start_percentile: float = 97.0,
    debug: bool = False,
) -> Optional[int]:
    """Fallback detector: find the first column whose mean gradient exceeds a percentile.

    Progressively lowers the percentile from *start_percentile* down to 80
    if no column qualifies.
    """
    col_profile = grad_abs.mean(axis=0).astype(np.float64)  # (W,)
    pct = start_percentile
    while pct >= 80.0:
        thresh = float(np.percentile(col_profile, pct))
        indices = np.where(col_profile >= thresh)[0]
        if len(indices) > 0:
            result = int(indices[0])
            if debug:
                print(f"  [fallback] percentile={pct:.0f}  thresh={thresh:.2f}  col={result}")
            return result
        pct -= 3.0
    return None


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

def detect_leading_edge_improved(
    img,
    debug: bool = False,
) -> Optional[int]:
    """Detect the shock-train leading-edge column index in *img*.

    Parameters
    ----------
    img : array-like or torch.Tensor
        Single image in any of the accepted shapes (see ``_to_gray_uint8``).
    debug : bool
        If *True*, print internal thresholds and decisions.

    Returns
    -------
    int or None
        Column index (0-based) of the detected leading edge, or ``None``
        if detection fails entirely.
    """
    gray = _to_gray_uint8(img)
    H, W = gray.shape

    if H < 3 or W < 3:
        warnings.warn(f"Image too small ({H}×{W}) for reliable detection")
        return None

    if debug:
        print(f"  [detect] image shape: ({H}, {W})")

    # 1. Gaussian blur -------------------------------------------------------
    k = max(3, (H // 20) | 1)  # ensure odd
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    if debug:
        print(f"  [detect] Gaussian kernel: {k}×{k}")

    # 2. Horizontal Sobel gradient -------------------------------------------
    sobel = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_abs = np.abs(sobel).astype(np.uint8)

    # 3. Binary mask via Otsu -------------------------------------------------
    otsu_thresh, binary = cv2.threshold(grad_abs, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_ratio = binary.sum() / (255.0 * H * W)
    if debug:
        print(f"  [detect] Otsu threshold: {otsu_thresh:.1f}  white_ratio: {white_ratio:.4f}")

    # If Otsu yields too few or too many pixels, use percentile fallback
    if white_ratio < 0.005 or white_ratio > 0.80:
        pct_val = float(np.percentile(grad_abs, 97))
        _, binary = cv2.threshold(grad_abs, int(pct_val), 255, cv2.THRESH_BINARY)
        if debug:
            print(f"  [detect] Otsu unreliable — fallback to 97th-percentile threshold: {pct_val:.1f}")

    # 4. Morphological cleanup ------------------------------------------------
    binary = _morph_clean(binary, kernel_size=3)

    # 5. Upper / lower half contour search ------------------------------------
    mid = H // 2
    min_area = max(10, int(H * W * 0.0005))

    upper_mask = binary[:mid, :]
    lower_mask = binary[mid:, :]

    upper_x = _first_strong_contour_x(upper_mask, min_area)
    lower_x = _first_strong_contour_x(lower_mask, min_area)
    if debug:
        print(f"  [detect] upper_x: {upper_x}  lower_x: {lower_x}  min_area: {min_area}")

    # 6. Final decision -------------------------------------------------------
    if upper_x is not None and lower_x is not None:
        result = min(upper_x, lower_x)
    elif upper_x is not None:
        result = upper_x
    elif lower_x is not None:
        result = lower_x
    else:
        if debug:
            print("  [detect] No contour found — using column-gradient fallback")
        result = _column_gradient_fallback(grad_abs, debug=debug)

    if debug:
        print(f"  [detect] final result: {result}")

    return result


# ---------------------------------------------------------------------------
# Batch wrapper
# ---------------------------------------------------------------------------

def detect_leading_edge_improved_batch(
    imgs: Sequence,
    debug: bool = False,
) -> List[Optional[int]]:
    """Run ``detect_leading_edge_improved`` on every image in *imgs*.

    Parameters
    ----------
    imgs : iterable of array-like images

    Returns
    -------
    list of (int or None) — one result per image.
    """
    return [detect_leading_edge_improved(im, debug=debug) for im in imgs]


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Robust shock-train leading-edge detector (improved)"
    )
    parser.add_argument(
        "--image",
        default="outputs/figs/recon_example.png",
        help="Path to an image file to test (default: outputs/figs/recon_example.png)",
    )
    parser.add_argument("--debug", action="store_true", help="Print internal debug info")
    args = parser.parse_args()

    if os.path.isfile(args.image):
        print(f"Loading image: {args.image}")
        bgr = cv2.imread(args.image)
        if bgr is None:
            print(f"ERROR: could not read {args.image}")
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        px = detect_leading_edge_improved(rgb, debug=args.debug)
        print(f"Detected leading edge at column: {px}")
    else:
        print(f"Image not found at '{args.image}' — running synthetic test\n")
        _run_synthetic_test(debug=args.debug)


def _run_synthetic_test(debug: bool = False) -> None:
    """Generate a synthetic image with a visible vertical shock-like stripe and test."""
    H, W = 35, 300
    # Background: smooth bright gradient with a sharp dark band at x ~ 140
    img = np.ones((H, W), dtype=np.uint8) * 200
    # Add a gentle horizontal gradient
    for c in range(W):
        img[:, c] = int(200 - c * 0.2)
    # Sharp dark stripe (simulates shock front)
    img[:, 138:145] = 40
    # Some noise
    noise = np.random.randint(-10, 10, (H, W), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    print(f"Synthetic image: {H}×{W}, dark stripe at x ∈ [138, 145)")
    px = detect_leading_edge_improved(img, debug=debug)
    print(f"Detected leading edge at column: {px}")

    if px is not None:
        if 130 <= px <= 148:
            print("PASS: detection within expected range [130, 148]")
        else:
            print(f"WARNING: detection at {px} — outside expected range [130, 148]")
    else:
        print("FAIL: detection returned None")

    # Also test with torch tensor input
    try:
        import torch
        t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)  # (1, H, W)
        px_t = detect_leading_edge_improved(t, debug=False)
        print(f"Torch tensor input: detected at {px_t}")
        assert px_t == px, f"Tensor vs numpy mismatch: {px_t} != {px}"
        print("PASS: torch tensor path consistent with numpy path")
    except ImportError:
        print("(torch not available — skipping tensor test)")

    # Batch test
    batch = [img, img, np.ones((H, W), dtype=np.uint8) * 128]
    results = detect_leading_edge_improved_batch(batch, debug=False)
    print(f"Batch test: results = {results}")
    assert len(results) == 3
    print("PASS: batch wrapper works\n")


if __name__ == "__main__":
    _cli()
