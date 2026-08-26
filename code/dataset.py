"""dataset.py — Generic PyTorch Dataset wrappers for flow-image / pressure pairs.

PHASE 2 — FlowPressureDataset

Wraps either:
  a) pre-interpolated per-frame pressures + images produced by Phase 1, OR
  b) raw images + pressure file (must have matching row counts or preloaded data).

Returns ``(pressure_tensor, image_tensor, label_or_none, frame_time_ms_or_none)``
per sample for training loops.

Example usage::

    from torch.utils.data import DataLoader
    ds = FlowPressureDataset(
        images_dir='data/images',
        pressure_file='data/pressures/ABCpressure.xlsx',
        mode='raw',
    )
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4)
    for pressures, imgs, labels, t in loader:
        # pressures -> (B,1,1,3) torch.float32
        # imgs      -> (B,1,35,300) torch.float32
        # labels    -> (B,) or None
        ...
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Tuple, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _find_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Return exactly 3 pressure-sensor column names from *df*.

    Strategy:
      1. Prefer columns named 'p0', 'p1', 'p2' (case-insensitive).
      2. Otherwise pick the first 3 numeric columns excluding 't' and 'xSTLE'.
      3. Raise ``ValueError`` if fewer than 3 numeric columns are available.
    """
    col_lower_map = {c.lower(): c for c in df.columns}

    # Strategy 1 — canonical names
    canonical = ["p0", "p1", "p2"]
    if all(name in col_lower_map for name in canonical):
        return [col_lower_map[name] for name in canonical]

    # Strategy 2 — first 3 numeric columns (excluding 't' and 'xstle')
    excluded = {"t", "xstle"}
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c.lower() not in excluded
    ]
    if len(numeric_cols) < 3:
        raise ValueError(
            f"Need 3 numeric sensor columns; found {len(numeric_cols)}: "
            f"columns = {list(df.columns)}"
        )
    return numeric_cols[:3]


def _load_image(path: Union[str, Path], transform: T.Compose) -> torch.Tensor:
    """Load an image from *path*, apply *transform*, return tensor ``(1, H, W)``."""
    img = Image.open(path).convert("RGB")
    return transform(img)  # (1, 35, 300) after Grayscale + ToTensor


def _roi_to_pixels(roi, width: int, height: int) -> Tuple[int, int, int, int]:
    """Convert ROI [x0, x1, y0, y1] (normalized or pixels) to valid pixel bounds."""
    x0, x1, y0, y1 = [float(v) for v in roi]

    if max(abs(x0), abs(x1), abs(y0), abs(y1)) <= 1.5:
        px0 = int(round(x0 * width))
        px1 = int(round(x1 * width))
        py0 = int(round(y0 * height))
        py1 = int(round(y1 * height))
    else:
        px0, px1, py0, py1 = int(round(x0)), int(round(x1)), int(round(y0)), int(round(y1))

    px0 = max(0, min(px0, width - 1))
    px1 = max(px0 + 1, min(px1, width))
    py0 = max(0, min(py0, height - 1))
    py1 = max(py0 + 1, min(py1, height))
    return px0, py0, px1, py1


def _crop_image_by_roi(img: Image.Image, roi) -> Image.Image:
    """Crop a PIL image by ROI [x0, x1, y0, y1] if ROI is provided."""
    if roi is None:
        return img
    x0, y0, x1, y1 = _roi_to_pixels(roi, img.width, img.height)
    return img.crop((x0, y0, x1, y1))


def _normalize_pressures(
    pressures: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max normalise *pressures* per sensor to ``[0, 1]``.

    Parameters
    ----------
    pressures : ndarray, shape (N, n_sensors)

    Returns
    -------
    (normalised, mins, maxs) where mins/maxs have shape (1, n_sensors).
    """
    mins = pressures.min(axis=0, keepdims=True)
    maxs = pressures.max(axis=0, keepdims=True)
    denom = maxs - mins
    denom[denom == 0] = 1.0  # avoid div-by-zero for constant sensor
    normalised = (pressures - mins) / denom
    return normalised.astype(np.float32), mins, maxs


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class FlowPressureDataset(Dataset):
    """PyTorch Dataset yielding (pressure, image, label, time) tuples.

    Parameters
    ----------
    images_dir : str | Path | None
        Directory with frame files (sorted lexicographically).
        If *None*, the dataset works in pressure-only mode (no images returned —
        a blank tensor is used instead).
    pressure_file : str | Path | None
        Path to Excel/CSV with sensor columns and optional ``'t'`` / ``'xSTLE'``.
    preloaded_pressures : ndarray | None
        Pre-interpolated pressures, shape ``(N, 3)`` or ``(N, 1, 1, 3)`` or
        ``(N, 20)`` or ``(N, 1, 2, 10)``.
    preloaded_times : ndarray | None
        Frame times aligned to *preloaded_pressures* (for bookkeeping).
    img_size : tuple[int, int]
        ``(W, H)`` — default ``(300, 35)`` per paper.
    normalize_pressure : bool
        If *True*, min-max scale pressures per sensor to ``[0, 1]``.
    mode : str
        ``'raw'`` -> shape ``(1, 1, 3)``  |  ``'to20'`` -> shape ``(1, 2, 10)``.
    mm_per_pixel : float
        Conversion factor for ``pixel_to_mm`` / ``mm_to_pixel``.  Default 1.016.
    """

    VALID_IMG_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

    def __init__(
        self,
        images_dir: Union[str, Path, None] = None,
        pressure_file: Union[str, Path, None] = None,
        preloaded_pressures: Optional[np.ndarray] = None,
        preloaded_times: Optional[np.ndarray] = None,
        img_size: Tuple[int, int] = (300, 35),
        crop_roi: Optional[Tuple[float, float, float, float]] = None,
        normalize_pressure: bool = True,
        mode: str = "raw",
        mm_per_pixel: float = 1.016,
    ) -> None:
        super().__init__()

        self.mode = mode.lower()
        if self.mode not in ("raw", "to20"):
            raise ValueError(f"mode must be 'raw' or 'to20', got '{self.mode}'")

        self.img_w, self.img_h = img_size
        self.crop_roi = crop_roi
        self.normalize_pressure = normalize_pressure
        self.mm_per_pixel = mm_per_pixel
        self._pressure_mins: Optional[np.ndarray] = None
        self._pressure_maxs: Optional[np.ndarray] = None

        # --- Image paths ---------------------------------------------------
        self.image_paths: List[Path] = []
        self._has_images = False
        if images_dir is not None:
            self.image_paths = self._collect_image_paths(Path(images_dir))
            if len(self.image_paths) == 0:
                raise ValueError(f"No images found at {images_dir}")
            self._has_images = True

        # --- Image transform -----------------------------------------------
        self.img_transform = T.Compose([
            T.Resize((self.img_h, self.img_w)),   # (H, W) = (35, 300)
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),                          # -> (1, 35, 300), [0, 1]
        ])

        # --- Labels --------------------------------------------------------
        self.labels: Optional[np.ndarray] = None  # per-frame scalar labels
        self.frame_times: Optional[np.ndarray] = preloaded_times

        # --- Pressure loading ----------------------------------------------
        if preloaded_pressures is not None:
            self._init_from_preloaded(preloaded_pressures)
        elif pressure_file is not None:
            self._init_from_file(Path(pressure_file))
        else:
            raise ValueError(
                "Provide at least one of pressure_file or preloaded_pressures."
            )

        # --- Final shape check & summary -----------------------------------
        expected_shape = (1, 1, 3) if self.mode == "raw" else (1, 2, 10)
        if self.pressures.shape[1:] != expected_shape:
            raise ValueError(
                f"Internal error: expected per-sample pressure shape {expected_shape}, "
                f"got {self.pressures.shape[1:]}"
            )

        print(
            f"FlowPressureDataset ready: {self.n_frames} samples, "
            f"mode='{self.mode}', pressure_shape={self.pressures.shape[1:]}, "
            f"has_images={self._has_images}, has_labels={self.labels is not None}"
        )

    # ---- initialisation helpers -------------------------------------------

    def _collect_image_paths(self, images_dir: Path) -> List[Path]:
        """Glob for image files and return sorted list of paths."""
        paths: List[Path] = []
        for ext in self.VALID_IMG_EXTENSIONS:
            paths.extend(images_dir.glob(ext))
        paths.sort(key=lambda p: p.name)
        return paths

    def _init_from_preloaded(self, arr: np.ndarray) -> None:
        """Initialise pressures from a pre-computed numpy array."""
        arr = np.asarray(arr, dtype=np.float32)

        # Flatten to 2-D (N, n_features) for normalisation
        if arr.ndim == 4:
            # e.g. (N, 1, 1, 3) or (N, 1, 2, 10)
            n = arr.shape[0]
            flat = arr.reshape(n, -1)
        elif arr.ndim == 2:
            flat = arr
            n = arr.shape[0]
        elif arr.ndim == 3:
            # e.g. (1, 1, 3) — single sample without batch dim
            arr = arr[np.newaxis, ...]
            n = 1
            flat = arr.reshape(n, -1)
        else:
            raise ValueError(
                f"preloaded_pressures must be 2-D, 3-D, or 4-D; got shape {arr.shape}"
            )

        self.n_frames = n

        # Validate against image count if images were loaded
        if self._has_images and len(self.image_paths) != self.n_frames:
            warnings.warn(
                f"preloaded_pressures has {self.n_frames} frames but found "
                f"{len(self.image_paths)} images — using min of both."
            )
            self.n_frames = min(self.n_frames, len(self.image_paths))
            flat = flat[: self.n_frames]
            self.image_paths = self.image_paths[: self.n_frames]

        # Normalise
        if self.normalize_pressure:
            flat, self._pressure_mins, self._pressure_maxs = _normalize_pressures(flat)

        # Reshape to target mode
        if self.mode == "raw":
            if flat.shape[1] == 3:
                self.pressures = flat.reshape(self.n_frames, 1, 1, 3)
            else:
                # Already in full shape — try to pass through
                self.pressures = arr[: self.n_frames]
        else:
            if flat.shape[1] == 20:
                self.pressures = flat.reshape(self.n_frames, 1, 2, 10)
            elif flat.shape[1] == 3:
                # Upsample 3 → 20 then reshape
                from code.dataset_interpolate import _upsample_to20
                up = np.stack([_upsample_to20(flat[i]) for i in range(self.n_frames)])
                self.pressures = up.reshape(self.n_frames, 1, 2, 10)
            else:
                self.pressures = arr[: self.n_frames]

    def _init_from_file(self, pressure_file: Path) -> None:
        """Load pressures (and optional labels) from an Excel/CSV file."""
        suffix = pressure_file.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            df = pd.read_excel(pressure_file)
        else:
            df = pd.read_csv(pressure_file)

        sensor_cols = _find_sensor_columns(df)
        raw_signals = df[sensor_cols].to_numpy(dtype=np.float32)
        n_rows = len(df)

        # Check row / image alignment
        if self._has_images:
            n_imgs = len(self.image_paths)
            if n_rows != n_imgs:
                raise ValueError(
                    f"Pressure rows ({n_rows}) != images ({n_imgs}). "
                    f"Run dataset_interpolate.py to create per-frame pressures "
                    f"or pass preloaded_pressures."
                )
            self.n_frames = n_imgs
        else:
            self.n_frames = n_rows

        # Optional time column
        t_col = None
        for c in df.columns:
            if c.lower() == "t":
                t_col = c
                break
        if t_col is not None:
            self.frame_times = df[t_col].to_numpy(dtype=np.float64)

        # Optional label column 'xSTLE'
        label_col = None
        for c in df.columns:
            if c.lower() == "xstle":
                label_col = c
                break
        if label_col is not None:
            labels = df[label_col].to_numpy(dtype=np.float32)
            # If max > 1000 assume mm → convert to pixels
            if labels.max() > 1000:
                warnings.warn(
                    f"Label column '{label_col}' max = {labels.max():.1f} — "
                    f"assuming mm; converting to pixels (÷ {self.mm_per_pixel})."
                )
                labels = labels / self.mm_per_pixel
            self.labels = labels[: self.n_frames]

        # Normalise
        flat = raw_signals[: self.n_frames]
        if self.normalize_pressure:
            flat, self._pressure_mins, self._pressure_maxs = _normalize_pressures(flat)

        # Reshape
        if self.mode == "raw":
            self.pressures = flat.reshape(self.n_frames, 1, 1, 3)
        else:
            from code.dataset_interpolate import _upsample_to20
            up = np.stack([_upsample_to20(flat[i]) for i in range(self.n_frames)])
            self.pressures = up.reshape(self.n_frames, 1, 2, 10)

    # ---- Dataset interface ------------------------------------------------

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(pressure_tensor, image_tensor, label, frame_time)``.

        * pressure_tensor : ``torch.float32``, shape ``(1,1,3)`` or ``(1,2,10)``
        * image_tensor    : ``torch.float32``, shape ``(1,35,300)``
        * label           : ``torch.float32`` scalar (NaN if no label)
        * frame_time      : ``torch.float32`` scalar (NaN if no time)
        """
        # Pressure
        pressure = torch.from_numpy(self.pressures[idx])

        # Image
        if self._has_images:
            img = Image.open(self.image_paths[idx]).convert("RGB")
            img = _crop_image_by_roi(img, self.crop_roi)
            img_tensor = self.img_transform(img)
        else:
            img_tensor = torch.zeros(1, self.img_h, self.img_w, dtype=torch.float32)

        # Label — use NaN as sentinel when no labels available
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.float32)
        else:
            label = torch.tensor(float("nan"), dtype=torch.float32)

        # Time — use NaN as sentinel when no times available
        if self.frame_times is not None and idx < len(self.frame_times):
            frame_time = torch.tensor(float(self.frame_times[idx]), dtype=torch.float32)
        else:
            frame_time = torch.tensor(float("nan"), dtype=torch.float32)

        return pressure, img_tensor, label, frame_time

    # ---- Utility methods --------------------------------------------------

    def get_pressure_scaler(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ``(mins, maxs)`` used for normalisation (or ``None`` if not normalised)."""
        return self._pressure_mins, self._pressure_maxs

    def pixel_to_mm(self, px: float) -> float:
        """Convert a pixel coordinate to millimetres."""
        return px * self.mm_per_pixel

    def mm_to_pixel(self, mm: float) -> float:
        """Convert millimetres to a pixel coordinate."""
        return mm / self.mm_per_pixel


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=== FlowPressureDataset self-test ===\n")

    # Test 1 — preloaded pressures (no images)
    sample_path = Path("outputs/figs/sample_pressure.npy")
    if sample_path.exists():
        print("[Test 1] Loading from preloaded sample_pressure.npy ...")
        p_arr = np.load(str(sample_path))
        ds = FlowPressureDataset(preloaded_pressures=p_arr, mode="raw")
        p, img, label, t = ds[0]
        assert isinstance(p, torch.Tensor), "pressure must be a torch.Tensor"
        assert p.shape[0] == 1 and p.dtype == torch.float32
        assert img.shape == (1, 35, 300), f"unexpected image shape {img.shape}"
        print(f"  PASS: shapes pressure={tuple(p.shape)} image={tuple(img.shape)}\n")
    else:
        print(f"[Test 1] Skipped — {sample_path} not found. Run Phase 1 first.\n")

    # Test 2 — images + pressure file
    img_dir = Path("data/images")
    pf = Path("data/pressures/ABCpressure.xlsx")
    if img_dir.exists() and any(img_dir.iterdir()) and pf.exists():
        print("[Test 2] Loading from images + pressure file ...")
        try:
            ds2 = FlowPressureDataset(
                images_dir=str(img_dir),
                pressure_file=str(pf),
                mode="raw",
            )
            p2, img2, lbl2, t2 = ds2[0]
            print(
                f"  PASS: shapes pressure={tuple(p2.shape)} image={tuple(img2.shape)} "
                f"label={lbl2} time={t2}\n"
            )
        except ValueError as exc:
            print(f"  Expected error (row mismatch): {exc}\n")
    else:
        print("[Test 2] Skipped — images or pressure file not found.\n")

    print("=== done ===")
