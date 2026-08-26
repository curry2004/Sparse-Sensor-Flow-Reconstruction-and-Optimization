"""dataset_interpolate.py — Build a Dataset that pairs interpolated pressure fields with Schlieren frames.

Reads image frames from a directory and pressure data from an Excel/CSV file.
Interpolates 3 pressure sensors over a configurable duration to produce per-frame
pressure vectors aligned to frame times.

Two output modes:
  'raw'  -> pressure tensor shaped (1, 1, 3)
  'to20' -> spatially upsample 3 sensors to 20 virtual sensors, shaped (1, 2, 10)
"""

from __future__ import annotations

import os
import glob
import argparse
import warnings
from pathlib import Path
from typing import Tuple, List, Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _find_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Return exactly 3 pressure-sensor column names from *df*.

    Strategy:
      1. Prefer columns named 'p0', 'p1', 'p2' (case-insensitive).
      2. Otherwise pick the first 3 numeric columns that are not 't'.
      3. Raise ``ValueError`` if fewer than 3 numeric columns are available.
    """
    col_lower_map = {c.lower(): c for c in df.columns}

    # Strategy 1 — canonical names
    canonical = ["p0", "p1", "p2"]
    if all(name in col_lower_map for name in canonical):
        return [col_lower_map[name] for name in canonical]

    # Strategy 2 — first 3 numeric columns (excluding 't')
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c.lower() != "t"
    ]
    if len(numeric_cols) < 3:
        raise ValueError(
            f"Need at least 3 numeric sensor columns (found {len(numeric_cols)}): "
            f"columns = {list(df.columns)}"
        )
    return numeric_cols[:3]


def _build_interpolants(
    times: np.ndarray,
    signals: np.ndarray,
    kind: str = "linear",
) -> List[Callable[[np.ndarray], np.ndarray]]:
    """Build a list of ``interp1d`` interpolants, one per sensor column.

    Parameters
    ----------
    times : 1-D array, shape (N,)
        Time values for the raw pressure samples.
    signals : 2-D array, shape (N, n_sensors)
        Raw pressure readings; each column is one sensor.
    kind : str
        Interpolation method ('linear' or 'cubic').

    Returns
    -------
    list of callables
        Each callable maps an array of query times to interpolated pressures.
    """
    n_samples = signals.shape[0]
    if kind == "cubic" and n_samples < 4:
        warnings.warn(
            f"Only {n_samples} pressure samples — falling back from 'cubic' to 'linear' interpolation."
        )
        kind = "linear"

    interpolants: List[Callable] = []
    for col_idx in range(signals.shape[1]):
        fn = interp1d(
            times,
            signals[:, col_idx],
            kind=kind,
            fill_value="extrapolate",
        )
        interpolants.append(fn)
    return interpolants


def _upsample_to20(vec3: np.ndarray) -> np.ndarray:
    """Spatially upsample a 3-element pressure vector to 20 virtual sensors.

    Assumes original sensor normalised positions ``[0.0, 0.5, 1.0]`` and
    target positions ``np.linspace(0, 1, 20)``.

    Parameters
    ----------
    vec3 : 1-D array, shape (3,)

    Returns
    -------
    np.ndarray, shape (20,)
    """
    src_positions = np.array([0.0, 0.5, 1.0])
    dst_positions = np.linspace(0.0, 1.0, 20)
    return np.interp(dst_positions, src_positions, vec3).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class FlowPressureInterpolatedDataset(Dataset):
    """PyTorch Dataset pairing Schlieren frames with interpolated pressure vectors.

    Parameters
    ----------
    images_dir : str | Path
        Directory containing image frame files (png/jpg/bmp/tif).
    pressure_file : str | Path
        Path to an Excel (.xlsx/.xls) or CSV file with pressure data.
    duration_ms : float
        Time span (milliseconds) to interpolate across.
    interp_kind : str
        Interpolation method for ``scipy.interpolate.interp1d`` ('linear' or 'cubic').
    img_size : tuple[int, int]
        Target image size as ``(W, H)`` — default ``(300, 35)`` per paper.
    output_sensor_mode : str
        ``'raw'`` returns pressure shaped ``(1, 1, 3)``;
        ``'to20'`` upsamples to ``(1, 2, 10)``.
    normalize_pressure : bool
        If *True*, min-max scale pressures per sensor to ``[0, 1]``.
    """

    VALID_IMG_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

    def __init__(
        self,
        images_dir: str | Path,
        pressure_file: str | Path,
        duration_ms: float = 10.0,
        interp_kind: str = "linear",
        img_size: Tuple[int, int] = (300, 35),
        output_sensor_mode: str = "raw",
        normalize_pressure: bool = True,
    ) -> None:
        super().__init__()

        self.images_dir = Path(images_dir)
        self.pressure_file = Path(pressure_file)
        self.duration_ms = duration_ms
        self.interp_kind = interp_kind
        self.img_w, self.img_h = img_size
        self.output_sensor_mode = output_sensor_mode.lower()
        self.normalize_pressure = normalize_pressure

        if self.output_sensor_mode not in ("raw", "to20"):
            raise ValueError(
                f"output_sensor_mode must be 'raw' or 'to20', got '{self.output_sensor_mode}'"
            )

        # --- Image paths ---------------------------------------------------
        self.image_paths = self._collect_image_paths()
        if len(self.image_paths) == 0:
            raise ValueError(
                f"No image files found in '{self.images_dir}'. "
                f"Supported extensions: {self.VALID_IMG_EXTENSIONS}"
            )
        self.num_frames = len(self.image_paths)

        # --- Pressure data -------------------------------------------------
        df = self._read_pressure_file()
        sensor_cols = _find_sensor_columns(df)
        raw_times, raw_signals = self._extract_time_and_signals(df, sensor_cols)

        # --- Build interpolation -------------------------------------------
        interpolants = _build_interpolants(raw_times, raw_signals, self.interp_kind)
        self.frame_times = np.linspace(0.0, self.duration_ms, self.num_frames).astype(np.float64)
        interp_matrix = np.column_stack(
            [fn(self.frame_times) for fn in interpolants]
        ).astype(np.float32)  # (num_frames, 3)

        # --- Normalise per sensor ------------------------------------------
        if self.normalize_pressure:
            mins = interp_matrix.min(axis=0, keepdims=True)
            maxs = interp_matrix.max(axis=0, keepdims=True)
            denom = maxs - mins
            denom[denom == 0] = 1.0  # avoid div-by-zero for constant sensor
            interp_matrix = (interp_matrix - mins) / denom

        # --- Reshape to target mode ----------------------------------------
        if self.output_sensor_mode == "raw":
            # (num_frames, 1, 1, 3)
            self.pressures = interp_matrix.reshape(self.num_frames, 1, 1, 3)
        else:
            # Upsample each frame's 3-vector to 20, then reshape to (1, 2, 10)
            upsampled = np.stack(
                [_upsample_to20(interp_matrix[i]) for i in range(self.num_frames)]
            )  # (num_frames, 20)
            self.pressures = upsampled.reshape(self.num_frames, 1, 2, 10)

        # --- Image transform -----------------------------------------------
        self.img_transform = T.Compose([
            T.Resize((self.img_h, self.img_w)),   # (H, W) = (35, 300)
            T.Grayscale(num_output_channels=1),
            T.ToTensor(),                          # -> (1, 35, 300), [0,1]
        ])

        # --- Alignment warning ---------------------------------------------
        num_pressure_rows = len(df)
        if num_pressure_rows != self.num_frames:
            warnings.warn(
                f"Alignment check: {self.num_frames} images vs {num_pressure_rows} "
                f"pressure rows — time interpolation bridges the gap, but verify "
                f"that duration_ms={self.duration_ms} is correct."
            )

        # --- Summary -------------------------------------------------------
        per_sample_shape = self.pressures.shape[1:]
        print(
            f"Found {self.num_frames} images\n"
            f"Read pressure file with {num_pressure_rows} rows and columns {list(df.columns)}\n"
            f"Interpolating from 0.0 ms to {self.duration_ms} ms onto {self.num_frames} frame times\n"
            f"Stored pressures in mode '{self.output_sensor_mode}' with shape per-sample {per_sample_shape}"
        )

    # ----- internal helpers ------------------------------------------------

    def _collect_image_paths(self) -> List[Path]:
        """Glob for image files and return sorted list of paths."""
        paths: List[Path] = []
        for ext in self.VALID_IMG_EXTENSIONS:
            paths.extend(self.images_dir.glob(ext))
        paths.sort(key=lambda p: p.name)
        return paths

    def _read_pressure_file(self) -> pd.DataFrame:
        """Read the pressure file (Excel or CSV) into a DataFrame."""
        suffix = self.pressure_file.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            df = pd.read_excel(self.pressure_file)
        else:
            df = pd.read_csv(self.pressure_file)
        return df

    def _extract_time_and_signals(
        self, df: pd.DataFrame, sensor_cols: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(times, signals)`` arrays from the dataframe.

        * If a column ``'t'`` exists, use it as the time axis (auto-detect
          seconds vs milliseconds).
        * Otherwise generate uniform times spanning ``[0, duration_ms]``.
        """
        raw_signals = df[sensor_cols].to_numpy(dtype=np.float64)
        n_rows = len(df)

        # Detect time column (case-insensitive)
        t_col = None
        for c in df.columns:
            if c.lower() == "t":
                t_col = c
                break

        if t_col is not None:
            raw_times = df[t_col].to_numpy(dtype=np.float64)
            # Auto-detect seconds (max < 0.02 s => likely seconds, convert to ms)
            if raw_times.max() < 0.02:
                warnings.warn(
                    f"Time column '{t_col}' max = {raw_times.max():.6f} — "
                    f"assuming seconds; converting to ms (×1000)."
                )
                raw_times = raw_times * 1000.0
        else:
            raw_times = np.linspace(0.0, self.duration_ms, n_rows)

        return raw_times, raw_signals

    # ----- Dataset interface -----------------------------------------------

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Return ``(pressure_tensor, image_tensor, frame_time_ms)``.

        * pressure_tensor : ``torch.float32``, shape ``(1,1,3)`` or ``(1,2,10)``
        * image_tensor    : ``torch.float32``, shape ``(1,35,300)``
        * frame_time_ms   : ``float``
        """
        # Pressure
        pressure = torch.from_numpy(self.pressures[idx])  # already float32

        # Image
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        img_tensor = self.img_transform(img)  # (1, 35, 300)

        # Time
        frame_time = float(self.frame_times[idx])

        return pressure, img_tensor, frame_time


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Quick sanity test for FlowPressureInterpolatedDataset"
    )
    parser.add_argument("--images", required=True, help="Path to images directory")
    parser.add_argument("--pressures", required=True, help="Path to pressure .xlsx/.csv")
    parser.add_argument(
        "--mode", choices=["raw", "to20"], default="raw",
        help="Output sensor mode (default: raw)"
    )
    parser.add_argument(
        "--duration", type=float, default=10.0,
        help="Duration in ms for interpolation (default: 10.0)"
    )
    args = parser.parse_args()

    ds = FlowPressureInterpolatedDataset(
        images_dir=args.images,
        pressure_file=args.pressures,
        duration_ms=args.duration,
        output_sensor_mode=args.mode,
    )

    # Print first 3 interpolated pressure vectors
    print(f"\nFirst 3 interpolated pressure vectors (frames 0..2):")
    for i in range(min(3, len(ds))):
        p, _, t = ds[i]
        print(f"  frame {i}  t={t:.4f} ms  pressure={p.numpy().flatten()}")

    # Sample shapes
    p0, img0, t0 = ds[0]
    print(f"\nSample shapes: pressure {p0.shape}  image {img0.shape}  frame_time_ms {t0}")

    # --- Unit-test assertions ----------------------------------------------
    assert isinstance(p0, torch.Tensor), "pressure must be a torch.Tensor"
    assert p0.shape[0] == 1, f"expected leading dim 1, got {p0.shape[0]}"
    assert img0.shape == torch.Size([1, 35, 300]), f"unexpected image shape {img0.shape}"
    print(f"PASS: sample shapes {tuple(p0.shape)} {tuple(img0.shape)} frame_time_ms={t0}")

    # --- Save artifacts for visual check -----------------------------------
    out_dir = Path("outputs/figs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save first image as PNG
    from torchvision.utils import save_image
    save_image(img0, str(out_dir / "sample_image.png"))

    # Save first pressure vector
    np.save(str(out_dir / "sample_pressure.npy"), p0.numpy())

    print(f"Saved {out_dir / 'sample_image.png'} and {out_dir / 'sample_pressure.npy'}")


if __name__ == "__main__":
    _cli()
