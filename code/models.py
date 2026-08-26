"""models.py - CNN architectures for flow-field reconstruction and direct detection.

Architecture follows Chen et al. (2022), *Advances in Aerodynamics* 4:28,
Table 2 and Figs 6 & 13.

Two PyTorch models:
  1) ReconSmall  - maps pressure input -> reconstructed image (B, 1, 35, 300)
     Architecture (to20 mode, Table 2):
       DeConv1 -> DeConv2 -> DeConv3 -> DeConv4 -> Conv1 -> Conv2 -> MaxPool -> Conv3
       -> FC1(6000) -> FC2(10500)
  2) DirectCNN   - same encoder up to FC1; replaces FC2 with FC(1) (Fig. 13)

Supported input modes:
  'raw'  - pressure shape (B, 1, 1, 3)   (3 sensors, adapted architecture)
  'to20' - pressure shape (B, 1, 2, 10)  (20 sensors, paper architecture)

Example::

    from code.models import ReconSmall, DirectCNN
    m  = ReconSmall(mode='to20').to(device)
    out = m(pressures)          # (B, 1, 35, 300)

    md = DirectCNN(mode='to20').to(device)
    pred_px = md(pressures)     # (B,)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Weight initialisation
# ---------------------------------------------------------------------------

def init_weights(m: nn.Module) -> None:
    """Apply Kaiming init to Conv/ConvTranspose layers and Xavier to Linear."""
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# ReconSmall
# ---------------------------------------------------------------------------

class ReconSmall(nn.Module):
    """CNN that maps a pressure vector to a reconstructed Schlieren image.

    For ``mode='to20'`` the architecture exactly reproduces Table 2 of
    Chen et al. (2022):

    +---------+---------------+---------+------+---------------+
    | Layer   | Input size    | Kernel  | ReLU | Output size   |
    +=========+===============+=========+======+===============+
    | Deconv1 | 1 × 2 × 10   | 2 × 2   | Y    | 32 × 4 × 20  |
    | Deconv2 | 32 × 4 × 20  | 2 × 2   | Y    | 16 × 8 × 40  |
    | Deconv3 | 16 × 8 × 40  | 2 × 2   | Y    | 14 × 16 × 80 |
    | Deconv4 | 14 × 16 × 80 | 2 × 2   | Y    | 10 × 32 × 160|
    | Conv1   | 10 × 32 × 160| 3 × 3   | Y    | 8 × 16 × 80  |
    | Conv2   | 8 × 16 × 80  | 3 × 3   | Y    | 20 × 8 × 40  |
    | MaxPool | 20 × 8 × 40  | 2 × 2   | N    | 20 × 4 × 20  |
    | Conv3   | 20 × 4 × 20  | 3 × 3   | Y    | 20 × 4 × 20  |
    | FC1     | 1600          | -       | Y    | 6000          |
    | FC2     | 6000          | -       | N    | 10500         |
    +---------+---------------+---------+------+---------------+

    Parameters
    ----------
    mode : str
        ``'raw'`` expects input ``(B, 1, 1, 3)``; ``'to20'`` expects ``(B, 1, 2, 10)``.
    out_h : int
        Output image height (default 35).
    out_w : int
        Output image width (default 300).
    dropout : float
        Dropout probability between FC layers (default 0.0).
    """

    def __init__(
        self,
        mode: str = "raw",
        out_h: int = 35,
        out_w: int = 300,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mode = mode.lower()
        self.out_h = out_h
        self.out_w = out_w

        if self.mode not in ("raw", "to20"):
            raise ValueError(f"mode must be 'raw' or 'to20', got '{self.mode}'")

        if self.mode == "to20":
            # ---------------------------------------------------------------
            # Paper architecture (Table 2, Fig. 6)
            # Input: (B, 1, 2, 10) - 20 pressure pts on upper/lower walls
            # ---------------------------------------------------------------
            self.features = nn.Sequential(
                # Deconv1: (1, 2, 10) -> (32, 4, 20)
                nn.ConvTranspose2d(1, 32, kernel_size=2, stride=2),
                nn.ReLU(inplace=True),
                # Deconv2: (32, 4, 20) -> (16, 8, 40)
                nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
                nn.ReLU(inplace=True),
                # Deconv3: (16, 8, 40) -> (14, 16, 80)
                nn.ConvTranspose2d(16, 14, kernel_size=2, stride=2),
                nn.ReLU(inplace=True),
                # Deconv4: (14, 16, 80) -> (10, 32, 160)
                nn.ConvTranspose2d(14, 10, kernel_size=2, stride=2),
                nn.ReLU(inplace=True),
                # Conv1: (10, 32, 160) -> (8, 16, 80)
                nn.Conv2d(10, 8, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                # Conv2: (8, 16, 80) -> (20, 8, 40)
                nn.Conv2d(8, 20, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                # MaxPool: (20, 8, 40) -> (20, 4, 20)
                nn.MaxPool2d(kernel_size=2, stride=2),
                # Conv3: (20, 4, 20) -> (20, 4, 20)
                nn.Conv2d(20, 20, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
            )
            self._fc_in = 20 * 4 * 20  # 1600

        else:  # mode == "raw"
            # ---------------------------------------------------------------
            # Adapted architecture for 3-sensor input (B, 1, 1, 3)
            # Uses Conv1d since spatial dims are too small for 2-D deconv
            # ---------------------------------------------------------------
            self.sensor_len: int = 3
            self.features = nn.Sequential(
                nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            self._fc_in = 64 * self.sensor_len  # 192

        # --- FC1 (bridge): features -> 6000, with ReLU ---------------------
        self.fc_bridge = nn.Sequential(
            nn.Linear(self._fc_in, 6000),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
        )

        # --- FC2 (decode head): 6000 -> image pixels (no activation) -------
        self.fc_decode = nn.Linear(6000, out_h * out_w)

        # Initialise weights
        self.apply(init_weights)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape pressure tensor for the feature extractor.

        to20 mode: ensures shape ``(B, 1, 2, 10)`` for Conv2d pathway.
        raw  mode: ensures shape ``(B, 1, 3)``      for Conv1d pathway.
        """
        if self.mode == "to20":
            # Accept (B, 1, 2, 10) / (B, 20) / (B, 1, 20) etc.
            return x.view(x.size(0), 1, 2, 10)
        else:
            # raw - (B, 1, 1, 3) -> (B, 1, 3)
            return x.view(x.size(0), 1, self.sensor_len)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Run input through feature extractor + FC1, returning ``(B, 6000)``."""
        x = self._prepare_input(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)           # flatten
        x = self.fc_bridge(x)               # (B, 6000)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: pressure -> reconstructed image ``(B, 1, H, W)``.

        Parameters
        ----------
        x : Tensor
            Pressure input - ``(B, 1, 1, 3)`` for raw or ``(B, 1, 2, 10)`` for to20.

        Returns
        -------
        Tensor, shape ``(B, 1, out_h, out_w)``
        """
        h = self.encode(x)                  # (B, 6000)
        out = self.fc_decode(h)             # (B, out_h * out_w)
        out = out.view(-1, 1, self.out_h, self.out_w)  # (B, 1, H, W)
        return out


# ---------------------------------------------------------------------------
# DirectCNN  (paper Fig. 13 - fine-tuned model)
# ---------------------------------------------------------------------------

class DirectCNN(ReconSmall):
    """Same encoder as ``ReconSmall``; FC2 outputs scalar pixel coordinate.

    As described in Section 5.2 of Chen et al. (2022): the last fully
    connected layer is changed to output 1 (the predicted xSTLE position
    in pixels) instead of 10 500 (image pixels).

    Parameters
    ----------
    mode : str
        ``'raw'`` or ``'to20'``.
    dropout : float
        Dropout probability between FC layers.
    """

    def __init__(
        self,
        mode: str = "raw",
        dropout: float = 0.0,
    ) -> None:
        # Initialise parent (features + FC1); we will replace FC2
        super().__init__(mode=mode, dropout=dropout)

        # Replace the image-decoding head with a single scalar output
        self.fc_decode = nn.Linear(6000, 1)
        nn.init.xavier_uniform_(self.fc_decode.weight)
        nn.init.zeros_(self.fc_decode.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: pressure -> predicted leading-edge pixel ``(B,)``.

        Parameters
        ----------
        x : Tensor
            Pressure input - same shapes accepted as ``ReconSmall``.

        Returns
        -------
        Tensor, shape ``(B,)``
        """
        h = self.encode(x)                 # (B, 6000)
        out = self.fc_decode(h)             # (B, 1)
        return out.squeeze(1)               # (B,)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_model(
    mode: str = "raw",
    direct: bool = False,
    **kwargs,
) -> nn.Module:
    """Convenience factory for creating the right model.

    Parameters
    ----------
    mode : str
        ``'raw'`` or ``'to20'``.
    direct : bool
        If *True* return ``DirectCNN``; otherwise ``ReconSmall``.
    **kwargs
        Forwarded to the model constructor (e.g. ``dropout=0.1``).
    """
    if direct:
        return DirectCNN(mode=mode, **kwargs)
    return ReconSmall(mode=mode, **kwargs)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== models.py self-test ===\n")

    # ----- ReconSmall / raw ------------------------------------------------
    x_raw = torch.randn(2, 1, 1, 3)
    m_raw = ReconSmall(mode="raw")
    y_raw = m_raw(x_raw)
    assert y_raw.shape == (2, 1, 35, 300), f"raw recon shape mismatch: {y_raw.shape}"
    print(f"[ReconSmall raw]  input {tuple(x_raw.shape)} -> output {tuple(y_raw.shape)}  PASS")

    # ----- ReconSmall / to20 -----------------------------------------------
    x_20 = torch.randn(2, 1, 2, 10)
    m_20 = ReconSmall(mode="to20")
    y_20 = m_20(x_20)
    assert y_20.shape == (2, 1, 35, 300), f"to20 recon shape mismatch: {y_20.shape}"
    print(f"[ReconSmall to20] input {tuple(x_20.shape)} -> output {tuple(y_20.shape)}  PASS")

    # Verify intermediate shapes match Table 2
    _test = torch.randn(1, 1, 2, 10)
    for i, layer in enumerate(m_20.features):
        _test = layer(_test)
        if not isinstance(layer, nn.ReLU):
            print(f"  Layer {i:2d} ({layer.__class__.__name__:20s})  -> {tuple(_test.shape)}")
    flat_dim = _test.numel()
    assert flat_dim == 1600, f"Flattened dim should be 1600, got {flat_dim}"
    print(f"  Flatten dim = {flat_dim}  (matches paper's 20×4×20 = 1600)  PASS")

    # ----- DirectCNN / raw -------------------------------------------------
    md = DirectCNN(mode="raw")
    pd_out = md(torch.randn(4, 1, 1, 3))
    assert pd_out.shape == (4,), f"direct raw shape mismatch: {pd_out.shape}"
    print(f"[DirectCNN  raw]  input (4,1,1,3) -> output {tuple(pd_out.shape)}  PASS")

    # ----- DirectCNN / to20 ------------------------------------------------
    md2 = DirectCNN(mode="to20")
    pd2 = md2(torch.randn(4, 1, 2, 10))
    assert pd2.shape == (4,), f"direct to20 shape mismatch: {pd2.shape}"
    print(f"[DirectCNN  to20] input (4,1,2,10) -> output {tuple(pd2.shape)}  PASS")

    # ----- Factory ---------------------------------------------------------
    mf = get_model(mode="raw", direct=False)
    assert isinstance(mf, ReconSmall)
    mf2 = get_model(mode="raw", direct=True)
    assert isinstance(mf2, DirectCNN)
    print(f"[get_model]       factory works  PASS")

    # ----- Param count -----------------------------------------------------
    n_recon_raw = sum(p.numel() for p in m_raw.parameters())
    n_recon_20 = sum(p.numel() for p in m_20.parameters())
    n_direct_raw = sum(p.numel() for p in md.parameters())
    n_direct_20 = sum(p.numel() for p in md2.parameters())
    print(f"\nParam counts:")
    print(f"  ReconSmall(raw) = {n_recon_raw:>12,}")
    print(f"  ReconSmall(to20)= {n_recon_20:>12,}")
    print(f"  DirectCNN(raw)  = {n_direct_raw:>12,}")
    print(f"  DirectCNN(to20) = {n_direct_20:>12,}")

    print("\n=== all tests passed ===")
