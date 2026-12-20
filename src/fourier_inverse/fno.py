"""2D Fourier Neural Operator (FNO) from scratch and a resolution-sensitive ResCNN baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier integral kernel layer with truncated complex mode multiplication.

    Because weights live in the lowest (modes1, modes2) spatial frequencies rather than pixel
    coordinates, the operator generalizes zero-shot across arbitrary spatial discretizations.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        # Store real & imag parts as plain float32 params for portable serialization/export.
        self.weights1_r = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights1_i = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights2_r = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weights2_i = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))

    @staticmethod
    def _compl_mul2d(
        x: torch.Tensor, w_r: torch.Tensor, w_i: torch.Tensor
    ) -> torch.Tensor:
        w = torch.complex(w_r, w_i)
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            bsz,
            self.out_channels,
            h,
            w // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)

        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            x_ft[:, :, :m1, :m2],
            self.weights1_r[:, :, :m1, :m2],
            self.weights1_i[:, :, :m1, :m2],
        )
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            x_ft[:, :, -m1:, :m2],
            self.weights2_r[:, :, :m1, :m2],
            self.weights2_i[:, :, :m1, :m2],
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNOBlock(nn.Module):
    """Single FNO block: spectral global convolution + pointwise linear skip + GELU."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes)
        self.skip = nn.Conv2d(width, width, kernel_size=1)
        groups = max(g for g in (8, 4, 2, 1) if width % g == 0)
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.spectral(x) + self.skip(x)))


class FNO2d(nn.Module):
    """Zero-shot resolution-invariant 2D Fourier Neural Operator."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 2,
        width: int = 32,
        modes: int = 12,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.modes = modes
        self.n_layers = n_layers

        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, width * 2, kernel_size=1)
        self.proj2 = nn.Conv2d(width * 2, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for blk in self.blocks:
            h = h + blk(h)
        h = F.gelu(self.proj1(h))
        out = self.proj2(h)
        # Channel 0 is RMS wave amplitude (>=0).
        rms = F.softplus(out[:, :1])
        return torch.cat([rms, out[:, 1:]], dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ResCNN2d(nn.Module):
    """Pixel-space residual CNN baseline (demonstrates loss of invariance under grid refinement)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 2,
        width: int = 48,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(width, width, kernel_size=3, padding=1),
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Conv2d(width, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem(x))
        for block in self.layers:
            h = F.gelu(h + block(h))
        out = self.head(h)
        rms = F.softplus(out[:, :1])
        return torch.cat([rms, out[:, 1:]], dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
