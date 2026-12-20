"""Differentiable 2D variable-velocity scalar wave solver with absorbing boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WaveSolverConfig:
    """Physical parameters shared across grid resolutions for resolution-invariant PDE solving."""

    c_min: float = 0.55
    c_max: float = 1.45
    omega: float = 34.0
    total_time: float = 0.85
    cfl: float = 0.32
    source_x: float = 0.14
    source_width: float = 0.025
    beam_y_sigma: float = 0.20
    sponge_width: float = 0.09
    sponge_strength: float = 18.0
    source_amp: float = 28.0


def build_coord_grid(n: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return [n, n] meshgrids (xx, yy) in [0, 1] x [0, 1] with x along axis 1 (columns)."""
    coords = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return xx, yy


def _build_sponge_mask(n: int, cfg: WaveSolverConfig, device: torch.device | str) -> torch.Tensor:
    xx, yy = build_coord_grid(n, device=device)
    w = cfg.sponge_width
    dx = torch.clamp(torch.maximum(w - xx, xx - (1.0 - w)) / w, min=0.0)
    dy = torch.clamp(torch.maximum(w - yy, yy - (1.0 - w)) / w, min=0.0)
    d = torch.maximum(dx, dy)
    return cfg.sponge_strength * (d**2)


def _isotropic_laplacian(u: torch.Tensor, h: float) -> torch.Tensor:
    """2nd-order isotropic 9-point Laplacian stencil (reduces numerical dispersion vs 5-point)."""
    kernel = torch.tensor(
        [[1.0, 4.0, 1.0], [4.0, -20.0, 4.0], [1.0, 4.0, 1.0]],
        device=u.device,
        dtype=u.dtype,
    ).view(1, 1, 3, 3) / (6.0 * h * h)
    u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(u_pad, kernel)


def source_profile(n: int, cfg: WaveSolverConfig, device: torch.device | str = "cpu") -> torch.Tensor:
    """Gaussian-windowed vertical line source emitting a quasi-collimated rightward beam."""
    xx, yy = build_coord_grid(n, device=device)
    sx = torch.exp(-0.5 * ((xx - cfg.source_x) / cfg.source_width) ** 2)
    sy = torch.exp(-0.5 * ((yy - 0.5) / cfg.beam_y_sigma) ** 2)
    return sx * sy


def simulate_wave(
    c_field: torch.Tensor,
    cfg: WaveSolverConfig | None = None,
    record_every: int = 0,
    absorbing: bool = True,
) -> dict[str, torch.Tensor]:
    """Solve d^2u/dt^2 = c(x,y)^2 laplacian(u) - gamma*du/dt + s(x,y,t) via leapfrog integration.

    Args:
        c_field: [B, H, W] positive wave-speed field (H == W).
        cfg: Physical PDE configuration.
        record_every: If > 0, record wavefield frames every `record_every` steps.
        absorbing: Enable quadratic sponge boundary damping.

    Returns:
        Dictionary containing:
            rms_energy: [B, H, W] time-averaged RMS amplitude sqrt(mean_t u^2)
            final_u: [B, H, W] final wavefield u(T)
            final_v: [B, H, W] final velocity du/dt(T)
            frames: optional [T_rec, B, H, W] snapshots when record_every > 0
    """
    cfg = cfg if cfg is not None else WaveSolverConfig()
    if c_field.ndim != 3 or c_field.shape[1] != c_field.shape[2]:
        raise ValueError(f"Expected c_field [B, N, N], got {tuple(c_field.shape)}")
    bsz, n, _ = c_field.shape
    device = c_field.device
    h = 1.0 / (n - 1)
    c_max_step = max(cfg.c_max, float(c_field.detach().max().item()))
    dt = cfg.cfl * h / max(c_max_step, 1e-3)
    n_steps = max(16, int(round(cfg.total_time / dt)))
    dt = cfg.total_time / n_steps

    c2 = (c_field**2).unsqueeze(1)  # [B, 1, N, N]
    gamma = (
        _build_sponge_mask(n, cfg, device).view(1, 1, n, n)
        if absorbing
        else torch.zeros(1, 1, n, n, device=device)
    )
    src = source_profile(n, cfg, device).view(1, 1, n, n)

    u = torch.zeros(bsz, 1, n, n, device=device, dtype=c_field.dtype)
    v = torch.zeros_like(u)
    energy_acc = torch.zeros_like(u)
    frames: list[torch.Tensor] = []

    damp_inv = 1.0 / (1.0 + 0.5 * gamma * dt)
    damp_num = 1.0 - 0.5 * gamma * dt

    for step in range(n_steps):
        t = step * dt
        # Smooth ramp-in envelope avoids high-frequency turn-on ringing.
        ramp = min(1.0, t / 0.08)
        force = cfg.source_amp * ramp * math.sin(cfg.omega * t) * src
        lap = _isotropic_laplacian(u, h)
        acc = c2 * lap + force
        v = (v * damp_num + dt * acc) * damp_inv
        u = u + dt * v
        # Record intensity mostly after the wavefront sweeps across the medium.
        if t >= 0.25 * cfg.total_time:
            energy_acc = energy_acc + u * u
        if record_every > 0 and step % record_every == 0:
            frames.append(u.squeeze(1).detach().cpu())

    n_acc = max(1, sum(1 for s in range(n_steps) if s * dt >= 0.25 * cfg.total_time))
    rms = torch.sqrt(energy_acc / n_acc + 1e-10)
    out = {
        "rms_energy": rms.squeeze(1),
        "final_u": u.squeeze(1),
        "final_v": v.squeeze(1),
    }
    if record_every > 0:
        out["frames"] = torch.stack(frames, dim=0)
    return out


def compute_undamped_energy(u: torch.Tensor, v: torch.Tensor, c_field: torch.Tensor) -> torch.Tensor:
    """Compute discrete Hamiltonian energy 0.5 * integral (v^2 + c^2 |grad u|^2) dx dy."""
    n = u.shape[-1]
    h = 1.0 / (n - 1)
    du_dx = (u[..., :, 2:] - u[..., :, :-2]) / (2.0 * h)
    du_dy = (u[..., 2:, :] - u[..., :-2, :]) / (2.0 * h)
    grad_sq = du_dx[..., 1:-1, :] ** 2 + du_dy[..., :, 1:-1] ** 2
    kin = 0.5 * (v[..., 1:-1, 1:-1] ** 2)
    pot = 0.5 * (c_field[..., 1:-1, 1:-1] ** 2) * grad_sq
    return (kin + pot).sum(dim=(-2, -1)) * (h * h)


def lens_region_mask(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Spatial window [n, n] marking the tunable metamaterial slab x in [0.27, 0.55]."""
    xx, yy = build_coord_grid(n, device=device)
    wx = torch.sigmoid((xx - 0.27) / 0.015) * torch.sigmoid((0.55 - xx) / 0.015)
    wy = torch.sigmoid((yy - 0.14) / 0.025) * torch.sigmoid((0.86 - yy) / 0.025)
    return wx * wy


def make_grf_media(
    n_samples: int,
    n: int,
    cfg: WaveSolverConfig | None = None,
    seed: int = 42,
    device: torch.device | str = "cpu",
    apply_lens_mask: bool = True,
) -> torch.Tensor:
    """Generate smooth random refractive wave-speed fields via Fourier-filtered Gaussian noise.

    Combines multi-scale Gaussian-random-field blobs with occasional structured prism/lens shapes
    so the surrogate generalizes smoothly to both random fields and inverse-designed lenses.
    """
    cfg = cfg if cfg is not None else WaveSolverConfig()
    g = torch.Generator(device="cpu").manual_seed(seed)
    mask = lens_region_mask(n, device="cpu") if apply_lens_mask else torch.ones(n, n)

    ky = torch.fft.fftfreq(n, d=1.0 / n).view(n, 1)
    kx = torch.fft.fftfreq(n, d=1.0 / n).view(1, n)
    k2 = kx**2 + ky**2

    fields: list[torch.Tensor] = []
    xx, yy = build_coord_grid(n, device="cpu")
    for i in range(n_samples):
        if i % 3 == 0:
            # Structured Gaussian lens/scatterer mixture (helps inverse-design coverage).
            n_blobs = int(torch.randint(1, 5, (1,), generator=g).item())
            z = torch.zeros(n, n)
            for _ in range(n_blobs):
                cx = 0.30 + 0.22 * float(torch.rand(1, generator=g).item())
                cy = 0.20 + 0.60 * float(torch.rand(1, generator=g).item())
                sx = 0.04 + 0.08 * float(torch.rand(1, generator=g).item())
                sy = 0.06 + 0.14 * float(torch.rand(1, generator=g).item())
                amp = float(torch.randn(1, generator=g).item()) * 0.95
                z = z + amp * torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        else:
            # Smooth Fourier-filtered GRF with normalized frequency decay tuned to grid size n.
            length_scale = 0.07 + 0.09 * float(torch.rand(1, generator=g).item())
            spec = torch.randn(n, n, generator=g) + 1j * torch.randn(n, n, generator=g)
            filt = torch.exp(-0.5 * (k2 * (length_scale**2) * 8.0))
            z = torch.fft.ifft2(spec * filt).real
            std = z.std().clamp_min(1e-6)
            z = z / std * 1.15

        delta = torch.tanh(z) * 0.45 * mask
        c = torch.clamp(1.0 + delta, cfg.c_min, cfg.c_max)
        fields.append(c)

    return torch.stack(fields, dim=0).to(device)


def build_input_tensor(c_field: torch.Tensor) -> torch.Tensor:
    """Stack resolution-invariant operator inputs: [c(x,y), x, y]."""
    bsz, n, _ = c_field.shape
    xx, yy = build_coord_grid(n, device=c_field.device)
    xx_b = xx.unsqueeze(0).expand(bsz, -1, -1)
    yy_b = yy.unsqueeze(0).expand(bsz, -1, -1)
    return torch.stack([c_field, xx_b, yy_b], dim=1)
