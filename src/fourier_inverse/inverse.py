"""Differentiable inverse metamaterial design via backpropagation through FNO2d and exact solver."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from fourier_inverse.solver import (
    WaveSolverConfig,
    build_coord_grid,
    build_input_tensor,
    lens_region_mask,
    simulate_wave,
)


@dataclass(frozen=True)
class InverseDesignSpec:
    """Target focal spots and keep-out suppression zones in normalized [0, 1]^2 coordinates."""

    name: str
    title: str
    focus_points: tuple[tuple[float, float], ...]
    suppress_points: tuple[tuple[float, float], ...] = ()
    spot_sigma: float = 0.055
    steps: int = 160
    lr: float = 0.14
    tv_weight: float = 0.04


def default_specs() -> list[InverseDesignSpec]:
    """Three canonical inverse-designed acoustic/wave metamaterial devices."""
    return [
        InverseDesignSpec(
            name="focus_lens",
            title="Acoustic Focus Lens",
            focus_points=((0.76, 0.50),),
            suppress_points=((0.76, 0.24), (0.76, 0.76)),
            spot_sigma=0.055,
            steps=160,
            lr=0.14,
            tv_weight=0.03,
        ),
        InverseDesignSpec(
            name="beam_splitter",
            title="Dual Beam Splitter",
            focus_points=((0.76, 0.30), (0.76, 0.70)),
            suppress_points=((0.76, 0.50),),
            spot_sigma=0.055,
            steps=180,
            lr=0.16,
            tv_weight=0.025,
        ),
        InverseDesignSpec(
            name="beam_steerer",
            title="Off-Axis Beam Steerer",
            focus_points=((0.76, 0.27),),
            suppress_points=((0.76, 0.54), (0.76, 0.76)),
            spot_sigma=0.055,
            steps=180,
            lr=0.16,
            tv_weight=0.03,
        ),
    ]


def _gaussian_mask(
    n: int, points: tuple[tuple[float, float], ...], sigma: float, device: torch.device
) -> torch.Tensor:
    xx, yy = build_coord_grid(n, device=device)
    acc = torch.zeros(n, n, device=device)
    for px, py in points:
        acc = acc + torch.exp(-0.5 * (((xx - px) / sigma) ** 2 + ((yy - py) / sigma) ** 2))
    return acc.clamp(max=1.0)


def _total_variation(field: torch.Tensor) -> torch.Tensor:
    dx = (field[:, 1:] - field[:, :-1]).abs().mean()
    dy = (field[1:, :] - field[:-1, :]).abs().mean()
    return dx + dy


def design_lens_with_operator(
    model: nn.Module,
    spec: InverseDesignSpec,
    n: int = 32,
    cfg: WaveSolverConfig | None = None,
    device: torch.device | str = "cpu",
    use_exact_solver: bool = False,
) -> dict[str, Any]:
    """Optimize wave-speed lens c(x,y) to match target focal pattern, then verify in true solver."""
    cfg = cfg if cfg is not None else WaveSolverConfig()
    dev = torch.device(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    region = lens_region_mask(n, device=dev)
    focus_w = _gaussian_mask(n, spec.focus_points, spec.spot_sigma, dev)
    suppress_w = (
        _gaussian_mask(n, spec.suppress_points, spec.spot_sigma * 1.15, dev)
        if spec.suppress_points
        else torch.zeros(n, n, device=dev)
    )

    # Parameterize delta c inside the lens slab smoothly in [c_min, c_max].
    torch.manual_seed(0)
    phi = nn.Parameter(0.05 * torch.randn(n, n, device=dev))
    opt = torch.optim.Adam([phi], lr=spec.lr)

    loss_curve: list[float] = []
    t0 = time.perf_counter()

    def build_c() -> torch.Tensor:
        delta = torch.tanh(phi) * 0.45 * region
        return torch.clamp(1.0 + delta, cfg.c_min, cfg.c_max)

    steps = spec.steps if not use_exact_solver else min(spec.steps, 60)
    for _ in range(steps):
        opt.zero_grad()
        c = build_c()
        if use_exact_solver:
            rms = simulate_wave(c.unsqueeze(0), cfg=cfg)["rms_energy"][0]
        else:
            x = build_input_tensor(c.unsqueeze(0))
            rms = model(x)[0, 0]

        focus_e = (rms * focus_w).sum() / focus_w.sum().clamp_min(1e-6)
        supp_e = (
            (rms * suppress_w).sum() / suppress_w.sum().clamp_min(1e-6)
            if spec.suppress_points
            else torch.zeros((), device=dev)
        )
        # Maximize contrast between focal hotspots and suppressed zones with smooth fabrication prior.
        tv = _total_variation(c)
        loss = -focus_e + 0.85 * supp_e + spec.tv_weight * tv
        loss.backward()
        opt.step()
        loss_curve.append(float(loss.item()))

    opt_seconds = time.perf_counter() - t0

    with torch.no_grad():
        c_final = build_c()
        fno_pred = model(build_input_tensor(c_final.unsqueeze(0)))[0, 0]
        true_sim = simulate_wave(c_final.unsqueeze(0), cfg=cfg, record_every=3)
        true_rms = true_sim["rms_energy"][0]
        # Baseline: uniform medium c = 1.0 everywhere.
        uniform_c = torch.ones(1, n, n, device=dev)
        uniform_rms = simulate_wave(uniform_c, cfg=cfg)["rms_energy"][0]

        def spot_score(field: torch.Tensor) -> tuple[float, float, float]:
            fe = float(((field * focus_w).sum() / focus_w.sum().clamp_min(1e-6)).item())
            se = (
                float(((field * suppress_w).sum() / suppress_w.sum().clamp_min(1e-6)).item())
                if spec.suppress_points
                else 1e-6
            )
            return fe, se, fe / max(se, 1e-4)

        uni_f, uni_s, uni_snr = spot_score(uniform_rms)
        fno_f, fno_s, fno_snr = spot_score(fno_pred)
        tru_f, tru_s, tru_snr = spot_score(true_rms)
        surrogate_gap = float(
            (fno_pred - true_rms).norm().item() / true_rms.norm().clamp_min(1e-8).item()
        )

    return {
        "spec": spec.name,
        "title": spec.title,
        "focus_points": [list(p) for p in spec.focus_points],
        "suppress_points": [list(p) for p in spec.suppress_points],
        "c_field": c_final.detach().cpu(),
        "fno_rms": fno_pred.detach().cpu(),
        "true_rms": true_rms.detach().cpu(),
        "uniform_rms": uniform_rms.detach().cpu(),
        "frames": true_sim["frames"],
        "loss_curve": loss_curve,
        "metrics": {
            "opt_seconds": float(opt_seconds),
            "steps": steps,
            "uniform_focus_rms": uni_f,
            "uniform_suppress_rms": uni_s,
            "uniform_contrast": uni_snr,
            "fno_focus_rms": fno_f,
            "fno_suppress_rms": fno_s,
            "fno_contrast": fno_snr,
            "true_focus_rms": tru_f,
            "true_suppress_rms": tru_s,
            "true_contrast": tru_snr,
            "focus_energy_gain": float((tru_f / max(uni_f, 1e-6)) ** 2),
            "contrast_gain": float(tru_snr / max(uni_snr, 1e-6)),
            "surrogate_rel_l2_gap": surrogate_gap,
        },
    }
