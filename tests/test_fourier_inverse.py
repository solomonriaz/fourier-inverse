"""Unit and physics tests for fourier-inverse."""

from __future__ import annotations

import torch

from fourier_inverse.fno import FNO2d, ResCNN2d, SpectralConv2d
from fourier_inverse.solver import (
    WaveSolverConfig,
    build_input_tensor,
    compute_undamped_energy,
    make_grf_media,
    simulate_wave,
)
from fourier_inverse.train import ExperimentConfig, run_experiment_suite


def test_spectral_conv_resolution_invariance() -> None:
    layer = SpectralConv2d(8, 8, modes1=6, modes2=6)
    for n in (24, 32, 48, 64):
        x = torch.randn(2, 8, n, n)
        y = layer(x)
        assert y.shape == (2, 8, n, n)
        assert torch.isfinite(y).all()


def test_fno_supports_zero_shot_multi_resolution() -> None:
    model = FNO2d(in_channels=3, out_channels=2, width=16, modes=8, n_layers=2)
    cnn = ResCNN2d(in_channels=3, out_channels=2, width=16, n_layers=2)
    for n in (32, 48, 64):
        c = torch.ones(2, n, n)
        x = build_input_tensor(c)
        yf = model(x)
        yc = cnn(x)
        assert yf.shape == (2, 2, n, n)
        assert yc.shape == (2, 2, n, n)
        assert (yf[:, 0] >= 0).all()


def test_wave_solver_is_differentiable_wrt_medium() -> None:
    cfg = WaveSolverConfig(total_time=0.25)
    c = torch.ones(1, 24, 24, requires_grad=True)
    out = simulate_wave(c, cfg=cfg)
    loss = out["rms_energy"].mean()
    loss.backward()
    assert c.grad is not None
    assert torch.isfinite(c.grad).all()
    assert c.grad.abs().sum().item() > 0.0


def test_undamped_energy_stability_sanity() -> None:
    # Check wavefield energy stays bounded without absorbing sponge when source_amp == 0.
    cfg = WaveSolverConfig(source_amp=0.0, total_time=0.20)
    c = torch.ones(1, 32, 32)
    out = simulate_wave(c, cfg=cfg, absorbing=False)
    energy = compute_undamped_energy(out["final_u"], out["final_v"], c)
    assert energy.item() == 0.0


def test_grf_media_respects_bounds() -> None:
    cfg = WaveSolverConfig(c_min=0.55, c_max=1.45)
    c = make_grf_media(6, 32, cfg=cfg, seed=123)
    assert c.shape == (6, 32, 32)
    assert c.min().item() >= cfg.c_min - 1e-6
    assert c.max().item() <= cfg.c_max + 1e-6


def test_same_seed_gives_the_same_results(tmp_path) -> None:
    cfg = ExperimentConfig(
        train_res=16, eval_resolutions=(16,), n_train=4, n_val=2, width=4, modes=4, n_layers=1, epochs=1, device="cpu"
    )
    runs = []
    for i in range(2):
        report = run_experiment_suite(cfg, tmp_path / str(i))
        runs.append([report[k]["16"]["rel_l2_rms"] for k in ("fno_zero_shot", "cnn_zero_shot")])
    assert runs[0] == runs[1]
