"""Training, zero-shot super-resolution evaluation, ablations, and inverse design benchmarks."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from fourier_inverse.fno import FNO2d, ResCNN2d
from fourier_inverse.inverse import default_specs, design_lens_with_operator
from fourier_inverse.solver import (
    WaveSolverConfig,
    build_input_tensor,
    make_grf_media,
    simulate_wave,
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for fourier-inverse training and benchmark suite."""

    train_res: int = 32
    eval_resolutions: tuple[int, ...] = (32, 48, 64)
    n_train: int = 240
    n_val: int = 48
    n_eval_hi: int = 24
    width: int = 28
    modes: int = 10
    n_layers: int = 4
    epochs: int = 55
    batch_size: int = 24
    lr: float = 3e-3
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_resolutions"] = list(self.eval_resolutions)
        return d


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = (pred - target).flatten(1).norm(dim=1)
    den = target.flatten(1).norm(dim=1).clamp_min(1e-8)
    return float((num / den).mean().item())


def _generate_split(
    n_samples: int, res: int, solver_cfg: WaveSolverConfig, seed: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    c_fields = make_grf_media(n_samples, res, cfg=solver_cfg, seed=seed)
    t0 = time.perf_counter()
    # Chunked simulation keeps CPU memory low on higher resolutions.
    rms_list, u_list = [], []
    bs = 24 if res <= 48 else 8
    for i in range(0, n_samples, bs):
        out = simulate_wave(c_fields[i : i + bs], cfg=solver_cfg)
        rms_list.append(out["rms_energy"])
        u_list.append(out["final_u"])
    dt = time.perf_counter() - t0
    rms = torch.cat(rms_list, dim=0)
    final_u = torch.cat(u_list, dim=0)
    x = build_input_tensor(c_fields)
    y = torch.stack([rms, final_u], dim=1)
    return x, y, dt


def train_operator(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> tuple[nn.Module, list[dict[str, float]], float]:
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)

    def build_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_rms = F.mse_loss(pred[:, 0], target[:, 0])
        loss_u = F.mse_loss(pred[:, 1], target[:, 1])
        rel = (pred - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1).clamp_min(1e-6)
        return 2.0 * loss_rms + 0.5 * loss_u + 0.25 * rel.mean()

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    # Rescale targets to O(1) dynamic range so initial network outputs match physical wave scale.
    scale_rms = float(train_y[:, :1].std().clamp_min(1e-4).item())
    scale_u = float(train_y[:, 1:].std().clamp_min(1e-4).item())
    scales = torch.tensor([scale_rms, scale_u], device=device).view(1, 2, 1, 1)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in loader:
            bx, by_n = bx.to(device), by.to(device) / scales
            opt.zero_grad()
            pred_n = model(bx)
            loss = build_loss(pred_n, by_n)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * bx.shape[0]
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp = (model(val_x.to(device)) * scales).cpu()
                e_rms = relative_l2_error(vp[:, :1], val_y[:, :1])
                e_all = relative_l2_error(vp, val_y)
            history.append(
                {
                    "epoch": float(ep),
                    "train_loss": tr_loss / train_x.shape[0],
                    "val_rel_l2_rms": e_rms,
                    "val_rel_l2_all": e_all,
                }
            )
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(
                    f"  ep {ep:3d}/{epochs} | val_rel_l2_rms={e_rms*100:.2f}% | "
                    f"val_all={e_all*100:.2f}% | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    class _ScaledOperator(nn.Module):
        def __init__(self, core: nn.Module, s: torch.Tensor) -> None:
            super().__init__()
            self.core = core
            self.register_buffer("out_scale", s.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.core(x) * self.out_scale

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.core.parameters())

    return _ScaledOperator(model, scales).to(device), history, time.perf_counter() - t0


@torch.no_grad()
def evaluate_across_resolutions(
    model: nn.Module,
    eval_sets: dict[int, tuple[torch.Tensor, torch.Tensor, float]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    model.eval()
    results: dict[str, dict[str, float]] = {}
    for res, (x, y, solver_sec) in eval_sets.items():
        t0 = time.perf_counter()
        pred = model(x.to(device)).cpu()
        inf_sec = time.perf_counter() - t0
        results[str(res)] = {
            "rel_l2_rms": relative_l2_error(pred[:, :1], y[:, :1]),
            "rel_l2_phase": relative_l2_error(pred[:, 1:], y[:, 1:]),
            "rel_l2_all": relative_l2_error(pred, y),
            "solver_seconds": float(solver_sec),
            "operator_seconds": float(inf_sec),
            "speedup": float(solver_sec / max(inf_sec, 1e-6)),
        }
    return results


def run_experiment_suite(
    cfg: ExperimentConfig | None = None,
    out_dir: Path | str = "artifacts",
) -> dict[str, Any]:
    cfg = cfg if cfg is not None else ExperimentConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)  # the first network is built before train_operator sets the seed
    device = resolve_device(cfg.device)
    solver_cfg = WaveSolverConfig()

    print(f"[fourier-inverse] Generating PDE datasets (train {cfg.train_res}x{cfg.train_res})...")
    train_x, train_y, _ = _generate_split(cfg.n_train, cfg.train_res, solver_cfg, seed=cfg.seed)
    eval_sets: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for res in cfg.eval_resolutions:
        cnt = cfg.n_val if res == cfg.train_res else cfg.n_eval_hi
        eval_sets[res] = _generate_split(cnt, res, solver_cfg, seed=cfg.seed + 1000 + res)

    val_x, val_y, _ = eval_sets[cfg.train_res]

    print("[fourier-inverse] Training hero FNO2d operator...")
    fno = FNO2d(in_channels=3, out_channels=2, width=cfg.width, modes=cfg.modes, n_layers=cfg.n_layers)
    fno, fno_hist, fno_train_s = train_operator(
        fno, train_x, train_y, val_x, val_y, cfg.epochs, cfg.batch_size, cfg.lr, device, cfg.seed
    )
    fno_res = evaluate_across_resolutions(fno, eval_sets, device)

    print("[fourier-inverse] Training ResCNN2d baseline (same training grid)...")
    cnn = ResCNN2d(in_channels=3, out_channels=2, width=32, n_layers=4)
    cnn, cnn_hist, cnn_train_s = train_operator(
        cnn, train_x, train_y, val_x, val_y, max(25, cfg.epochs - 10), cfg.batch_size, cfg.lr, device, cfg.seed
    )
    cnn_res = evaluate_across_resolutions(cnn, eval_sets, device)

    print("[fourier-inverse] Running spectral mode ablation (modes=4,8,12,16)...")
    mode_ablation: list[dict[str, Any]] = []
    for m in (4, 8, 12, 16):
        mod = FNO2d(in_channels=3, out_channels=2, width=cfg.width, modes=m, n_layers=cfg.n_layers)
        mod, _, t_s = train_operator(
            mod,
            train_x,
            train_y,
            val_x,
            val_y,
            max(20, cfg.epochs // 2),
            cfg.batch_size,
            cfg.lr,
            device,
            cfg.seed,
        )
        m_res = evaluate_across_resolutions(mod, eval_sets, device)
        mode_ablation.append(
            {
                "modes": m,
                "params": mod.count_parameters(),
                "train_seconds": float(t_s),
                "eval": m_res,
            }
        )

    print("[fourier-inverse] Running differentiable inverse metamaterial design (3 devices)...")
    designs: list[dict[str, Any]] = []
    design_payload: dict[str, np.ndarray] = {}
    for spec in default_specs():
        res = design_lens_with_operator(fno, spec, n=cfg.train_res, cfg=solver_cfg, device=device)
        designs.append(
            {
                "name": res["spec"],
                "title": res["title"],
                "focus_points": res["focus_points"],
                "suppress_points": res["suppress_points"],
                "metrics": res["metrics"],
            }
        )
        design_payload[f"{res['spec']}_c"] = res["c_field"].numpy()
        design_payload[f"{res['spec']}_fno"] = res["fno_rms"].numpy()
        design_payload[f"{res['spec']}_true"] = res["true_rms"].numpy()
        design_payload[f"{res['spec']}_uniform"] = res["uniform_rms"].numpy()
        design_payload[f"{res['spec']}_frames"] = res["frames"].numpy()
        design_payload[f"{res['spec']}_loss"] = np.asarray(res["loss_curve"], dtype=np.float32)

    # Save sample super-res comparison at highest eval resolution.
    hi_res = max(cfg.eval_resolutions)
    hx, hy, _ = eval_sets[hi_res]
    with torch.no_grad():
        fno_hi_pred = fno(hx[:1].to(device)).cpu()[0, 0].numpy()
        cnn_hi_pred = cnn(hx[:1].to(device)).cpu()[0, 0].numpy()
    design_payload["superres_c"] = hx[0, 0].numpy()
    design_payload["superres_gt"] = hy[0, 0].numpy()
    design_payload["superres_fno"] = fno_hi_pred
    design_payload["superres_cnn"] = cnn_hi_pred

    # Also benchmark direct exact-solver adjoint inverse design speed on Focus Lens (10 steps proxy -> full).
    direct_spec = default_specs()[0]
    direct_res = design_lens_with_operator(
        fno, direct_spec, n=cfg.train_res, cfg=solver_cfg, device=device, use_exact_solver=True
    )
    design_payload["direct_focus_true"] = direct_res["true_rms"].numpy()

    torch.save(
        {
            "cfg": cfg.to_dict(),
            "fno_state": fno.state_dict(),
            "fno_params": fno.count_parameters(),
        },
        out / "fno2d.pt",
    )
    np.savez_compressed(out / "arrays.npz", **design_payload)

    report = {
        "cfg": cfg.to_dict(),
        "solver_cfg": asdict(solver_cfg),
        "fno_params": fno.count_parameters(),
        "cnn_params": cnn.count_parameters(),
        "fno_train_seconds": float(fno_train_s),
        "cnn_train_seconds": float(cnn_train_s),
        "fno_history": fno_hist,
        "cnn_history": cnn_hist,
        "fno_zero_shot": fno_res,
        "cnn_zero_shot": cnn_res,
        "mode_ablation": mode_ablation,
        "inverse_designs": designs,
        "direct_solver_focus_benchmark": direct_res["metrics"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
