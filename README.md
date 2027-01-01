# fourier-inverse

**A neural network that predicts how waves move, then designs lenses that focus, split and steer them.**

The network learns from a wave simulator. It trains on a 32×32 grid and is then tested on 48×48 and 64×64 grids it never saw. Because it is differentiable, it can also work backward from the wave you want to the lens that makes it. Every design is checked in the original simulator.

To try it, download [`demo/index.html`](demo/index.html) and open it in a browser. You can draw your own lenses.

![CI](https://github.com/solomonriaz/fourier-inverse/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-39d0d8.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3fb950.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-f778ba.svg)

<p align="center">
  <img src="artifacts/wave_inverse_design.gif" alt="Inverse-designed dual beam splitter wave propagation" width="90%" />
</p>

---

## Highlights

- **Differentiable 2D Wave Solver** ([`solver.py`](src/fourier_inverse/solver.py)): Pure-PyTorch leapfrog integrator for the heterogeneous scalar wave equation with a 9-point isotropic Laplacian stencil (low numerical dispersion), quadratic sponge absorbing boundaries, and CFL-scaled time stepping across arbitrary resolutions.
- **From-Scratch FNO-2D** ([`fno.py`](src/fourier_inverse/fno.py)): Custom complex-mode [`SpectralConv2d`](src/fourier_inverse/fno.py) layers operating strictly on the lowest truncated Fourier modes with `GroupNorm` residual blocks and physical-unit output scaling (`_ScaledOperator`).
- **Differentiable Inverse Design** ([`inverse.py`](src/fourier_inverse/inverse.py)): Optimizes bounded refractive wave-speed slabs $c(x, y) \in [0.55, 1.45]$ with total-variation (TV) smoothness regularization to synthesize three iconic devices (**Focus Lens**, **Dual Beam Splitter**, **Off-Axis Beam Steerer**), verified against uniform media and the exact solver.
- **Zero-Dependency Interactive Sandbox** ([`demo/index.html`](demo/index.html)): Live browser 2D wave-optics simulator preloaded with the **real inverse-designed refractive fields** exported from PyTorch, plus interactive fast/slow/erase brushes and frequency control so you can sculpt your own lenses in real time.

---

## Architecture

```mermaid
flowchart LR
    C["Wave-Speed Field c(x,y)<br/>+ Coords (x, y)"] --> LIFT["1x1 Lift Conv"]
    LIFT --> B1["FNO Block 1..4<br/>SpectralConv2d + 1x1 Skip + GroupNorm + GELU"]
    B1 --> PROJ["Projection Head<br/>+ Softplus RMS & Physical Scale"]
    PROJ --> OUT["Predicted Wavefields<br/>[RMS Energy E(x,y), Phase u(x,y,T)]"]
    OUT --> INV["Inverse Design Loss<br/>-Focus + Suppress + TV(c)"]
    INV -. "Backprop wrt c(x,y)" .-> C
    C --> PDE["Exact Leapfrog PDE Solver<br/>(Ground-Truth Verification)"]
```

The underlying physical system is the 2D variable-velocity scalar wave equation:

$$\frac{\partial^2 u}{\partial t^2} = c(x, y)^2 \nabla^2 u - \gamma(x, y)\frac{\partial u}{\partial t} + s(x, y, t)$$

with $E(x, y) = \sqrt{\frac{1}{T - t_0} \int_{t_0}^{T} u(x, y, t)^2 \, dt}$ accumulated once the wavefront traverses the slab $x \in [0.27, 0.55]$.

---

## Benchmark Results (Exact Run)

All experiments run on CPU with `seed=42`, which gives the same results on every run on the same machine and PyTorch version. They use **240** training fields (`32×32`), **48** validation fields (`32×32`), and **24** held-out fields each at `48×48` and `64×64`. Neither model sees `48×48` or `64×64` data during training.

### 1. Zero-Shot Super-Resolution (`32×32 → 64×64`)

<p align="center">
  <img src="artifacts/zero_shot_super_res.png" alt="Zero-shot super-resolution comparison" width="100%" />
</p>

| Evaluation Grid | FNO-2D Rel L2 (RMS) | ResCNN-2D Rel L2 (RMS) | FNO-2D Rel L2 (Phase) | ResCNN-2D Rel L2 (Phase) | FNO Speedup vs PDE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`32×32`** (in-dist) | **9.17%** | 17.93% | **33.72%** | 73.12% | 0.55× |
| **`48×48`** (zero-shot) | **19.90%** | 30.88% | **69.66%** | 116.32% | 0.79× |
| **`64×64`** (zero-shot) | **26.35%** | 38.74% | **85.83%** | 126.62% | 1.17× |

### 2. Spectral Mode Ablation (22 Epochs, `width=24`)

| Fourier Modes ($m$) | Parameters | Train Time (CPU) | `32×32` Rel L2 (RMS) | `48×48` Zero-Shot | `64×64` Zero-Shot |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `m = 4` | 151,442 | 11.7 s | 12.35% | 21.62% | 27.64% |
| `m = 8` | 593,810 | 13.2 s | 9.92% | **20.63%** | **26.70%** |
| `m = 12` | 1,331,090 | 15.1 s | **9.52%** | 20.66% | 27.02% |
| `m = 16` | 2,363,282 | 18.5 s | 9.69% | 20.79% | 27.24% |

Error drops sharply from `m=4 → m=8` and saturates around `m=12` because smooth refractive scattering lives predominantly in low spatial wavenumbers.

### 3. Differentiable Inverse Metamaterial Design (Verified in Exact PDE Solver)

<p align="center">
  <img src="artifacts/inverse_lens_designs.png" alt="Inverse-designed metamaterial lenses verified in exact PDE solver" width="100%" />
</p>

| Device | Optimizer | Steps | Opt Time | Focus Energy Gain | Contrast Gain (vs Uniform) | FNO vs Exact Rel L2 Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Acoustic Focus Lens** | FNO-2D (frozen) | 160 | 0.74 s | 1.99× | 2.15× | 10.9% |
| **Dual Beam Splitter** | FNO-2D (frozen) | 180 | 0.83 s | 1.33× | 2.33× | 9.0% |
| **Off-Axis Beam Steerer** | FNO-2D (frozen) | 180 | 0.83 s | 2.35× | 2.96× | 11.9% |
| *Focus Lens (Oracle ceiling)* | *Exact PDE Adjoint* | *60* | *0.31 s* | *2.54×* | *2.30×* | *8.8%* |

For the focus lens, the design made through the network reaches 78% of the energy gain of the design made through the exact solver (1.99× vs 2.54×) and 94% of its contrast gain (2.15× vs 2.30×). The network's prediction is 9.0% to 11.9% away from the solver across the three devices.

The gains depend on how the network was initialised. Over five training seeds (42 to 46, same data):

| Device | Focus Energy Gain | Contrast Gain |
| :--- | :---: | :---: |
| Acoustic Focus Lens | 1.99× to 2.29× | 2.05× to 2.22× |
| Dual Beam Splitter | 1.26× to 1.57× | 2.33× to 2.42× |
| Off-Axis Beam Steerer | 2.22× to 2.68× | 2.84× to 3.28× |

---

## Quickstart

```bash
pip install -e ".[dev]"

# Lint & physics test suite (resolution invariance, autograd, stability)
ruff check src tests
pytest -v

# Reproduce full benchmark, inverse designs, figures, GIF, and interactive HTML demo
OMP_NUM_THREADS=1 fourier-inverse \
  --train-res 32 --n-train 240 --n-val 48 --n-eval-hi 24 \
  --epochs 45 --width 24 --modes 10 \
  --out-dir artifacts --demo-out demo/index.html
```

Open `demo/index.html` directly in any browser (zero server or build step required) to test the discovered metamaterials live or paint custom refractive optics.

---

## Repository Layout

```text
fourier-inverse/
├── src/fourier_inverse/
│   ├── solver.py      # Differentiable 2D wave solver, sponge boundaries, GRF media
│   ├── fno.py         # From-scratch SpectralConv2d, FNO2d, ResCNN2d baseline
│   ├── inverse.py     # Backprop-through-operator metamaterial design & solver verification
│   ├── train.py       # Output-scaled training, zero-shot eval, mode ablation suite
│   ├── viz.py         # Dark-theme figures, animated GIF, live JS wave sandbox export
│   └── cli.py         # `fourier-inverse` entrypoint
├── tests/             # Resolution invariance, differentiability, bounds, stability tests
├── artifacts/         # Checkpoints, JSON report, figures, and animated GIF
└── demo/index.html    # Zero-dependency live wave-optics sandbox
```

## Limitations & Next Steps

- **Parameter parity**: `FNO2d` (`width=24, modes=10`, 925,586 params) carries more parameters than `ResCNN2d` (74,946 params) due to dense complex mode tensors; future work can add TensorLy / Tucker factorized spectral convolutions (TFNO).
- **Phase channel fidelity**: The final-step oscillatory phase snapshot $u(x,y,T)$ accumulates dispersion drift faster than the smoother RMS envelope $E(x,y)$ when stepping zero-shot to `64×64`. Adding a multi-scale physics-informed Helmholtz residual loss and training across mixed coarse/medium grids (`32×32` + `40×40`) will tighten zero-shot phase error.
- **Speed on a CPU**: The solver is already fast on these small grids. On one CPU thread the network is slower than the solver at `32×32` and `48×48`, and only about 1.2× faster at `64×64`. Larger grids and GPUs were not measured.

## License

MIT © [solomonriaz](https://github.com/solomonriaz)
