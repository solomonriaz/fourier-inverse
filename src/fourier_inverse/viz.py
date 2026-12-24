"""Publication figures, animated wave propagation GIF, and interactive HTML wave-optics demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#39d0d8"
CORAL = "#f778ba"
AMBER = "#f0a500"
GREEN = "#3fb950"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, alpha=0.4, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def generate_assets(
    report: dict[str, Any],
    out_dir: Path | str = "artifacts",
    demo_out: Path | str = "demo/index.html",
) -> list[Path]:
    out = Path(out_dir)
    arrays = np.load(out / "arrays.npz")
    saved: list[Path] = []
    hi_res = max(int(r) for r in report["cfg"]["eval_resolutions"])

    # 1. Zero-shot super-resolution & spectral mode ablation.
    fig = plt.figure(figsize=(16.5, 4.9), facecolor=BG)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1, 1, 1])
    fig.suptitle(
        f"Zero-Shot Super-Resolution: Trained on 32x32, Evaluated up to {hi_res}x{hi_res} (No Retraining)",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    _style_ax(ax0)
    res_keys = sorted(report["fno_zero_shot"].keys(), key=int)
    xs = [int(k) for k in res_keys]
    fno_e = [report["fno_zero_shot"][k]["rel_l2_rms"] * 100 for k in res_keys]
    cnn_e = [report["cnn_zero_shot"][k]["rel_l2_rms"] * 100 for k in res_keys]
    ax0.plot(xs, fno_e, color=CYAN, lw=2.6, marker="o", ms=7, label="FNO-2D (Ours)")
    ax0.plot(xs, cnn_e, color=CORAL, lw=2.4, marker="^", ms=7, linestyle="--", label="ResCNN-2D Baseline")
    ax0.set_xticks(xs)
    ax0.set_xticklabels([f"{r}x{r}" for r in xs], color=MUTED)
    ax0.set_ylabel("Relative L2 Error (%) — RMS Field", color=MUTED)
    ax0.set_xlabel("Evaluation Grid Resolution", color=MUTED)
    ax0.set_title("Resolution Invariance Test", color=TEXT, fontsize=11, pad=10)
    ax0.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    gt = arrays["superres_gt"]
    fp = arrays["superres_fno"]
    cp = arrays["superres_cnn"]
    vmax = float(np.percentile(gt, 99.5))

    for idx, (title, img) in enumerate(
        [
            (f"Exact PDE ({hi_res}x{hi_res})", gt),
            (f"FNO-2D Zero-Shot ({report['fno_zero_shot'][str(hi_res)]['rel_l2_rms']*100:.1f}%)", fp),
            (f"ResCNN Zero-Shot ({report['cnn_zero_shot'][str(hi_res)]['rel_l2_rms']*100:.1f}%)", cp),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor(PANEL)
        im = ax.imshow(img, cmap="inferno", vmin=0, vmax=vmax, origin="upper")
        ax.set_title(title, color=TEXT, fontsize=10.5, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors=MUTED, labelsize=7.5)

    fig.tight_layout()
    p1 = out / "zero_shot_super_res.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    saved.append(p1)

    # 2. Inverse metamaterial design showcase (3 devices).
    designs = report["inverse_designs"]
    fig, axes = plt.subplots(len(designs), 4, figsize=(15.5, 3.6 * len(designs)), facecolor=BG)
    fig.suptitle(
        "Differentiable Inverse Wave Design — Optimized via FNO2d, Verified in Exact PDE Solver",
        color=TEXT,
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    for row, d in enumerate(designs):
        name = d["name"]
        c_arr = arrays[f"{name}_c"]
        u_arr = arrays[f"{name}_uniform"]
        f_arr = arrays[f"{name}_fno"]
        t_arr = arrays[f"{name}_true"]
        m = d["metrics"]
        wmax = float(max(np.max(t_arr), np.max(f_arr), np.max(u_arr)) * 0.96)
        n = c_arr.shape[0]

        panels = [
            (f"{d['title']}\nLearned Speed c(x,y)", c_arr, "coolwarm", 0.55, 1.45),
            ("Baseline Uniform Medium", u_arr, "inferno", 0.0, wmax),
            ("FNO-2D Predicted RMS", f_arr, "inferno", 0.0, wmax),
            (
                f"Exact Solver Verified\nContrast {m['contrast_gain']:.2f}x | Gain {m['focus_energy_gain']:.2f}x",
                t_arr,
                "inferno",
                0.0,
                wmax,
            ),
        ]
        for col, (ttl, img, cmap, vmin, vmax_p) in enumerate(panels):
            ax = axes[row, col]
            ax.set_facecolor(PANEL)
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax_p, origin="upper")
            ax.set_title(ttl, color=TEXT, fontsize=10, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            if col > 0:
                for px, py in d["focus_points"]:
                    ax.scatter([px * (n - 1)], [py * (n - 1)], s=60, facecolors="none", edgecolors=CYAN, lw=1.8)
                for px, py in d["suppress_points"]:
                    ax.scatter([px * (n - 1)], [py * (n - 1)], s=48, marker="x", c=AMBER, lw=1.6)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(colors=MUTED, labelsize=7)

    fig.tight_layout()
    p2 = out / "inverse_lens_designs.png"
    fig.savefig(p2, dpi=155, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    saved.append(p2)

    # 3. Animated GIF: Beam Splitter metamaterial wave propagation!
    bs = next((d for d in designs if d["name"] == "beam_splitter"), designs[0])
    frames_arr = arrays[f"{bs['name']}_frames"]  # [T, 1, N, N] or [T, N, N]
    if frames_arr.ndim == 4:
        frames_arr = frames_arr[:, 0]
    c_bs = arrays[f"{bs['name']}_c"]
    rms_bs = arrays[f"{bs['name']}_true"]
    n = c_bs.shape[0]
    amp_lim = float(np.percentile(np.abs(frames_arr), 99.0)) + 1e-6

    gif_frames: list[np.ndarray] = []
    for t_i in range(0, frames_arr.shape[0], 1):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.6, 4.1), facecolor=BG)
        fig.suptitle(
            f"Inverse-Designed {bs['title']} — Live Wave Propagation (step {t_i + 1}/{frames_arr.shape[0]})",
            color=TEXT,
            fontsize=11.5,
            fontweight="bold",
        )
        ax_l.set_facecolor(PANEL)
        ax_l.imshow(frames_arr[t_i], cmap="RdBu_r", vmin=-amp_lim, vmax=amp_lim, origin="upper")
        ax_l.contour(c_bs, levels=[0.88, 1.12], colors=[AMBER], linewidths=0.9, alpha=0.8)
        for px, py in bs["focus_points"]:
            ax_l.scatter([px * (n - 1)], [py * (n - 1)], s=68, facecolors="none", edgecolors=GREEN, lw=1.8)
        ax_l.set_title("Wavefield u(x,y,t) + Lens Contours", color=TEXT, fontsize=10)
        ax_l.set_xticks([])
        ax_l.set_yticks([])

        ax_r.set_facecolor(PANEL)
        ax_r.imshow(rms_bs, cmap="inferno", vmin=0, vmax=float(rms_bs.max()) * 0.96, origin="upper")
        for px, py in bs["focus_points"]:
            ax_r.scatter([px * (n - 1)], [py * (n - 1)], s=68, facecolors="none", edgecolors=CYAN, lw=1.8)
        ax_r.set_title(
            f"Exact Solver RMS Field (Contrast {bs['metrics']['contrast_gain']:.2f}x)",
            color=TEXT,
            fontsize=10,
        )
        ax_r.set_xticks([])
        ax_r.set_yticks([])

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        gif_frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)

    p3 = out / "wave_inverse_design.gif"
    imageio.mimsave(p3, gif_frames, duration=85, loop=0)
    saved.append(p3)

    # 4. Interactive HTML wave-optics sandbox preloaded with the REAL inverse-designed lenses.
    payload = {
        "n": int(n),
        "solver_cfg": report["solver_cfg"],
        "fno_zero_shot": report["fno_zero_shot"],
        "cnn_zero_shot": report["cnn_zero_shot"],
        "mode_ablation": report["mode_ablation"],
        "presets": {
            "uniform": {
                "title": "Uniform Medium (Baseline)",
                "focus": [],
                "c": np.ones((n, n), dtype=np.float32).round(4).tolist(),
                "contrast_gain": 1.0,
            },
            **{
                d["name"]: {
                    "title": d["title"],
                    "focus": d["focus_points"],
                    "suppress": d["suppress_points"],
                    "c": arrays[f"{d['name']}_c"].round(4).tolist(),
                    "contrast_gain": round(float(d["metrics"]["contrast_gain"]), 2),
                    "focus_gain": round(float(d["metrics"]["focus_energy_gain"]), 2),
                }
                for d in designs
            },
        },
    }
    html = _build_demo_html(payload)
    dp = Path(demo_out)
    dp.parent.mkdir(parents=True, exist_ok=True)
    dp.write_text(html)
    saved.append(dp)
    return saved


def _build_demo_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>fourier-inverse — Interactive Wave Metamaterial Sandbox</title>
<style>
  :root {{
    --bg:#0b0f14; --panel:#131a23; --border:#253041; --text:#e6edf3;
    --muted:#8b949e; --cyan:#39d0d8; --coral:#f778ba; --amber:#f0a500; --green:#3fb950;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:18px 26px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; align-items:center; }}
  h1 {{ margin:0; font-size:21px; }} h1 span {{ color:var(--cyan); }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:3px; }}
  main {{ max-width:1240px; margin:0 auto; padding:20px 26px 36px; display:grid; grid-template-columns:1.35fr 1fr; gap:18px; }}
  @media (max-width:920px) {{ main {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  .card h2 {{ margin:0 0 6px; font-size:15px; }}
  .hint {{ margin:0 0 12px; font-size:12px; color:var(--muted); }}
  .views {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  canvas {{ width:100%; aspect-ratio:1/1; image-rendering:pixelated; border-radius:8px; border:1px solid var(--border); cursor:crosshair; }}
  .btns {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
  button {{ background:#0b0f14; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:7px 11px; font-size:12px; cursor:pointer; }}
  button.active {{ border-color:var(--cyan); background:rgba(57,208,216,0.14); color:var(--cyan); }}
  button:hover {{ border-color:var(--cyan); }}
  .stat {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:12px; }}
  .sbox {{ background:#0b0f14; border:1px solid var(--border); border-radius:8px; padding:9px; }}
  .sbox .k {{ font-size:11px; color:var(--muted); }} .sbox .v {{ font-size:17px; font-weight:700; margin-top:2px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }}
  th,td {{ padding:6px 8px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); }}
  label {{ font-size:12px; color:var(--muted); display:flex; align-items:center; gap:8px; margin-top:10px; }}
  input[type=range] {{ accent-color:var(--cyan); }}
</style>
</head>
<body>
<header>
  <div>
    <h1><span>fourier-inverse</span> Wave Metamaterial Sandbox</h1>
    <div class="sub">Real-time 2D wave solver running the actual FNO-2D inverse-designed lenses &amp; interactive lens sculpting</div>
  </div>
  <div class="sub">Paint fast (blue) or slow (red) refractive media directly on the wavefield</div>
</header>
<main>
  <section class="card">
    <h2>Live Wavefield &amp; Refractive Speed Field</h2>
    <p class="hint">Left: live wave amplitude u(x,y,t) with cyan focal target rings. Right: refractive wave speed c(x,y) — drag to paint.</p>
    <div class="views">
      <div><canvas id="waveCv" width="32" height="32"></canvas></div>
      <div><canvas id="medCv" width="32" height="32"></canvas></div>
    </div>
    <div class="btns" id="presetBtns"></div>
    <div class="btns">
      <button id="brushSlow" class="active">Brush: Slow (c=0.55)</button>
      <button id="brushFast">Brush: Fast (c=1.45)</button>
      <button id="brushErase">Brush: Erase (c=1.00)</button>
      <button id="resetWave">Restart Wave</button>
    </div>
    <label>Frequency &omega; <input id="omegaSlider" type="range" min="18" max="46" value="34" /> <b id="omegaVal">34</b></label>
  </section>

  <section class="card">
    <h2>Active Device Metrics</h2>
    <div class="stat">
      <div class="sbox"><div class="k">Contrast Gain</div><div class="v" id="mContrast" style="color:var(--cyan)">-</div></div>
      <div class="sbox"><div class="k">Focus Energy Gain</div><div class="v" id="mFocus" style="color:var(--green)">-</div></div>
      <div class="sbox"><div class="k">Sim Time</div><div class="v" id="mTime">0.00</div></div>
    </div>
    <h2 style="margin-top:18px;">Zero-Shot Super-Resolution Benchmark</h2>
    <p class="hint">Both models trained strictly on 32&times;32 grids; evaluated zero-shot without retraining.</p>
    <table id="srTable">
      <thead><tr><th>Grid</th><th>FNO-2D Rel L2</th><th>ResCNN Rel L2</th><th>Speedup vs PDE</th></tr></thead>
      <tbody></tbody>
    </table>
    <h2 style="margin-top:18px;">Spectral Mode Ablation</h2>
    <table id="modeTable">
      <thead><tr><th>Modes</th><th>Params</th><th>32&times;32 L2</th><th>64&times;64 L2</th></tr></thead>
      <tbody></tbody>
    </table>
  </section>
</main>
<script>
const DATA = {data_json};
const N = DATA.n;
const cfg = DATA.solver_cfg;
const h = 1 / (N - 1);
const dt = cfg.cfl * h / cfg.c_max;

let cField = new Float32Array(N * N);
let u = new Float32Array(N * N);
let v = new Float32Array(N * N);
let gamma = new Float32Array(N * N);
let src = new Float32Array(N * N);
let t = 0;
let omega = cfg.omega;
let activePreset = "beam_splitter";
let brushVal = 0.55;

for (let y = 0; y < N; y++) {{
  const yy = y / (N - 1);
  for (let x = 0; x < N; x++) {{
    const xx = x / (N - 1);
    const i = y * N + x;
    const dx = Math.max(0, Math.max(cfg.sponge_width - xx, xx - (1 - cfg.sponge_width)) / cfg.sponge_width);
    const dy = Math.max(0, Math.max(cfg.sponge_width - yy, yy - (1 - cfg.sponge_width)) / cfg.sponge_width);
    const d = Math.max(dx, dy);
    gamma[i] = cfg.sponge_strength * d * d;
    src[i] = Math.exp(-0.5 * Math.pow((xx - cfg.source_x) / cfg.source_width, 2))
           * Math.exp(-0.5 * Math.pow((yy - 0.5) / cfg.beam_y_sigma, 2));
  }}
}}

function loadPreset(key) {{
  activePreset = key;
  const p = DATA.presets[key];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) cField[y * N + x] = p.c[y][x];
  u.fill(0); v.fill(0); t = 0;
  document.getElementById("mContrast").textContent = `${{p.contrast_gain.toFixed(2)}}x`;
  document.getElementById("mFocus").textContent = p.focus_gain ? `${{p.focus_gain.toFixed(2)}}x` : "1.00x";
  Array.from(document.querySelectorAll("#presetBtns button")).forEach(b => b.classList.toggle("active", b.dataset.key === key));
}}

function stepWave() {{
  const ramp = Math.min(1, t / 0.08);
  const fSin = cfg.source_amp * ramp * Math.sin(omega * t);
  const nextV = new Float32Array(N * N);
  const inv6h2 = 1 / (6 * h * h);
  for (let y = 0; y < N; y++) {{
    const ym = Math.max(0, y - 1), yp = Math.min(N - 1, y + 1);
    for (let x = 0; x < N; x++) {{
      const xm = Math.max(0, x - 1), xp = Math.min(N - 1, x + 1);
      const i = y * N + x;
      const lap = (
        u[ym * N + xm] + 4 * u[ym * N + x] + u[ym * N + xp] +
        4 * u[y * N + xm] - 20 * u[i] + 4 * u[y * N + xp] +
        u[yp * N + xm] + 4 * u[yp * N + x] + u[yp * N + xp]
      ) * inv6h2;
      const acc = cField[i] * cField[i] * lap + fSin * src[i];
      const gd = 0.5 * gamma[i] * dt;
      nextV[i] = (v[i] * (1 - gd) + dt * acc) / (1 + gd);
    }}
  }}
  v = nextV;
  for (let i = 0; i < N * N; i++) u[i] += dt * v[i];
  t += dt;
}}

const waveCv = document.getElementById("waveCv");
const medCv = document.getElementById("medCv");
const wCtx = waveCv.getContext("2d");
const mCtx = medCv.getContext("2d");
const wImg = wCtx.createImageData(N, N);
const mImg = mCtx.createImageData(N, N);

function render() {{
  for (let i = 0; i < N * N; i++) {{
    const val = Math.max(-1, Math.min(1, u[i] * 5.0));
    const p = i * 4;
    if (val >= 0) {{
      wImg.data[p] = 18 + Math.round(val * 237);
      wImg.data[p + 1] = 24 + Math.round(val * 170);
      wImg.data[p + 2] = 36 + Math.round(val * 40);
    }} else {{
      const k = -val;
      wImg.data[p] = 18 + Math.round(k * 39);
      wImg.data[p + 1] = 24 + Math.round(k * 184);
      wImg.data[p + 2] = 36 + Math.round(k * 219);
    }}
    wImg.data[p + 3] = 255;

    const cn = Math.max(0, Math.min(1, (cField[i] - 0.55) / 0.9));
    mImg.data[p] = Math.round(cn * 240 + (1 - cn) * 55);
    mImg.data[p + 1] = Math.round(cn * 110 + (1 - cn) * 145);
    mImg.data[p + 2] = Math.round(cn * 95 + (1 - cn) * 235);
    mImg.data[p + 3] = 255;
  }}
  wCtx.putImageData(wImg, 0, 0);
  mCtx.putImageData(mImg, 0, 0);
  const preset = DATA.presets[activePreset];
  wCtx.strokeStyle = "#39d0d8"; wCtx.lineWidth = 0.7;
  (preset.focus || []).forEach(([fx, fy]) => {{
    wCtx.beginPath(); wCtx.arc(fx * (N - 1), fy * (N - 1), 1.6, 0, Math.PI * 2); wCtx.stroke();
  }});
  document.getElementById("mTime").textContent = t.toFixed(2);
}}

const pBtns = document.getElementById("presetBtns");
Object.entries(DATA.presets).forEach(([k, val]) => {{
  const b = document.createElement("button");
  b.textContent = val.title; b.dataset.key = k;
  b.onclick = () => loadPreset(k);
  pBtns.appendChild(b);
}});

const brushes = [["brushSlow", 0.55], ["brushFast", 1.45], ["brushErase", 1.0]];
brushes.forEach(([id, val]) => {{
  document.getElementById(id).onclick = () => {{
    brushVal = val;
    brushes.forEach(([bid]) => document.getElementById(bid).classList.toggle("active", bid === id));
  }};
}});
document.getElementById("resetWave").onclick = () => {{ u.fill(0); v.fill(0); t = 0; }};
document.getElementById("omegaSlider").addEventListener("input", e => {{
  omega = parseInt(e.target.value, 10);
  document.getElementById("omegaVal").textContent = String(omega);
}});

let painting = false;
function paint(ev) {{
  const rect = medCv.getBoundingClientRect();
  const cx = Math.floor(((ev.clientX - rect.left) / rect.width) * N);
  const cy = Math.floor(((ev.clientY - rect.top) / rect.height) * N);
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {{
    const x = cx + dx, y = cy + dy;
    if (x >= 0 && x < N && y >= 0 && y < N) cField[y * N + x] = brushVal;
  }}
}}
medCv.addEventListener("pointerdown", e => {{ painting = true; paint(e); }});
window.addEventListener("pointerup", () => {{ painting = false; }});
medCv.addEventListener("pointermove", e => {{ if (painting) paint(e); }});

const srBody = document.querySelector("#srTable tbody");
Object.keys(DATA.fno_zero_shot).sort((a, b) => Number(a) - Number(b)).forEach(res => {{
  const f = DATA.fno_zero_shot[res], c = DATA.cnn_zero_shot[res];
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>${{res}}&times;${{res}}</td><td style="color:var(--cyan)">${{(f.rel_l2_rms*100).toFixed(2)}}%</td><td style="color:var(--coral)">${{(c.rel_l2_rms*100).toFixed(2)}}%</td><td>${{f.speedup.toFixed(2)}}&times;</td>`;
  srBody.appendChild(tr);
}});
const mBody = document.querySelector("#modeTable tbody");
DATA.mode_ablation.forEach(row => {{
  const e32 = row.eval["32"] ? `${{(row.eval["32"].rel_l2_rms*100).toFixed(2)}}%` : "-";
  const e64 = row.eval["64"] ? `${{(row.eval["64"].rel_l2_rms*100).toFixed(2)}}%` : "-";
  const tr = document.createElement("tr");
  tr.innerHTML = `<td>m=${{row.modes}}</td><td>${{(row.params/1000).toFixed(0)}}K</td><td>${{e32}}</td><td>${{e64}}</td>`;
  mBody.appendChild(tr);
}});

loadPreset("beam_splitter");
function loop() {{
  stepWave(); stepWave();
  render();
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
