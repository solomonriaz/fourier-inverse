"""Command-line interface for fourier-inverse."""

from __future__ import annotations

import argparse

from fourier_inverse.train import ExperimentConfig, run_experiment_suite
from fourier_inverse.viz import generate_assets


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fourier-inverse",
        description="Train zero-shot FNO-2D wave operator, benchmark super-res, and inverse-design lenses.",
    )
    parser.add_argument("--train-res", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-val", type=int, default=48)
    parser.add_argument("--n-eval-hi", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--width", type=int, default=28)
    parser.add_argument("--modes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    parser.add_argument("--demo-out", type=str, default="demo/index.html")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        train_res=args.train_res,
        eval_resolutions=(args.train_res, 48, 64),
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval_hi=args.n_eval_hi,
        width=args.width,
        modes=args.modes,
        epochs=args.epochs,
        seed=args.seed,
    )
    report = run_experiment_suite(cfg, out_dir=args.out_dir)
    saved = generate_assets(report, out_dir=args.out_dir, demo_out=args.demo_out)
    print("[fourier-inverse] Zero-shot FNO errors:", {k: round(v["rel_l2_rms"], 4) for k, v in report["fno_zero_shot"].items()})
    print("[fourier-inverse] Zero-shot CNN errors:", {k: round(v["rel_l2_rms"], 4) for k, v in report["cnn_zero_shot"].items()})
    print("[fourier-inverse] Inverse designs:")
    for d in report["inverse_designs"]:
        m = d["metrics"]
        print(f"  - {d['title']}: contrast_gain={m['contrast_gain']:.2f}x, energy_gain={m['focus_energy_gain']:.2f}x, gap={m['surrogate_rel_l2_gap']:.3f}")
    print("[fourier-inverse] Assets:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
