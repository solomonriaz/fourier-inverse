"""fourier-inverse: Zero-shot resolution-invariant FNO and differentiable inverse wave design."""

from fourier_inverse.fno import FNO2d, ResCNN2d, SpectralConv2d
from fourier_inverse.inverse import InverseDesignSpec, default_specs, design_lens_with_operator
from fourier_inverse.solver import WaveSolverConfig, make_grf_media, simulate_wave

__all__ = [
    "FNO2d",
    "InverseDesignSpec",
    "ResCNN2d",
    "SpectralConv2d",
    "WaveSolverConfig",
    "default_specs",
    "design_lens_with_operator",
    "make_grf_media",
    "simulate_wave",
]
