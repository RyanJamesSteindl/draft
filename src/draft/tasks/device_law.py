"""The servo drive's step law, dependency-free (hexapod-sim M5b′ A3): shared by the mjlab device
actuator (torch) and the parity bench against MuJoCo's native dcmotor (numpy)."""
from __future__ import annotations


def device_torque(tau_cmd, qd, tau_prev, K, R, vmax, tau_max, alpha):
    """One physics step of a current-controlled drive, output-referred, as MuJoCo's dcmotor with input
    "pos vel ff": the driver asks for v = (R/K) tau_cmd + K qd (back-EMF compensated), the supply clips
    it at +-vmax, the current follows with a first-order lag (alpha = 1 - exp(-dt / t_elec); 1 = none),
    and the output torque is limited to +-tau_max. Torch tensors or numpy arrays."""
    try:
        import torch
        lib = torch if isinstance(tau_cmd, torch.Tensor) else None
    except ImportError:
        lib = None
    if lib is None:
        import numpy as lib
    v = lib.clip((R / K) * tau_cmd + K * qd, -vmax, vmax)
    tau_v = (K / R) * (v - K * qd)
    tau = tau_prev + alpha * (tau_v - tau_prev)
    return lib.clip(tau, -tau_max, tau_max)
