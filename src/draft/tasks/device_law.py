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


# ── the drive's sensing and its bus frame (hexapod-sim M5b′ A4) ─────────────────────────────────────
# What a servo drive measures and reports, one physics step at a time (the drive's control period).
# The controller reads only this frame; the simulation's exact state stays inside the plant.
#   q    output absolute encoder: the link angle, quantised to out_lsb (0: exact)
#   qd   velocity estimate: the motor encoder (lsb per output turn) differenced over the drive's period
#   tau  measured torque: the current applied over the last period x the drive's torque-constant
#        error (kt, per joint) + white noise
# The frame is taken when the drive steps, before the physics step that follows, so it reaches a
# controller reading after that step at least one period old (frame_delay adds whole periods).

def encoder(x, lsb, off):
    """An encoder's reading of angle ``x``: quantised to ``lsb`` with a fixed sub-count offset ``off``
    (where the zero sits within a count). lsb 0: exact. Torch tensors or numpy arrays."""
    if not lsb:
        return x
    return ((x - off) / lsb).round() * lsb + off


def frame_velocity(qm_now, qm_prev, dt):
    """The drive's velocity estimate: its motor encoder differenced over one control period."""
    return (qm_now - qm_prev) / dt


def measured_torque(tau_applied, kt, noise):
    """Torque from current sensing: the applied torque scaled by the torque-constant error, plus noise
    (both drawn by the caller, so torch and numpy keep their own generators)."""
    return tau_applied * kt + noise
