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


# ── the drive's joint-limit handling (hexapod-sim docs/joint-limits.md, 6 Dec 2026) ─────────────────
# Limit flags, one bit each, in the bus frame's ``flags``:
LIM_BAND, LIM_SPEED_CAP, LIM_WALL, LIM_HARD = 1, 2, 4, 8


def soft_limit(tau_cmd, q, qd, lo, hi, band, inertia, tau_b, td, k_wall, c_wall, pad, brake_share=0.7):
    """Shape the drive's torque command near its joint stops, from the drive's own encoder ``q`` and
    velocity estimate ``qd``. ``lo``/``hi``: the walls (the stop faces: the urethane face with physical
    stops). Per side, towards the stop:

      braking curve   everywhere: the fastest approach the drive can still stop from at gap g,
                      w_max = -a + sqrt(a^2 + 2 tb g / I), a = tb td / I, sized on tb = brake_share x
                      tau_b so the loop has margin; faster than that, the command is pulled to brake
                      (speed loop with time constant 2 td, saturating at the torque limit)
      ramp            within ``band`` of the wall, torque towards the stop is capped at tau_b g / band
                      (0 at the wall: the drive adds no energy there); torque away is untouched
      wall            past the wall only an outside push can have put the joint: the drive pulls back,
                      tau <= k_wall g - c_wall qd (g < 0), as a stiff spring-damper

    Returns (tau_cmd, flags): flags per joint, the LIM_* bits (HARD: within 5 mrad of the metal, ``pad``
    past the wall). Torch tensors or numpy arrays (``inertia``, ``tau_b``, ``lo``, ``hi`` per joint)."""
    try:
        import torch
        lib = torch if isinstance(tau_cmd, torch.Tensor) else None
    except ImportError:
        lib = None
    if lib is None:
        import numpy as lib
    tau = tau_cmd
    flags = lib.zeros_like(tau_cmd).long() if lib.__name__ == "torch" else lib.zeros(tau_cmd.shape, dtype=int)
    tb = brake_share * tau_b
    a = tb * td / inertia
    for sgn, wall in ((1.0, hi), (-1.0, lo)):
        g = sgn * (wall - q)                                   # gap to the wall, + inside
        v = sgn * qd                                           # speed towards the stop
        t = sgn * tau                                          # torque towards the stop
        w_max = -a + lib.sqrt(a * a + 2.0 * tb * lib.clip(g, 0.0, None) / inertia)
        over = v > w_max
        t = lib.where(over, lib.minimum(t, -(inertia / (2.0 * td)) * (v - w_max)), t)
        in_band = g < band
        t = lib.where(in_band, lib.minimum(t, tau_b * lib.clip(g / band, 0.0, None)), t)
        past = g < 0.0
        t = lib.where(past, lib.minimum(t, k_wall * g - c_wall * lib.clip(v, 0.0, None)), t)
        tau = sgn * t
        flags = (flags | lib.where(in_band, LIM_BAND, 0) | lib.where(over, LIM_SPEED_CAP, 0)
                 | lib.where(past, LIM_WALL, 0) | lib.where(g < -(pad - 0.005), LIM_HARD, 0))
    return tau, flags
