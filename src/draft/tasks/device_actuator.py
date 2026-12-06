"""Actuator device model for mjlab (hexapod-sim M5b′ A3, 5 Dec 2026; bus frame A4, 6 Dec 2026).

A joint actuator that behaves like a real servo drive, run at the physics rate (1 kHz at a 1 ms step),
with the same equations as MuJoCo's native ``dcmotor`` (input "pos vel ff") so the native element can
identify it and the two can be parity-checked (hexapod-sim scripts/actlab):

  command (MIT mode: position, velocity, feedforward), delayed by mjlab's command-delay wrapper
  sensing (device_law.py): motor encoder (``enc_bits`` per output turn), its velocity estimate
                            differenced over the drive's period, output absolute encoder
                            (``out_enc_bits``), current-based torque (``kt_err``, ``tau_noise``)
  PD on the motor encoder:  tau_cmd = kp (q* - q_enc) + kd (qd* - qd_est) + tau_ff
                            (``oracle_velocity``: kd on the true joint velocity instead; a debug switch)
  drive voltage:            v = clip((R/K) tau_cmd + K qd, +-Vmax);   tau_v = (K/R)(v - K qd)
                            (the current-controlled driver compensates back-EMF; the supply limits it:
                            full torque up to (Vmax - tau_max R/K)/K, then the voltage line. qd here is
                            the motor's real speed: back-EMF is physics, not a measurement)
  current-loop lag:         tau <- tau + (1 - exp(-dt / t_elec)) (tau_v - tau)       (exact, first order)
  torque limit:             |tau| <= tau_max
  friction budget, written into the per-world dof_frictionloss every physics step (BAM-style):
                            tau_f = tau_c [1 + (s - 1) exp(-(qd / w_s)^2)] + k_l |tau|
                            tau_c: the joint's frictionloss in the generated model
  bus frame (``frame``):    q (output encoder), qd (velocity estimate), tau (measured), each (n, j),
                            ``frame_delay`` periods late on top of the one period it is always old;
                            with the soft limit also ``flags`` (device_law LIM_* bits)
  joint limits (``soft_limit``, hexapod-sim docs/joint-limits.md): braking curve everywhere, torque
                            towards the stop ramped to 0 over ``limit_band`` before the wall (the model's
                            joint range), pull-back past it; on the drive's own encoder and velocity
                            estimate. Inertia per joint from the model's mass matrix at the neutral pose;
                            braking torque = the torque limit; wall bandwidth 1/20 of the drive rate

The friction write needs ``dof_frictionloss`` expanded per world: add ``device_friction_fields`` as a
startup event (it does nothing but request the field). Unused unless a task selects it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar

import mujoco
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.managers.event_manager import requires_model_fields

from draft.tasks.device_law import device_torque, encoder, frame_velocity, measured_torque, soft_limit


@dataclass(kw_only=True)
class DeviceActuatorCfg(DcMotorActuatorCfg):
    """Device parameters, output-referred (gear included). Defaults: H2's U12 class (hexapod-sim M5b)."""
    motor_const: float = 1.2       # K, N m/A at the output (48 V / 40 rad/s no-load)
    resistance: float = 0.23       # R, ohm
    vmax: float = 48.0             # supply, V
    t_elec: float = 0.0005         # current-loop time constant, s (0: none)
    enc_bits: int = 16             # motor encoder per output turn (14 bit x 6:1); 0: exact
    stiction_ratio: float = 1.0    # s = tau_s / tau_c (1: Coulomb only)
    stribeck_w: float = 0.05       # rad/s
    load_k: float = 0.0            # friction share of the drive torque
    # sensing and the bus frame (A4)
    out_enc_bits: int = 0          # output absolute encoder per turn; 0: exact
    tau_noise: float = 0.0         # current-sensing noise per sample, fraction of peak torque (1 sigma)
    kt_err: float = 0.0            # torque-constant error, uniform +-, drawn once per robot and joint
    frame_delay: int = 0           # extra bus latency on the frame, drive periods
    oracle_velocity: bool = False  # debug switch: the drive's kd on the true joint velocity
    soft_limit: bool = False       # joint-limit handling in the drive (docs/joint-limits.md)
    limit_band: float = 0.05       # rad: the ramp band before the wall
    stop_pad: float = 0.0          # rad: urethane travel past the wall to the metal (for the HARD flag)
    seed: int = 7

    def build(self, entity, target_ids, target_names) -> "DeviceActuator":
        return DeviceActuator(self, entity, target_ids, target_names)


CfgT = TypeVar("CfgT", bound=DeviceActuatorCfg)


class DeviceActuator(DcMotorActuator[CfgT], Generic[CfgT]):
    """Stateful (current lag, encoder history, friction budget), so it overrides ``compute`` (not
    fusable). ``frame`` is the drive's latest bus frame (None before the first step)."""

    def initialize(self, mj_model: mujoco.MjModel, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        c = self.cfg
        n, j = data.nworld, len(self._target_names)
        self._dt = float(mj_model.opt.timestep)
        self._alpha = 1.0 - (torch.exp(torch.tensor(-self._dt / c.t_elec)).item() if c.t_elec > 0 else 0.0)
        self._tau = torch.zeros(n, j, device=device)
        g = torch.Generator(device="cpu").manual_seed(c.seed)
        self._lsb = (2 * torch.pi / 2 ** c.enc_bits) if c.enc_bits else 0.0
        self._enc_off = (torch.rand(n, j, generator=g) * self._lsb).to(device) if self._lsb else 0.0
        self._out_lsb = (2 * torch.pi / 2 ** c.out_enc_bits) if c.out_enc_bits else 0.0
        self._out_off = (torch.rand(n, j, generator=g) * self._out_lsb).to(device) if self._out_lsb else 0.0
        self._kt = (1 + (torch.rand(n, j, generator=g) * 2 - 1) * c.kt_err).to(device)
        self._gen = torch.Generator(device=device).manual_seed(c.seed + 1)
        self._qm_prev: torch.Tensor | None = None
        self._frames: deque = deque(maxlen=c.frame_delay + 1)
        self.frame: dict | None = None
        # the joints' dofs and their Coulomb level, for the friction budget
        dofs = []
        for nm in self._target_names:
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)
            if jid < 0:
                jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{nm}")
            dofs.append(int(mj_model.jnt_dofadr[jid]))
        self._dofs = torch.tensor(dofs, dtype=torch.long, device=device)
        self._tau_c = torch.tensor(mj_model.dof_frictionloss[dofs], dtype=torch.float, device=device)
        self._model = model
        self._budget = c.stiction_ratio > 1.0 or c.load_k > 0.0
        if c.soft_limit:
            import numpy as np
            md = mujoco.MjData(mj_model)
            mujoco.mj_forward(mj_model, md)
            M = np.zeros((mj_model.nv, mj_model.nv))
            mujoco.mj_fullM(mj_model, md, M)
            jids = [int(np.flatnonzero(mj_model.jnt_dofadr == d)[0]) for d in dofs]
            f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float, device=device)  # noqa: E731
            self._lim_lo, self._lim_hi = f(mj_model.jnt_range[jids, 0]), f(mj_model.jnt_range[jids, 1])
            self._lim_I = f(M[dofs, dofs])
            w_wall = 2 * np.pi / (20 * self._dt)
            self._lim_k, self._lim_c = self._lim_I * w_wall ** 2, 2 * self._lim_I * w_wall

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        c = self.cfg
        reset = cmd.reset_env_ids is not None
        rows = cmd.reset_env_ids if reset else slice(None)
        if reset and len(cmd.reset_env_ids):
            self._tau[cmd.reset_env_ids] = 0.0
        # ── sensing: what the drive measures now ──
        qm = encoder(cmd.pos, self._lsb, self._enc_off)
        if self._qm_prev is None:
            self._qm_prev = qm.clone()
        if reset:
            self._qm_prev[rows] = qm[rows]                       # a fresh start: no velocity across the jump
        qd_est = frame_velocity(qm, self._qm_prev, self._dt)
        noise = (torch.randn(qm.shape, generator=self._gen, device=qm.device) * c.tau_noise * self.force_limit
                 if c.tau_noise else 0.0)
        frame = {"q": encoder(cmd.pos, self._out_lsb, self._out_off), "qd": qd_est,
                 "tau": measured_torque(self._tau, self._kt, noise)}      # the current over the last period
        # ── the drive's loops ──
        qd_pd = cmd.vel if c.oracle_velocity else qd_est
        tau_cmd = (self.stiffness * (cmd.position_target - qm) + self.damping * (cmd.velocity_target - qd_pd)
                   + cmd.effort_target)
        if c.soft_limit:
            tau_cmd, flags = soft_limit(tau_cmd, qm, qd_est, self._lim_lo, self._lim_hi, c.limit_band, self._lim_I,
                                        self.force_limit, self._dt, self._lim_k, self._lim_c, c.stop_pad)
            frame["flags"] = flags
        tau = device_torque(tau_cmd, cmd.vel, self._tau, c.motor_const, c.resistance, c.vmax,
                            self.force_limit, self._alpha)
        if reset:
            # mjlab calls compute again for just-reset worlds within the same physics step: advance only
            # those rows, so the others' encoder history and current lag see one period per step
            self._tau[rows] = tau[rows]
            self._qm_prev[rows] = qm[rows]
            if self.frame is not None:
                for k in self.frame:
                    self.frame[k][rows] = frame[k][rows]
        else:
            self._tau = tau
            self._qm_prev = qm
            self._frames.append(frame)
            self.frame = {k: v.clone() for k, v in self._frames[0].items()}
        if self._budget:
            # mjlab passes its model bridge: fields are torch views (TorchArray) that accept writes;
            # read it each step (expanding the field replaces the array)
            fl = self._model.dof_frictionloss
            if fl.dim() == 2 and fl.shape[0] == self._tau.shape[0] and fl.stride(0) != 0:
                budget = (self._tau_c * (1 + (c.stiction_ratio - 1) * torch.exp(-(cmd.vel / c.stribeck_w) ** 2))
                          + c.load_k * self._tau.abs())
                fl[:, self._dofs] = budget.to(fl.dtype)
        return self._tau


@requires_model_fields("dof_frictionloss")
def device_friction_fields(env, env_ids) -> None:
    """Startup event that only requests a per-world dof_frictionloss for the device's friction budget."""
    del env, env_ids
