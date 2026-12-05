"""Actuator device model for mjlab (hexapod-sim M5b′ A3, 5 Dec 2026).

A joint actuator that behaves like a real servo drive, run at the physics rate (1 kHz at a 1 ms step),
with the same equations as MuJoCo's native ``dcmotor`` (input "pos vel ff") so the native element can
identify it and the two can be parity-checked (hexapod-sim scripts/actlab):

  command (MIT mode: position, velocity, feedforward), delayed by mjlab's command-delay wrapper
  PD on the motor encoder:  tau_cmd = kp (q* - q_enc) + kd (qd* - qd) + tau_ff
                            q_enc: the joint angle quantised to ``enc_bits`` per output turn
  drive voltage:            v = clip((R/K) tau_cmd + K qd, +-Vmax);   tau_v = (K/R)(v - K qd)
                            (the current-controlled driver compensates back-EMF; the supply limits it:
                            full torque up to (Vmax - tau_max R/K)/K, then the voltage line)
  current-loop lag:         tau <- tau + (1 - exp(-dt / t_elec)) (tau_v - tau)       (exact, first order)
  torque limit:             |tau| <= tau_max
  friction budget, written into the per-world dof_frictionloss every physics step (BAM-style):
                            tau_f = tau_c [1 + (s - 1) exp(-(qd / w_s)^2)] + k_l |tau|
                            tau_c: the joint's frictionloss in the generated model

The friction write needs ``dof_frictionloss`` expanded per world: add ``device_friction_fields`` as a
startup event (it does nothing but request the field). Unused unless a task selects it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import mujoco
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.managers.event_manager import requires_model_fields

from draft.tasks.device_law import device_torque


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

    def build(self, entity, target_ids, target_names) -> "DeviceActuator":
        return DeviceActuator(self, entity, target_ids, target_names)


CfgT = TypeVar("CfgT", bound=DeviceActuatorCfg)


class DeviceActuator(DcMotorActuator[CfgT], Generic[CfgT]):
    """Stateful (current lag, friction budget), so it overrides ``compute`` (not fusable)."""

    def initialize(self, mj_model: mujoco.MjModel, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        c = self.cfg
        n, j = data.nworld, len(self._target_names)
        dt = float(mj_model.opt.timestep)
        self._alpha = 1.0 - (torch.exp(torch.tensor(-dt / c.t_elec)).item() if c.t_elec > 0 else 0.0)
        self._tau = torch.zeros(n, j, device=device)
        self._lsb = (2 * torch.pi / 2 ** c.enc_bits) if c.enc_bits else 0.0
        g = torch.Generator(device="cpu").manual_seed(7)
        self._enc_off = (torch.rand(n, j, generator=g) * self._lsb).to(device) if self._lsb else None
        # the joints' dofs and their Coulomb level, for the friction budget
        names = [self.entity.cfg_name_prefix + nm if hasattr(self.entity, "cfg_name_prefix") else nm
                 for nm in self._target_names]
        dofs = []
        for nm, full in zip(self._target_names, names):
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, full)
            if jid < 0:
                jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{nm}")
            dofs.append(int(mj_model.jnt_dofadr[jid]))
        self._dofs = torch.tensor(dofs, dtype=torch.long, device=device)
        self._tau_c = torch.tensor(mj_model.dof_frictionloss[dofs], dtype=torch.float, device=device)
        self._model = model
        self._budget = c.stiction_ratio > 1.0 or c.load_k > 0.0

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        c = self.cfg
        if cmd.reset_env_ids is not None and len(cmd.reset_env_ids):
            self._tau[cmd.reset_env_ids] = 0.0
        q = cmd.pos
        if self._lsb:
            q = torch.round((q - self._enc_off) / self._lsb) * self._lsb + self._enc_off
        tau_cmd = (self.stiffness * (cmd.position_target - q) + self.damping * (cmd.velocity_target - cmd.vel)
                   + cmd.effort_target)
        self._tau = device_torque(tau_cmd, cmd.vel, self._tau, c.motor_const, c.resistance, c.vmax,
                                  self.force_limit, self._alpha)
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
