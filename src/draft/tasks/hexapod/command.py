"""Body-height and velocity command with a speed-tied gait clock (hexapod-sim M3).

``HeightVelocityCommand`` is mjlab's ``UniformVelocityCommand`` plus:

- **Body height.** A target trunk height, sampled uniformly from
  ``height_range`` each time the velocity is resampled. The command the policy
  sees is ``[vx, vy, wz, h]``; the mjlab rewards read only the first three.
- **Speed cap by height.** ``vx`` and ``vy`` are sampled as fractions of the
  range in ``ranges`` and then scaled by ``cap(h) / ranges.lin_vel_x[1]``, where
  ``cap(h) = speed_fraction * cap_share * top_speed(h)``. ``top_speed`` comes
  from a table (the hexapod-sim M2 speed tool: tripod top speed against body
  height); ``speed_fraction`` is raised in stages by :func:`speed_stages`.
  The planar speed ``|vx, vy|`` is then clipped to ``cap(h)`` as well.
- **Gait clock.** A stride phase integrated every step at
  ``f = clip(duty * |v_xy| / (stroke_share * stroke(h)), f_min, f_top(h))``: the
  stride lengthens up to ``stroke_share`` of the stance stroke the M2 tool gives
  at that height, then the step rate rises, never above the M2 rate at top
  speed. Integrated rather than ``t * f``, so changing ``f`` does not make the
  phase jump. Reset to 0 with each episode.
- **Body height is measured from the feet** (:func:`support_height`): the
  trunk's height above the plane through the feet on the ground. It uses only
  what a real robot measures (joint angles through the kinematics, IMU
  attitude, which feet are down), so the command means the same thing off
  the simulator and on soft ground, where the feet sink below the surface a
  range sensor sees. The terrain-scan height is kept as a logged cross-check
  (``height_gap``); their disagreement is the soft-ground signal for later.

The tables are plain numbers passed through the run config, so the task does
not depend on the analysis code that produced them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand, UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def height_above_terrain(env: "ManagerBasedRlEnv", sensor_name: str = "terrain_scan",
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Trunk height above the ground under it: root z minus the median of the
    torso terrain scan's hits (rays that miss are ignored).

    The terrain is rough and many tiles are raised (pyramid stairs, slopes), so
    world z is not body height. Fixed 27 Nov after the first M3 pilot, whose
    world-z reward drove the trunk down onto raised tiles.
    """
    z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
    data = env.scene.sensors[sensor_name].data
    hit_z = data.hit_pos_w[..., 2]
    hit_z = torch.where(data.distances >= 0, hit_z, torch.full_like(hit_z, float("nan")))
    ground = torch.nanmedian(hit_z, dim=-1).values
    return z - torch.nan_to_num(ground, nan=0.0)


def support_height(env: "ManagerBasedRlEnv", contact_sensor: str, foot_sites: Sequence[str],
                   foot_radius: float, held: torch.Tensor,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Trunk height above the plane through the feet in contact.

    Foot ground points are the foot-sphere centres less ``foot_radius``,
    relative to the trunk origin (on a robot: forward kinematics rotated by the
    IMU attitude). With three or more non-collinear feet down, a least-squares
    plane z = a + b x + c y (trunk at x = y = 0) gives height ``-a``; with one or
    two, their mean height; with none, ``held`` (updated in place, NaN until the
    first contact).
    """
    asset = env.scene[asset_cfg.name]
    ids = [asset.site_names.index(n) for n in foot_sites]
    rel = asset.data.site_pos_w[:, ids, :] - asset.data.root_link_pos_w[:, None, :]  # [B, F, 3]
    gz = rel[..., 2] - foot_radius
    from draft.tasks.hexapod.gait import contact_by_leg
    from draft.tasks.hexapod.legs import LEGS
    assert tuple(foot_sites) == tuple(f"{leg}_foot" for leg in LEGS), "foot_sites must be in LEGS order"
    w = (contact_by_leg(env, contact_sensor) > 0).float()                         # LEGS order, as the sites
    n = w.sum(-1)
    mean = -(w * gz).sum(-1) / n.clamp(min=1)
    X = torch.stack((torch.ones_like(gz), rel[..., 0], rel[..., 1]), dim=-1)      # [B, F, 3]
    A = torch.einsum("bf,bfi,bfj->bij", w, X, X)
    rhs = torch.einsum("bf,bfi,bf->bi", w, X, gz)
    ok = (n >= 3) & (torch.linalg.det(A).abs() > 1e-6)
    eye = torch.eye(3, device=A.device).expand_as(A)
    coef = torch.linalg.solve(torch.where(ok[:, None, None], A, eye), rhs.unsqueeze(-1)).squeeze(-1)
    h = torch.where(ok, -coef[:, 0], mean)
    h = torch.where(n > 0, h, held)
    held.copy_(h)
    return h


def _interp(x: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear ``ys(x)``, clamped at the ends (``xs`` increasing)."""
    x = x.clamp(xs[0], xs[-1])
    i = torch.searchsorted(xs, x.contiguous()).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def clock_rate(v: torch.Tensor, stroke_h: torch.Tensor, top_h: torch.Tensor, duty: float, stroke_share: float,
               min_step_rate: float, floor_threshold: float | None = None) -> torch.Tensor:
    """The speed-tied clock's step rate (the one definition; hexapod-sim's controller reads it too): planar speed
    ``v``, the table's stroke and step rate at the commanded height. Full strides at ``stroke_share`` of the stroke,
    never above the table rate; the floor is ``min_step_rate``, or with ``floor_threshold`` (m/s) the rate at which
    full strides carry that speed."""
    stroke = stroke_share * stroke_h
    f = duty * v / stroke
    fmin = duty * floor_threshold / stroke if floor_threshold is not None else torch.full_like(f, min_step_rate)
    return torch.minimum(torch.maximum(f, fmin), torch.maximum(top_h, fmin))


@dataclass(kw_only=True)
class HeightVelocityCommandCfg(UniformVelocityCommandCfg):
    height_range: tuple[float, float]
    #: Ray-cast sensor for the cross-check height (and the fallback before any contact).
    terrain_sensor: str = "terrain_scan"
    contact_sensor: str = "feet_ground_contact"
    foot_sites: Sequence[str] = ()
    foot_radius: float = 0.0
    table_heights: Sequence[float]
    table_top_speed: Sequence[float]
    table_stroke: Sequence[float]
    table_step_rate: Sequence[float]
    #: Share of the M2 top speed the command may reach (agreed 27 Nov: 0.8).
    cap_share: float = 0.8
    #: Raised by the speed_stages curriculum; 1.0 means the full cap.
    speed_fraction: float = 1.0
    duty: float = 0.5
    stroke_share: float = 0.75
    min_step_rate: float = 1.2
    #: Derived floor (hexapod-sim 13 Dec 2026, off by default): when set (m/s, the gait reward's command threshold),
    #: the floor at height h is ``duty * floor_threshold / (stroke_share * stroke(h))``, the rate at which full
    #: strides carry the threshold speed, instead of ``min_step_rate``.
    floor_threshold: float | None = None

    def build(self, env: "ManagerBasedRlEnv") -> "HeightVelocityCommand":
        return HeightVelocityCommand(self, env)


class HeightVelocityCommand(UniformVelocityCommand):
    cfg: HeightVelocityCommandCfg

    def __init__(self, cfg: HeightVelocityCommandCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        t = lambda v: torch.tensor(list(v), dtype=torch.float32, device=self.device)
        self._h, self._top = t(cfg.table_heights), t(cfg.table_top_speed)
        self._stroke, self._rate = t(cfg.table_stroke), t(cfg.table_step_rate)
        if not bool((self._h[1:] > self._h[:-1]).all()):
            raise ValueError("table_heights must be increasing")
        self.height_command = torch.full((self.num_envs,), sum(cfg.height_range) / 2,
                                         device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.step_rate = torch.full((self.num_envs,), cfg.min_step_rate if cfg.floor_threshold is None else 0.0,
                                    device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["height_gap"] = torch.zeros(self.num_envs, device=self.device)
        self._held = torch.full((self.num_envs,), float("nan"), device=self.device)

    def body_height(self) -> torch.Tensor:
        """Trunk height above the feet on the ground (see :func:`support_height`);
        the terrain-scan height until the first contact of an episode."""
        h = support_height(self._env, self.cfg.contact_sensor, self.cfg.foot_sites,
                           self.cfg.foot_radius, self._held)
        return torch.where(torch.isnan(h), height_above_terrain(self._env, self.cfg.terrain_sensor), h)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat((self.vel_command_b, self.height_command.unsqueeze(-1)), dim=-1)

    def speed_cap(self, h: torch.Tensor) -> torch.Tensor:
        """Largest commanded planar speed at body height ``h`` right now."""
        return self.cfg.speed_fraction * self.cfg.cap_share * _interp(h, self._h, self._top)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        lo, hi = self.cfg.height_range
        self.height_command[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
        # The parent samples within `ranges` (forward-only envs included); rescale
        # so ranges.lin_vel_x[1] maps to this height's cap.
        super()._resample_command(env_ids)
        cap = self.speed_cap(self.height_command[env_ids])
        v = self.vel_command_b[env_ids, :2] * (cap / self.cfg.ranges.lin_vel_x[1]).unsqueeze(-1)
        # Planar speed, not just vx, stays under the cap (vy rides on vx otherwise).
        v *= (cap / v.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0).unsqueeze(-1)
        self.vel_command_b[env_ids, :2] = v
        self.vel_command_w[env_ids, :2] = v

    def _update_metrics(self) -> None:
        super()._update_metrics()
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        z = self.body_height()
        self.metrics["error_height"] += torch.abs(z - self.height_command) / steps
        scan = height_above_terrain(self._env, self.cfg.terrain_sensor)
        self.metrics["height_gap"] += torch.abs(scan - z) / steps

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.phase[env_ids] = 0.0
        self._held[env_ids] = float("nan")
        return extras

    def compute(self, dt, env_ids: torch.Tensor | None = None) -> None:
        """mjlab main (MuJoCo 4.x) calls compute(dt, env_ids): env_ids on the reset path, and dt
        may be a per-env tensor on the auto-reset path; mjlab 1.4 calls compute(dt). Both work."""
        if env_ids is None:
            super().compute(dt)
        else:
            super().compute(dt, env_ids)
        c = self.cfg
        h = self.height_command
        v = torch.norm(self.vel_command_b[:, :2], dim=-1)
        f_top = _interp(h, self._h, self._rate)
        rate = clock_rate(v, _interp(h, self._h, self._stroke), f_top, c.duty, c.stroke_share, c.min_step_rate,
                          c.floor_threshold)
        # In place, so the buffers stay ordinary tensors under inference_mode (replay).
        if env_ids is None:
            self.step_rate.copy_(rate)
            self.phase.add_(self.step_rate * dt).remainder_(1.0)
        else:
            self.step_rate[env_ids] = rate[env_ids]
            self.phase[env_ids] = (self.phase[env_ids] + self.step_rate[env_ids] * dt).remainder(1.0)


def speed_stages(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                 stages: Sequence[tuple[int, float]]) -> dict[str, torch.Tensor]:
    """Curriculum: set ``speed_fraction`` from ``(env_step, fraction)`` stages.

    Fixed by step count (as mjlab's ``commands_vel``), so every variant sees
    the same schedule.
    """
    del env_ids
    term = env.command_manager.get_term(command_name)
    for step, frac in stages:
        if env.common_step_counter >= step:
            term.cfg.speed_fraction = float(frac)
    return {"speed_fraction": torch.tensor(term.cfg.speed_fraction)}


def commanded_height_exp(env: "ManagerBasedRlEnv", command_name: str, std: float,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-((z - h_cmd) / std)^2)``, z the trunk height above the feet on the ground."""
    del asset_cfg
    term = env.command_manager.get_term(command_name)
    z = term.body_height()
    h = term.height_command
    return torch.exp(-torch.square((z - h) / std))


def below_commanded_height(env: "ManagerBasedRlEnv", command_name: str, share: float,
                           floor: float) -> torch.Tensor:
    """Terminate when the trunk is below ``share * h_cmd`` above the feet on the
    ground (and never above ``floor``)."""
    term = env.command_manager.get_term(command_name)
    return term.body_height() < torch.clamp(share * term.height_command, min=floor)
