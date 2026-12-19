"""Hexapod over ceiling joists (hexapod-sim milestone M6, 18 Dec 2026).

The base hexapod env on a terrain of joist-like bars (box primitives) on a flat floor: bars 35-45 mm wide at 450 or
600 mm centres (the common ceiling-joist spacings), across x or across y (the robot is omnidirectional), height
rising with the terrain level. Sizes are absolute: the joists are the same for every design. The terrain-level
curriculum is ``terrain_levels_across``: mjlab's terrain_levels_vel with distance measured across the bars only
(M6, 18 Dec 2026: with the straight-line distance, robots commanded along the bars were promoted without crossing
any; training levels read 4.5-7 cm while the fixed-height test found about 3 cm).

Three switches for the obstacle study:

* ``climb`` (default False; M6 step 1, 19 Dec 2026): drop the base task's flat-ground limits on stepping height.
  The base foot_clearance term pulls every swing foot to a fixed 6 cm above the ground directly under it (the
  sphere's centre; ~3 cm under the sole), penalising higher lifts too; the trained shelf robot lifted its sole
  1.4 cm (median) and stalled at 3-5 cm bars. ``climb`` replaces it with ``swing_terrain_clearance``: one-sided,
  the swing foot's sole kept ``CLIMB_MARGIN`` above the highest terrain within ``CLIMB_LOOK`` of it (a per-foot
  grid scan, ``foot_climb_scan``), no cost for lifting higher. It also drops the trunk vertical-velocity penalty
  (lin_vel_z: stepping up needs the trunk to rise). The tripod rhythm weight is a run-config value
  (gait_reward_weight).

* ``actor_height_scan`` (default True): False drops the terrain scan from the actor's observations
  (proprioception only); the critic keeps it (asymmetric actor-critic).
* ``scan_resolution`` / ``scan_size``: the torso terrain scan's grid. The base task's 1.6 x 1.0 m at 0.10 m can miss
  a 40 mm bar between rays; the default here is 0.03 m over a square patch covering the stance footprint plus
  ``SCAN_MARGIN`` on every side (from ``stance_feet``; 1.2 m x the leg scale without it).

The base hexapod task and the quadruped are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

from draft.tasks.hexapod.base_env import make_base_env_cfg
from draft.tasks.hexapod.legs import FOOT_SITES
from draft.tasks.hexapod.runner_cfg import make_runner_cfg  # noqa: F401  (task API)

#: bar height at terrain level 0 and at the top level, metres (absolute); with ``climb`` the top is CLIMB_TOP
BAR_HEIGHT_RANGE = (0.02, 0.16)
#: top bar height with ``climb`` (M6 target: over half the nominal standing height, 0.09-0.13 m for the M6 designs)
CLIMB_TOP = 0.20
#: ``climb``: sole clearance kept above the highest terrain near a swing foot, metres
CLIMB_MARGIN = 0.02
#: ``climb``: half-width of the square looked at around each foot (yaw-aligned), metres; ray spacing CLIMB_RES
CLIMB_LOOK = 0.10
CLIMB_RES = 0.025
#: timber widths, metres (35 x 90/120, 45 x 140)
BAR_WIDTH_RANGE = (0.035, 0.045)
#: joist centres, metres
SPACINGS = (0.45, 0.60)
#: bar-free pad half-width around the spawn point, metres: the base env's reset puts the robot within +-0.5 m of it
#: at any yaw, and the largest footprint radius is ~0.55 m, so no foot starts inside a bar
SPAWN_PAD = 1.1
#: scan look-ahead beyond the stance footprint, metres (one bar spacing's third)
SCAN_MARGIN = 0.15


@dataclass(kw_only=True)
class JoistBarsTerrainCfg(SubTerrainCfg):
    """Parallel bars on a flat floor. ``axis`` "x": bars run along y (walking along x crosses them)."""

    bar_height_range: tuple[float, float] = BAR_HEIGHT_RANGE
    bar_width_range: tuple[float, float] = BAR_WIDTH_RANGE
    spacing: float = 0.45
    axis: str = "x"
    #: fixed bar height (overrides the difficulty ramp; used by the pass/fail test)
    bar_height: float | None = None
    pad: float = SPAWN_PAD

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        floor = make_plane(body, self.size, 0.0, center_zero=False)[0]
        geoms = [TerrainGeometry(geom=floor, color=(0.78, 0.76, 0.72, 1.0))]   # plasterboard
        h0, h1 = self.bar_height_range
        h = float(self.bar_height) if self.bar_height is not None else h0 + difficulty * (h1 - h0)
        w = float(rng.uniform(*self.bar_width_range))
        along, across = (0, 1) if self.axis == "x" else (1, 0)
        L = self.size[along]
        c = self.size[along] / 2
        # bars at half-spacing offsets from the origin (spawn), none within the pad
        n = int(np.floor((L / 2) / self.spacing))
        for k in range(-n, n):
            x = c + (k + 0.5) * self.spacing
            if abs(x - c) < self.pad:
                continue
            size = [0.0, 0.0, h / 2]
            size[along] = w / 2
            size[across] = self.size[across] / 2
            pos = [0.0, 0.0, h / 2]
            pos[along] = x
            pos[across] = self.size[across] / 2
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos)
            geoms.append(TerrainGeometry(geom=g, color=(0.80, 0.62, 0.36, 1.0)))       # timber
        origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geoms)


def swing_terrain_clearance(env, sensor_name: str, contact_name: str, foot_radius: float, margin: float,
                            asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum over swing feet of max(0, foot_radius + margin - clearance) x horizontal foot speed.

    ``clearance``: the foot centre's height above the highest terrain within the foot's ``foot_climb_scan`` square.
    One-sided: no cost for lifting higher (the base foot_clearance term also penalises that).
    """
    robot = env.scene[asset_cfg.name]
    clear = env.scene[sensor_name].data.heights                                   # [B, 6]
    swing = ~env.scene[contact_name].data.found.reshape(clear.shape).bool()
    speed = torch.norm(robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
    short = torch.clamp(foot_radius + margin - clear, min=0.0)
    return torch.sum(short * speed * swing, dim=1)


def terrain_levels_across(env, env_ids: torch.Tensor, command_name: str, asset_cfg=None,
                          promotion_fraction: float = 0.8, min_commanded_distance: float = 1.0) -> dict[str, torch.Tensor]:
    """mjlab's ``terrain_levels_vel`` with both distances taken across the bars of each env's column.

    Walked: |displacement along the bar normal| since the episode start. Commanded: |world-frame commanded
    displacement along the normal| plus, for episodes that ended early, the current command's normal component times
    the time left (as mjlab does). Envs commanded less than ``min_commanded_distance`` across the bars are neither
    promoted nor demoted (no evidence either way). Promotion needs ``promotion_fraction`` of the commanded crossing
    (capped at half the tile); demotion, less than half of it.
    """
    robot = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, UniformVelocityCommand)
    subs = list(gen.sub_terrains.values())
    normal_idx = torch.tensor([0 if getattr(c, "axis", "x") == "x" else 1 for c in subs], device=env.device)
    k = normal_idx[terrain.terrain_types[env_ids]]                      # 0: bars cross x, 1: bars cross y

    walked = (robot.data.root_link_pos_w[env_ids, :2] - cmd.episode_start_pos_w[env_ids]).gather(1, k[:, None])[:, 0].abs()
    heading = robot.data.heading_w[env_ids]
    vx, vy = cmd.vel_command_b[env_ids, 0], cmd.vel_command_b[env_ids, 1]
    vel_w = torch.stack([torch.cos(heading) * vx - torch.sin(heading) * vy,
                         torch.sin(heading) * vx + torch.cos(heading) * vy], dim=-1)
    time_left = (env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt).clamp(min=0.0)
    commanded = (cmd.commanded_displacement_w[env_ids].gather(1, k[:, None])[:, 0].abs()
                 + vel_w.gather(1, k[:, None])[:, 0].abs() * time_left)

    enough = commanded >= min_commanded_distance
    move_up = enough & (walked > torch.clamp(commanded * promotion_fraction, max=gen.size[0] / 2))
    move_down = enough & (walked < commanded * 0.5) & ~move_up
    if env.common_step_counter == 0:                                   # spawn pose, not a walked-to one
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max(),
           "promoted": move_up.float().sum(), "judged": enough.float().sum()}
    for i, name in enumerate(gen.sub_terrains):
        m = terrain.terrain_types == i
        if m.any():
            out[name] = levels[m].mean()
    return out


def joist_sub_terrains(bar_height: float | None = None) -> dict[str, JoistBarsTerrainCfg]:
    """Four columns: bars across x or y, at 450 or 600 mm centres."""
    return {f"joists_{a}_{int(s * 1000)}": JoistBarsTerrainCfg(proportion=0.25, axis=a, spacing=s, bar_height=bar_height)
            for a in ("x", "y") for s in SPACINGS}


def make_env_cfg(*, play: bool = False, actor_height_scan: bool = True, scan_resolution: float | None = 0.03,
                 scan_size: float | None = None, bar_height: float | None = None, climb: bool = False,
                 **base) -> ManagerBasedRlEnvCfg:
    """The base env on joists. ``bar_height`` fixes every bar (test); None ramps it with the terrain level.

    Other kwargs pass straight to ``make_base_env_cfg``.
    """
    cfg, ctx = make_base_env_cfg(play=play, **base)
    gen = cfg.scene.terrain.terrain_generator
    subs = joist_sub_terrains(bar_height)
    if climb:
        subs = {k: replace(v, bar_height_range=(BAR_HEIGHT_RANGE[0], CLIMB_TOP)) for k, v in subs.items()}
    gen = replace(gen, sub_terrains=subs, curriculum=True,
                  num_cols=4, num_rows=10, color_scheme="none")
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.sim.nconmax = None

    # finer torso scan, patch scaled with the legs
    if scan_size is not None:
        side = scan_size
    elif base.get("stance_feet"):
        side = 2.0 * (max(float(np.hypot(*xy)) for xy in base["stance_feet"].values()) + SCAN_MARGIN)
    else:
        side = 1.2 * ctx.s
    sensors = []
    for s_ in cfg.scene.sensors:
        # scan_resolution None keeps the base task's scan (to test a base-task policy on joists)
        if scan_resolution is not None and isinstance(s_, RayCastSensorCfg) and s_.name.startswith("terrain_scan"):
            s_ = replace(s_, pattern=GridPatternCfg(size=(side, side), resolution=scan_resolution))
        sensors.append(s_)
    cfg.scene.sensors = tuple(sensors)
    ctx.scan = {"size": side, "resolution": scan_resolution} if scan_resolution is not None else None

    if not actor_height_scan:
        cfg.observations["actor"].terms.pop("height_scan", None)
    ctx.actor_height_scan = actor_height_scan

    ctx.climb = climb
    if climb:
        look = GridPatternCfg(size=(2 * CLIMB_LOOK, 2 * CLIMB_LOOK), resolution=CLIMB_RES)
        cfg.scene.sensors = cfg.scene.sensors + (TerrainHeightSensorCfg(
            name="foot_climb_scan", frame=tuple(ObjRef(type="site", name=f, entity="robot") for f in FOOT_SITES),
            pattern=look, ray_alignment="yaw", max_distance=1.0, exclude_parent_body=True,
            include_geom_groups=(0,), reduction="min"),)
        old = cfg.rewards.pop("foot_clearance")
        cfg.rewards["swing_terrain_clearance"] = RewardTermCfg(
            func=swing_terrain_clearance, weight=old.weight,
            params={"sensor_name": "foot_climb_scan", "contact_name": "feet_ground_contact",
                    "foot_radius": ctx.foot_radius, "margin": CLIMB_MARGIN,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)})
        cfg.rewards.pop("lin_vel_z", None)

    cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(func=mdp.out_of_terrain_bounds)
    if not play and bar_height is None:
        base_term = ctx.base_curriculum["terrain_levels"]
        cfg.curriculum["terrain_levels"] = replace(base_term, func=terrain_levels_across)
    return cfg
