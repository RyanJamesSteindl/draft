"""Hexapod over ceiling joists (hexapod-sim milestone M6, 18 Dec 2026).

The base hexapod env on a terrain of joist-like bars (box primitives) on a flat floor: bars 35-45 mm wide at 450 or
600 mm centres (the common ceiling-joist spacings), across x or across y (the robot is omnidirectional), height
rising with the terrain level. Sizes are absolute: the joists are the same for every design. The terrain-level
curriculum is ``terrain_levels_across``: mjlab's terrain_levels_vel with distance measured across the bars only
(M6, 18 Dec 2026: with the straight-line distance, robots commanded along the bars were promoted without crossing
any; training levels read 4.5-7 cm while the fixed-height test found about 3 cm).

Switches for the obstacle study:

* ``climb`` (default False; M6 step 1, 19 Dec 2026): drop the base task's flat-ground limits on stepping height.
  The base foot_clearance term pulls every swing foot to a fixed 6 cm above the ground directly under it (the
  sphere's centre; ~3 cm under the sole), penalising higher lifts too; the trained shelf robot lifted its sole
  1.4 cm (median) and stalled at 3-5 cm bars. ``climb`` replaces it with ``swing_terrain_clearance``: one-sided,
  the swing foot's sole kept ``CLIMB_MARGIN`` above the highest terrain within ``CLIMB_LOOK`` of it (a per-foot
  grid scan, ``foot_climb_scan``), no cost for lifting higher. It also drops the trunk vertical-velocity penalty
  (lin_vel_z: stepping up needs the trunk to rise). The tripod rhythm weight is a run-config value
  (gait_reward_weight).

* ``body_collision`` (default False; M6, 19 Dec 2026): the hexapod entity (the quadruped's ``_TERRAIN_COLLISION``)
  lets only the foot spheres touch the terrain; shanks, thighs, motors and the trunk passed through the bars (seen in
  the M6 videos). True makes the leg links, motors and the trunk mesh collide with the terrain too (not with the
  robot: they carry ``BODY_BIT`` as affinity only, which the joists terrain has in its contype and the feet do not),
  and ``body_terrain_contact`` charges each such part touching the terrain (trunk x2) in place of the base task's
  upper_leg_contact (which could never fire). Old runs are replayed with it off.

* ``progress`` (default False; M6, 19 Dec 2026): stopping at a bar kept 85-88 % of the reward per second
  (scripts/stall_check.py, docs/learnings.md): the speed kernel was wide (std 0.39 m/s against 0.26 m/s commands) and
  the rhythm, air-time and body-height terms paid a robot stepping in place. True: speed tracking on xy only with the
  std x ``PROGRESS_STD_SCALE``; the tripod rhythm, air-time and body-height terms multiplied by that same kernel;
  ``foot_stumble`` charges each foot touching a near-vertical face (|normal z| < ``STUMBLE_NZ``); with ``climb``,
  the swing clearance cost no longer scales with foot speed (a foot held against a face cost nothing).

* ``bar_curriculum`` (default False; M6, 20 Dec 2026): terrain levels from bars crossed (``terrain_levels_bars``)
  in place of distance across the bars. With distance, the 1.1 m bar-free spawn pad let robots be promoted without
  reaching a bar: circ_jsb trained to level 5.8 (bars ~12 cm) and crossed nothing above level 1 (4 cm).

* ``cross_bonus`` (default False; M6, 20 Dec 2026): ``bar_cross_bonus`` pays ``CROSS_BONUS`` once per new own-tile
  bar crossed in the commanded direction (furthest bar per side; back-and-forth pays once). Crossing a 7 cm bar paid
  about 4 % more per second than stalling in front of it (stall_check, circ_jsb).

* ``stance_grip`` (default False; M6, 20 Dec 2026): circ_jsx's feet did not stay planted (docs/learnings.md): 37-44 %
  of contacts were taps under 0.1 s, fewer than 3 feet were down 41-48 % of the time, and at 10 cm the feet scraped up
  the bar faces. True adds ``stance_slip`` (``SLIP_WEIGHT`` x the summed speed of each down foot's sphere bottom, 3D,
  so scraping up a face counts) and ``short_stance`` (``SHORT_STANCE_WEIGHT`` per lift-off x the fraction of the
  minimum stance it fell short by). The minimum stance is derived, not tuned: ``gait_duty`` / the speed table's top
  step rate, the shortest stance the gait clock ever asks for (0.21 s on the shelf robot). Contact is read through
  ``contact_by_leg`` (mjlab's ``feet_slip`` indexes raw sensor order and the foot centre).
  ``stance_grip_from`` (default 0 = from the start): the iteration at which both costs switch on (weights 0 before,
  via gait.reward_weight_stages). On from iteration 0 (circ_jsg, 21 Dec) a random policy's taps and slides cost more
  than walking earned and it learned to stand still; circ_jsx had learned to climb by ~1500 iterations (level 5.6).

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
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg, TerrainHeightSensorCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

from draft.tasks.hexapod.base_env import make_base_env_cfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from draft.tasks.hexapod.gait import contact_by_leg, reward_weight_stages
from draft.tasks.quadruped.runner_cfg import QuadrupedLocomotionRunnerCfg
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
#: ``body_collision``: non-foot robot geoms that touch the terrain (the XML's *_detail geoms stay visual-only)
LEG_PART_GEOMS = (r".*_yaw_mount_link_motor", r".*_yaw_link_(link|motor)", r".*_pitch_link_(link|motor)",
                  r".*_upper_leg_link_(link|motor)", r".*_lower_leg_link_link")
TRUNK_GEOMS = (r"torso_link_mesh",)
#: collision bit carried by the joists terrain (contype) and the non-foot robot geoms (conaffinity only)
BODY_BIT = 2
#: ``progress``: speed-tracking std as a share of the base task's
PROGRESS_STD_SCALE = 0.5
#: ``progress``: a foot contact whose normal has |z| below this is on a face (stumble)
STUMBLE_NZ = 0.5
#: ``progress``: weight per stumbling foot, per second
STUMBLE_WEIGHT = -0.5
#: ``cross_bonus``: reward per new bar crossed in the commanded direction (reward units, not per second). 3.0 = what
#: a stall costs in about 2 s (stall_check, circ_jsb: approach 4.1-4.8 /s, stalled 2.6-3.2 /s)
CROSS_BONUS = 3.0
#: a bar counts as crossed once the trunk is this far past its centre line (m)
CROSS_MARGIN = 0.10
#: ``bar_curriculum``: promote after this many commanded crossings in an episode; demote after none when the command
#: asked for at least this many
CURRICULUM_BARS = 2
#: ``stance_grip`` weights, set so circ_jsx's measured shuffle costs about 1 /s each (NUC check, 20 Dec: slip 0.85-1.2 /s,
#: short stance 1.1 /s at -0.07) and circ_jst's walk 0.5 + 0.17 /s; short_stance uses the sensor's substep contact time
SLIP_WEIGHT = -1.0
SHORT_STANCE_WEIGHT = -0.07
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
        floor.contype = 1 | BODY_BIT                   # feet (bit 1) as before; non-foot parts with body_collision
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
            g.contype = 1 | BODY_BIT
            geoms.append(TerrainGeometry(geom=g, color=(0.80, 0.62, 0.36, 1.0)))       # timber
        origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=geoms)


def swing_terrain_clearance(env, sensor_name: str, contact_name: str, foot_radius: float, margin: float,
                            asset_cfg: SceneEntityCfg, speed_scaled: bool = True) -> torch.Tensor:
    """Sum over swing feet of max(0, foot_radius + margin - clearance) x horizontal foot speed.

    ``clearance``: the foot centre's height above the highest terrain within the foot's ``foot_climb_scan`` square.
    One-sided: no cost for lifting higher (the base foot_clearance term also penalises that).
    """
    robot = env.scene[asset_cfg.name]
    clear = env.scene[sensor_name].data.heights                                   # [B, 6]
    swing = ~env.scene[contact_name].data.found.reshape(clear.shape).bool()
    speed = torch.norm(robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
    short = torch.clamp(foot_radius + margin - clear, min=0.0)
    if not speed_scaled:
        return torch.sum(short * swing, dim=1)
    return torch.sum(short * speed * swing, dim=1)


def _track_kernel(env, command_name: str, std: float) -> torch.Tensor:
    """exp(-|v_cmd - v|^2 / std^2) on the trunk's horizontal velocity (trunk frame); no vertical term."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    err = torch.sum(torch.square(cmd[:, :2] - robot.data.root_link_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-err / std ** 2)


def track_lin_vel_xy(env, command_name: str, std: float) -> torch.Tensor:
    """Speed tracking on the horizontal velocity only (stepping up needs vertical trunk speed)."""
    return _track_kernel(env, command_name, std)


def progress_gated(env, inner, inner_params: dict, command_name: str, std: float) -> torch.Tensor:
    """``inner`` (a reward function) times the speed-tracking kernel: paid only while the robot makes the
    commanded progress, so stepping in place in front of an obstacle earns little."""
    return inner(env, **inner_params) * _track_kernel(env, command_name, std)


def body_terrain_contact(env, leg_sensor: str, trunk_sensor: str) -> torch.Tensor:
    """Number of non-foot leg parts touching the terrain, plus 2 if the trunk does."""
    legs = env.scene[leg_sensor].data.found
    trunk = env.scene[trunk_sensor].data.found
    return (legs > 0).float().sum(dim=1) + 2.0 * (trunk > 0).any(dim=1).float()


def foot_stumble(env, sensor_name: str, nz: float) -> torch.Tensor:
    """Number of feet touching the terrain on a near-vertical face (contact normal |z| < ``nz``)."""
    d = env.scene[sensor_name].data
    on = d.found > 0                                                    # [B, 6]
    side = d.normal[..., 2].abs() < nz
    return (on & side).float().sum(dim=1)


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



class _BarProgress:
    """Per env: own-tile bars crossed this episode in the commanded direction (shared by ``bar_cross_bonus`` and
    ``terrain_levels_bars``; updated at most once per env step).

    A bar is crossed when the trunk is ``CROSS_MARGIN`` past its centre line, counted outward from the spawn on each
    side. Only the furthest bar reached on each side counts (stepping back and forth over one bar counts once). A new
    bar counts when the command's world-frame component across the bars points the way the robot crossed; a bar
    crossed against or without such a command is marked reached and never pays.
    """

    def __init__(self, env):
        terrain = env.scene.terrain
        gen = terrain.cfg.terrain_generator
        subs = list(gen.sub_terrains.values())
        offs = []
        for c in subs:
            ax = 0 if getattr(c, "axis", "x") == "x" else 1
            half = gen.size[ax] / 2
            n = int(np.floor(half / c.spacing))
            offs.append([(k + 0.5) * c.spacing for k in range(-n, n) if abs((k + 0.5) * c.spacing) >= c.pad])
        m = max(len(o) for o in offs)
        self.offs = torch.full((len(subs), m), float("nan"), device=env.device)
        for i, o in enumerate(offs):
            self.offs[i, :len(o)] = torch.tensor(o, device=env.device)
        pos = torch.where(self.offs > 0, self.offs, torch.full_like(self.offs, float("inf")))   # nan > 0 is False
        self.second = pos.sort(dim=1).values[:, CURRICULUM_BARS - 1] + CROSS_MARGIN   # distance to cross N bars ahead
        self.normal = torch.tensor([0 if getattr(c, "axis", "x") == "x" else 1 for c in subs], device=env.device)
        n_env = env.num_envs
        self.best = torch.zeros(n_env, 2, dtype=torch.long, device=env.device)        # furthest bar reached: + side, - side
        self.crossed = torch.zeros(n_env, dtype=torch.long, device=env.device)        # commanded crossings this episode
        self.new = torch.zeros(n_env, dtype=torch.long, device=env.device)
        self.step = -1

    def update(self, env, command_name: str) -> None:
        if env.common_step_counter == self.step:
            return
        self.step = env.common_step_counter
        terrain = env.scene.terrain
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term(command_name)
        fresh = env.episode_length_buf <= 1                                     # first step of an episode
        self.best[fresh] = 0
        self.crossed[fresh] = 0
        typ = terrain.terrain_types
        k = self.normal[typ]
        r = (robot.data.root_link_pos_w[:, :2] - terrain.env_origins[:, :2]).gather(1, k[:, None])[:, 0]
        offs = self.offs[typ]
        n_pos = ((offs > 0) & (r[:, None] > offs + CROSS_MARGIN)).sum(1)
        n_neg = ((offs < 0) & (r[:, None] < offs - CROSS_MARGIN)).sum(1)
        h = robot.data.heading_w
        vx, vy = cmd.vel_command_b[:, 0], cmd.vel_command_b[:, 1]
        vel_w = torch.stack([torch.cos(h) * vx - torch.sin(h) * vy, torch.sin(h) * vx + torch.cos(h) * vy], dim=-1)
        c_n = vel_w.gather(1, k[:, None])[:, 0]
        new_pos = (n_pos - self.best[:, 0]).clamp(min=0) * (c_n > 0.05)
        new_neg = (n_neg - self.best[:, 1]).clamp(min=0) * (c_n < -0.05)
        self.best[:, 0] = torch.maximum(self.best[:, 0], n_pos)
        self.best[:, 1] = torch.maximum(self.best[:, 1], n_neg)
        self.new = new_pos + new_neg
        self.crossed += self.new


def _bar_progress(env, command_name: str) -> _BarProgress:
    bp = getattr(env, "_joist_bar_progress", None)
    if bp is None:
        bp = _BarProgress(env)
        env._joist_bar_progress = bp
    bp.update(env, command_name)
    return bp


def bar_cross_bonus(env, command_name: str) -> torch.Tensor:
    """New own-tile bars crossed this step in the commanded direction, divided by the step (the reward manager
    multiplies by dt), so the weight is the reward per bar."""
    return _bar_progress(env, command_name).new.float() / env.step_dt


def stance_slip(env, sensor_name: str, foot_radius: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cost: summed speed (m/s) of each down foot's lowest material point (centre velocity + w x (0, 0, -r))."""
    asset = env.scene[asset_cfg.name]
    down = contact_by_leg(env, sensor_name).reshape(env.num_envs, -1) > 0
    v = asset.data.site_lin_vel_w[:, asset_cfg.site_ids]
    w = asset.data.site_ang_vel_w[:, asset_cfg.site_ids]
    r = torch.zeros_like(v)
    r[..., 2] = -foot_radius
    vb = v + torch.cross(w, r, dim=-1)
    return (vb.norm(dim=-1) * down).sum(-1)


def short_stance(env, sensor_name: str, min_stance: float) -> torch.Tensor:
    """Cost per lift-off: the fraction of ``min_stance`` (s) the contact that just ended fell short by, summed over
    feet; divided by the step so the reward manager's x dt leaves it per event."""
    down = contact_by_leg(env, sensor_name).reshape(env.num_envs, -1) > 0
    held = contact_by_leg(env, sensor_name, "last_contact_time").reshape(env.num_envs, -1)
    prev = getattr(env, "_joist_prev_down", None)
    if prev is None or prev.shape != down.shape:
        prev = down.clone()
    prev = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), down, prev)
    lift = prev & ~down
    short = ((min_stance - held).clamp(min=0.0) / min_stance) * lift
    env._joist_prev_down = down.clone()
    return short.sum(-1) / env.step_dt


def terrain_levels_bars(env, env_ids: torch.Tensor, command_name: str, asset_cfg=None) -> dict[str, torch.Tensor]:
    """Terrain levels from bars crossed (M6, 20 Dec 2026). ``terrain_levels_across`` promoted on distance; the
    bar-free spawn pad (``SPAWN_PAD``) let a robot commanded 1.0-1.4 m across reach 80 % without meeting a bar, and
    circ_jsb climbed to level 5.8 while crossing nothing above level 1. Promote: at least ``CURRICULUM_BARS``
    commanded crossings this episode. Demote: none, when the commanded walk across the bars (as
    ``terrain_levels_across`` measures it) reached the ``CURRICULUM_BARS``-th bar. Otherwise no change."""
    del asset_cfg
    bp = _bar_progress(env, command_name)
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    cmd = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    k = bp.normal[terrain.terrain_types[env_ids]]
    heading = robot.data.heading_w[env_ids]
    vx, vy = cmd.vel_command_b[env_ids, 0], cmd.vel_command_b[env_ids, 1]
    vel_w = torch.stack([torch.cos(heading) * vx - torch.sin(heading) * vy,
                         torch.sin(heading) * vx + torch.cos(heading) * vy], dim=-1)
    time_left = (env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt).clamp(min=0.0)
    commanded = (cmd.commanded_displacement_w[env_ids].gather(1, k[:, None])[:, 0].abs()
                 + vel_w.gather(1, k[:, None])[:, 0].abs() * time_left)
    crossed = bp.crossed[env_ids]
    move_up = crossed >= CURRICULUM_BARS
    move_down = (crossed == 0) & (commanded >= bp.second[terrain.terrain_types[env_ids]])
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max(), "promoted": move_up.float().sum(),
           "demoted": move_down.float().sum(), "bars_crossed": crossed.float().mean()}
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
                 body_collision: bool = False, progress: bool = False, bar_curriculum: bool = False,
                 cross_bonus: bool = False, stance_grip: bool = False, stance_grip_from: int = 0, **base) -> ManagerBasedRlEnvCfg:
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
                    "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES), "speed_scaled": not progress})
        cfg.rewards.pop("lin_vel_z", None)

    ctx.body_collision = body_collision
    if body_collision:
        robot = cfg.scene.entities["robot"]
        parts = CollisionCfg(geom_names_expr=LEG_PART_GEOMS + TRUNK_GEOMS, contype=0, conaffinity=BODY_BIT,
                             condim=3, priority=0, disable_other_geoms=False)
        cfg.scene.entities["robot"] = replace(robot, collisions=tuple(robot.collisions) + (parts,))
        cfg.scene.sensors = cfg.scene.sensors + tuple(
            ContactSensorCfg(name=n, primary=ContactMatch(mode="geom", pattern=pat, entity="robot"),
                             secondary=ContactMatch(mode="body", pattern="terrain"),
                             fields=("found",), reduce="none", num_slots=1)
            for n, pat in (("leg_terrain_contact", LEG_PART_GEOMS), ("trunk_terrain_contact", TRUNK_GEOMS)))
        old = cfg.rewards.pop("upper_leg_contact")
        cfg.rewards["body_terrain_contact"] = RewardTermCfg(
            func=body_terrain_contact, weight=old.weight,
            params={"leg_sensor": "leg_terrain_contact", "trunk_sensor": "trunk_terrain_contact"})

    ctx.progress = progress
    if progress:
        tr = cfg.rewards["track_linear_velocity"]
        std = float(tr.params["std"]) * PROGRESS_STD_SCALE
        cfg.rewards["track_linear_velocity"] = RewardTermCfg(
            func=track_lin_vel_xy, weight=tr.weight, params={"command_name": "twist", "std": std})
        for k in ("tripod_contact", "air_time", "base_height"):
            t = cfg.rewards.get(k)
            if t is not None:
                cfg.rewards[k] = RewardTermCfg(func=progress_gated, weight=t.weight,
                                               params={"inner": t.func, "inner_params": dict(t.params),
                                                       "command_name": "twist", "std": std})
        cfg.scene.sensors = cfg.scene.sensors + (ContactSensorCfg(
            name="feet_terrain_normal",
            primary=ContactMatch(mode="geom", pattern=(r".*_lower_leg_link_sphere",), entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "normal"), reduce="maxforce", num_slots=1),)
        cfg.rewards["foot_stumble"] = RewardTermCfg(
            func=foot_stumble, weight=STUMBLE_WEIGHT, params={"sensor_name": "feet_terrain_normal", "nz": STUMBLE_NZ})

    ctx.cross_bonus = cross_bonus
    if cross_bonus:
        cfg.rewards["bar_cross_bonus"] = RewardTermCfg(func=bar_cross_bonus, weight=CROSS_BONUS,
                                                       params={"command_name": "twist"})

    ctx.stance_grip = stance_grip
    if stance_grip:
        rates = (base.get("speed_table") or {}).get("step_rate")
        if not rates:
            raise ValueError("stance_grip derives the minimum stance from speed_table.step_rate; none given")
        ctx.min_stance = float(base.get("gait_duty", 0.5)) / max(rates)
        cfg.rewards["stance_slip"] = RewardTermCfg(
            func=stance_slip, weight=SLIP_WEIGHT,
            params={"sensor_name": "feet_ground_contact", "foot_radius": ctx.foot_radius,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)})
        cfg.rewards["short_stance"] = RewardTermCfg(
            func=short_stance, weight=SHORT_STANCE_WEIGHT,
            params={"sensor_name": "feet_ground_contact", "min_stance": ctx.min_stance})
        ctx.stance_grip_from = int(stance_grip_from)
        if stance_grip_from > 0 and not play:
            at = int(stance_grip_from) * QuadrupedLocomotionRunnerCfg.num_steps_per_env
            full = {"stance_slip": SLIP_WEIGHT, "short_stance": SHORT_STANCE_WEIGHT}
            for name in full:
                cfg.rewards[name].weight = 0.0
            cfg.curriculum["stance_grip"] = CurriculumTermCfg(
                func=reward_weight_stages, params={"stages": {n: [(0, 0.0), (at, w)] for n, w in full.items()}})

    cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(func=mdp.out_of_terrain_bounds)
    ctx.bar_curriculum = bar_curriculum
    if not play and bar_height is None:
        base_term = ctx.base_curriculum["terrain_levels"]
        cfg.curriculum["terrain_levels"] = replace(
            base_term, func=terrain_levels_bars if bar_curriculum else terrain_levels_across)
    return cfg
