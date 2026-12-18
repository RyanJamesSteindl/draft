"""Hexapod over ceiling joists (hexapod-sim milestone M6, 18 Dec 2026).

The base hexapod env on a terrain of joist-like bars (box primitives) on a flat floor: bars 35-45 mm wide at 450 or
600 mm centres (the common ceiling-joist spacings), across x or across y (the robot is omnidirectional), height
rising with the terrain level. Sizes are absolute: the joists are the same for every design. mjlab's terrain-level
curriculum (terrain_levels_vel, kept by the base env as ``ctx.base_curriculum``) moves robots up levels as they cross.

Two switches for the obstacle study:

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
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import GridPatternCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

from draft.tasks.hexapod.base_env import make_base_env_cfg
from draft.tasks.hexapod.runner_cfg import make_runner_cfg  # noqa: F401  (task API)

#: bar height at terrain level 0 and at the top level, metres (absolute)
BAR_HEIGHT_RANGE = (0.02, 0.16)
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


def joist_sub_terrains(bar_height: float | None = None) -> dict[str, JoistBarsTerrainCfg]:
    """Four columns: bars across x or y, at 450 or 600 mm centres."""
    return {f"joists_{a}_{int(s * 1000)}": JoistBarsTerrainCfg(proportion=0.25, axis=a, spacing=s, bar_height=bar_height)
            for a in ("x", "y") for s in SPACINGS}


def make_env_cfg(*, play: bool = False, actor_height_scan: bool = True, scan_resolution: float | None = 0.03,
                 scan_size: float | None = None, bar_height: float | None = None, **base) -> ManagerBasedRlEnvCfg:
    """The base env on joists. ``bar_height`` fixes every bar (test); None ramps it with the terrain level.

    Other kwargs pass straight to ``make_base_env_cfg``.
    """
    cfg, ctx = make_base_env_cfg(play=play, **base)
    gen = cfg.scene.terrain.terrain_generator
    gen = replace(gen, sub_terrains=joist_sub_terrains(bar_height), curriculum=True,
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

    cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(func=mdp.out_of_terrain_bounds)
    if not play and bar_height is None:
        cfg.curriculum["terrain_levels"] = ctx.base_curriculum["terrain_levels"]
    return cfg
