"""Hexapod EntityCfg: the quadruped's, with the stance read from a hexapod leg.

Actuators (DcMotor torque-speed groups, PD gains per N·m), foot-only collision
and the robot spec are the quadruped task's own, imported unchanged, so the
hexapod trains under the same actuator model as the M0 control.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from draft.tasks.hexapod.legs import default_stance
from draft.tasks.quadruped.quadruped_entity import (
    _TERRAIN_COLLISION,  # matches .*_lower_leg_link_sphere: all six feet
    _actuator_cfgs_from_xml,
    _build_robot_spec,
)
from draft.tasks.quadruped.speed_limits import _resolve_robot_xml


def device_actuator_cfgs(xml_path: Path, device: dict) -> tuple:
    """The task's DcMotor groups (same kp, kd, effort, no-load speed) as device actuators (hexapod-sim
    M5b′ A3, draft/src/draft/tasks/device_actuator.py). ``device``: DeviceActuatorCfg fields (motor
    constant, resistance, vmax, t_elec, enc_bits, friction budget) plus delay_min_lag/delay_max_lag
    (bus latency in physics steps)."""
    from dataclasses import fields as dc_fields

    from draft.tasks.device_actuator import DeviceActuatorCfg
    out = []
    device = dict(device)
    # hexapod-sim M5d (7 Dec 2026): per motor class K and R, matched to a group by its peak torque and
    # no-load speed (the groups merge joints with identical parameters); unmatched groups keep the
    # shared values. [{"effort", "velocity", "motor_const", "resistance"}, ...]
    classes = device.pop("motor_classes", None) or []
    allowed = {f.name for f in dc_fields(DeviceActuatorCfg)}
    unknown = set(device) - allowed
    if unknown:
        raise ValueError(f"unknown device fields: {sorted(unknown)}")
    for g in _actuator_cfgs_from_xml(xml_path):
        base = {f.name: getattr(g, f.name) for f in dc_fields(g) if f.name in allowed}
        own = {}
        for c in classes:
            if (abs(float(g.effort_limit) - c["effort"]) < 1e-3 * c["effort"]
                    and abs(float(g.velocity_limit) - c["velocity"]) < 1e-3 * c["velocity"]):
                own = {"motor_const": float(c["motor_const"]), "resistance": float(c["resistance"])}
                break
        out.append(DeviceActuatorCfg(**{**base, **device, **own}))
    return tuple(out)


def make_hexapod_entity_cfg(xml_path: Path | str, init_height: float,
                            geom_group: int | None = None,
                            joint_pos: dict[str, float] | None = None,
                            device: dict | None = None) -> EntityCfg:
    """As ``make_quadruped_entity_cfg``, for six legs. ``joint_pos`` overrides the nominal
    crouch (the default pose: the reset pose and the actions' zero). ``device``: drive the joints
    with the actuator device model instead of the DcMotor groups (None: unchanged)."""
    xml_path = _resolve_robot_xml(Path(xml_path))
    captured = xml_path
    return EntityCfg(
        spec_fn=lambda: _build_robot_spec(captured, geom_group),
        articulation=EntityArticulationInfoCfg(
            actuators=(device_actuator_cfgs(xml_path, device) if device is not None
                       else _actuator_cfgs_from_xml(xml_path)),
            soft_joint_pos_limit_factor=0.9,
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, init_height),
            joint_pos=joint_pos if joint_pos is not None else default_stance(xml_path),
            joint_vel={".*": 0.0},
        ),
        collisions=(_TERRAIN_COLLISION,),
    )
