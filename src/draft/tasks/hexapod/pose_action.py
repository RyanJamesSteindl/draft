"""Joint-position action whose offset follows the commanded body height (hexapod-sim M3).

mjlab's ``JointPositionAction`` adds the default joint pose to the scaled action. With a body
height command, one fixed pose suits only one height: at the ends of the range the policy has to
hold its joints far from it (hexapod-sim, 29 Nov 2026: standing sag and slow walking at 0.45 m).
``HeightPoseAction`` instead adds a pose interpolated linearly by each env's commanded height,
from a table of poses solved at several heights (each with the feet at that height's stance
centres). Outside the table's heights the end pose is used.

The observations are unchanged: ``joint_pos_rel`` is still relative to the entity's default pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HeightPoseActionCfg(JointPositionActionCfg):
    command_name: str = "twist"
    #: Body heights the poses are solved at, ascending.
    pose_heights: tuple[float, ...] = ()
    #: One {joint name: angle} per height in ``pose_heights``.
    poses: tuple[dict[str, float], ...] = field(default_factory=tuple)

    def build(self, env: "ManagerBasedRlEnv") -> "HeightPoseAction":
        return HeightPoseAction(self, env)


class HeightPoseAction(JointPositionAction):
    def __init__(self, cfg: HeightPoseActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg=cfg, env=env)
        if len(cfg.pose_heights) < 2 or len(cfg.poses) != len(cfg.pose_heights):
            raise ValueError("HeightPoseAction needs two or more pose heights, one pose each")
        if list(cfg.pose_heights) != sorted(cfg.pose_heights):
            raise ValueError("pose_heights must be ascending")
        self._env = env
        self._h = torch.tensor(cfg.pose_heights, dtype=torch.float32, device=self.device)
        # (H, n_targets) in this term's joint order
        self._table = torch.tensor([[p[n] for n in self._target_names] for p in cfg.poses],
                                   dtype=torch.float32, device=self.device)

    def pose_at(self, h: torch.Tensor) -> torch.Tensor:
        """(N, n_targets) pose for body heights h (N,), linear between the table's heights."""
        hc = h.clamp(self._h[0], self._h[-1])
        i = torch.searchsorted(self._h, hc.contiguous(), right=True).clamp(1, len(self._h) - 1)
        h0, h1 = self._h[i - 1], self._h[i]
        w = ((hc - h0) / (h1 - h0)).unsqueeze(-1)
        return self._table[i - 1] * (1 - w) + self._table[i] * w

    def process_actions(self, actions: torch.Tensor):
        term = self._env.command_manager.get_term(self.cfg.command_name)
        self._offset = self.pose_at(term.height_command)
        super().process_actions(actions)
