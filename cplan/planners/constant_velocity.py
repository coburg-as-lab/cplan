"""Constant-velocity baseline: drive straight ahead at the current speed.

Stand-alone planner "constant_velocity", also the fallback of the composites (cplan.compose). Output:
6 waypoints at t = 0.5 ... 3 s along +y in the planning frame (x right, y forward, metres).
"""

from dataclasses import dataclass

import numpy as np

from ..interface import DT, N_STEPS, PerceptionFrame, PlanOutput
from .base import Params, Planner


@dataclass
class CVParams(Params):
    """No parameters."""


class ConstantVelocity(Planner):
    """Drive straight ahead (+y) at the current speed. Sanity baseline for pipeline and metrics."""

    name = "constant_velocity"
    Params = CVParams

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Drive straight ahead at max(ego_speed, 0).

        Args:
            frame: The perception frame (only ego_speed is used).

        Returns:
            PlanOutput with waypoints (0, v t) for t = 0.5 ... 3 s.
        """
        t = DT * np.arange(1, N_STEPS + 1)
        return PlanOutput(np.stack([np.zeros_like(t), max(frame.ego_speed, 0.0) * t], axis=1))
