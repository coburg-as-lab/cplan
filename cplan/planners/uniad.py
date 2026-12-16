"""Reference baselines that replay the perception model's own plans stored in the frame (no planning here).

Stand-alone planners "uniad" (frame.uniad_plan) and "uniad_pre_optim" (frame.uniad_plan_pre_optim),
6 waypoints at t = 0.5 ... 3 s in the planning frame (x right, y forward, metres). The names come from UniAD, the
end-to-end model whose plans these fields held on nuScenes; any model that outputs a plan can fill them.
"""

from dataclasses import dataclass

from ..interface import PerceptionFrame, PlanOutput
from .base import Params, Planner


@dataclass
class UniADParams(Params):
    """No parameters."""


class UniADPlan(Planner):
    """The perception model's own final plan (`frame.uniad_plan`; UniAD: after its collision optimizer). Baseline."""

    name = "uniad"
    Params = UniADParams

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Return frame.uniad_plan as the plan.

        Args:
            frame: The perception frame.

        Returns:
            PlanOutput with the model's final plan.
        """
        return PlanOutput(frame.uniad_plan)


class UniADPlanPreOptim(UniADPlan):
    """The model's plan before post-processing (`frame.uniad_plan_pre_optim`; UniAD: before its collision optimizer)."""

    name = "uniad_pre_optim"

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Return frame.uniad_plan_pre_optim as the plan.

        Args:
            frame: The perception frame.

        Returns:
            PlanOutput with the model's plan before post-processing.
        """
        return PlanOutput(frame.uniad_plan_pre_optim)
