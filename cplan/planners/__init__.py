"""Planner registry and factory.

Each stand-alone planner lives in its own module and is registered in REGISTRY by name; composites
`"<path source>+<trajectory planner>"` come from cplan.compose and the "cv:" prefix from cplan.predict.

Usage:

```python
planner = get_planner("lattice")                            # stand-alone planner
planner = get_planner("astar+st", **{"traj.margin": 0.5})   # path source + trajectory planner
planner = get_planner("cv:refline+lattice")                 # constant-velocity agent predictions
out = planner.plan(frame)                                   # PlanOutput, out.traj (N_STEPS, 2)
```
"""

import importlib

from .base import Params, Planner

__all__ = ["REGISTRY", "Params", "Planner", "get_planner"]

# name -> "module:Class"; modules are imported lazily so one broken planner does not break the rest
REGISTRY = {
    "constant_velocity": "constant_velocity:ConstantVelocity",
    "uniad": "uniad:UniADPlan",
    "uniad_pre_optim": "uniad:UniADPlanPreOptim",
    "dwa": "dwa:DWAPlanner",
    "lattice": "lattice:LatticePlanner",
    "astar": "astar:AStarPlanner",
    "hybrid_astar": "astar:HybridAStarPlanner",
    "rrt_star": "rrt_star:RRTStarPlanner",
    "optim": "optim:OptimPlanner",
}


def get_planner(name: str, **params) -> Planner:
    """Build a planner by name: a stand-alone planner or a composite `"<path source>+<trajectory planner>"`.

    Prefix "cv:" runs it with constant-velocity agent predictions instead of the frame's forecasts
    (cplan.predict). Planner modules are imported lazily.

    Args:
        name: A REGISTRY key, `"<source>+<traj>"` with a key of cplan.compose.PATH_SOURCES and one of
            cplan.compose.TRAJ_PLANNERS, optionally prefixed with "cv:".
        **params: Params overrides; composites take prefixed keys ("src.", "traj.", "goal.") and
            unprefixed keys for CompositeParams.

    Returns:
        The planner (a Planner, or a CVPrediction wrapper for "cv:" names).

    Raises:
        KeyError: Unknown planner, path source or trajectory planner name.
        ValueError: Unknown param name or prefix.

    Example:
        ```python
        from cplan.planners import get_planner

        planner = get_planner("lattice", v_max=12.0)
        out = planner.plan(frame)  # frame: cplan.interface.PerceptionFrame
        out.traj                   # (6, 2) float64 waypoints at t = 0.5 ... 3 s
        ```
    """
    if name.startswith("cv:"):
        from ..predict import CVPrediction

        return CVPrediction(get_planner(name[3:], **params))
    if "+" in name:
        from ..compose import Composite

        src, traj = name.split("+", 1)
        return Composite(src, traj, **params)
    if name not in REGISTRY:
        raise KeyError(
            f"unknown planner {name!r}; known: {sorted(REGISTRY)}, or '<path source>+<trajectory planner>' "
            "(cplan.compose.PATH_SOURCES, TRAJ_PLANNERS), optionally prefixed 'cv:'"
        )
    mod, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), cls)(**params)
