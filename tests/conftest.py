"""Shared setup of the core tests.

- ``make_frame`` builds a synthetic PerceptionFrame (straight road, optional agents) for planner tests.
- The ``nuplan`` marker skip lives in the repository's top-level conftest.py (it also covers examples/nuplan/tests).
"""

import numpy as np
import pytest

from cplan.interface import N_STEPS, Agents, PerceptionFrame


def empty_agents() -> Agents:
    return Agents(
        xy=np.zeros((0, 2)),
        size=np.zeros((0, 2)),
        yaw=np.zeros(0),
        vel=np.zeros((0, 2)),
        labels=np.zeros(0, dtype=int),
        scores=np.zeros(0),
        forecasts=np.zeros((0, 1, 12, 2)),
        mode_probs=np.zeros((0, 1)),
    )


def straight_road_frame(
    ego_speed: float = 5.0, road_half_width: float = 4.0, agents: Agents = None, command: int = 2
) -> PerceptionFrame:
    """Ego at the origin heading +y on a straight road |x| <= road_half_width (MAP_GRID: 0.512 m cells,
    cell centres at (idx - 100) * 0.512)."""
    cols = (np.arange(200) - 100) * 0.512
    drivable = np.zeros((200, 200), dtype=bool)
    drivable[:, np.abs(cols) <= road_half_width] = True
    return PerceptionFrame(
        token="synthetic",
        scene="synthetic",
        index=0,
        command=command,
        ego_speed=ego_speed,
        ego_accel=0.0,
        ego_yaw_rate=0.0,
        agents=agents if agents is not None else empty_agents(),
        occupancy=np.zeros((5, 200, 200), dtype=bool),
        drivable=drivable,
        lanes=np.zeros((3, 200, 200), dtype=bool),
        uniad_plan=np.zeros((N_STEPS, 2)),
        uniad_plan_pre_optim=np.zeros((N_STEPS, 2)),
    )


@pytest.fixture
def make_frame():
    """Factory fixture: make_frame(ego_speed=5.0, road_half_width=4.0, agents=None, command=2)."""
    return straight_road_frame
