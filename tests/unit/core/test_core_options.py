"""Invalid string options fail loudly with ConfigurationError instead of a silent fallback plan."""

import pytest
from core_frames import make_frame

from cplan.planners import get_planner
from cplan.planners.base import ConfigurationError


@pytest.mark.parametrize("name, prefix", [("dwa", ""), ("refline+dwa", "traj.")])
def test_dwa_unknown_offroad_mode(name, prefix):
    planner = get_planner(name, **{prefix + "offroad_mode": "no_such_mode"})
    with pytest.raises(ConfigurationError, match="offroad_mode"):
        planner.plan(make_frame())


def test_optim_unknown_select_offroad():
    with pytest.raises(ConfigurationError, match="select_offroad"):
        get_planner("optim", select_offroad="no_such_mode")


def test_rrt_star_unknown_speed_target():
    with pytest.raises(ConfigurationError, match="speed_target"):
        get_planner("rrt_star", speed_target="no_such_target")
    assert get_planner("rrt_star", speed_target="v_max").p.speed_target == "v_max"
