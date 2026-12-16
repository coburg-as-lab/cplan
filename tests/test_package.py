"""Import smoke tests: the package and its planner registry load without the optional benchmark dependencies."""

import numpy as np

import cplan
from cplan.compose import PATH_SOURCES, TRAJ_PLANNERS
from cplan.interface import N_STEPS, PlanOutput
from cplan.planners import REGISTRY, get_planner

STAND_ALONE = {
    "constant_velocity",
    "uniad",
    "uniad_pre_optim",
    "dwa",
    "lattice",
    "astar",
    "hybrid_astar",
    "rrt_star",
    "optim",
}


def test_import():
    assert cplan.__name__ == "cplan"


def test_registry_lists_planners():
    assert set(REGISTRY) >= STAND_ALONE
    assert {"refline", "astar", "hybrid_astar", "rrt_star", "route"} <= set(PATH_SOURCES)
    assert {"speed", "st", "lattice", "optim", "dwa"} <= set(TRAJ_PLANNERS)


def test_constant_velocity_plans(make_frame):
    out = get_planner("constant_velocity").plan(make_frame(ego_speed=4.0))
    assert isinstance(out, PlanOutput)
    assert out.traj.shape == (N_STEPS, 2)
    np.testing.assert_allclose(out.traj[:, 0], 0.0)
    np.testing.assert_allclose(out.traj[-1, 1], 4.0 * 3.0)


def test_composite_name_and_params():
    planner = get_planner("refline+speed", **{"traj.v_max": 10.0})
    assert planner.name == "refline+speed"
    params = planner.params()
    assert params["traj.v_max"] == 10.0
    assert "goal.source" in params


def test_cv_prefix_wraps_planner(make_frame):
    planner = get_planner("cv:constant_velocity")
    assert planner.name == "cv:constant_velocity"
    out = planner.plan(make_frame())
    assert out.info["prediction"] == "constant_velocity"
