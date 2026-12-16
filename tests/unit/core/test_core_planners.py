"""All registered planners and the main composites on synthetic frames: shape, finiteness, sanity,
determinism and the registry (get_planner incl. "cv:" and "+" names)."""

import numpy as np
import pytest
from core_frames import STOPPED_CAR_Y, make_frame, scenarios

from cplan.collision import CollisionChecker
from cplan.compose import PATH_SOURCES, TRAJ_PLANNERS, Composite
from cplan.interface import N_STEPS, PlanOutput
from cplan.planners import REGISTRY, get_planner
from cplan.predict import CVPrediction
from cplan.vehicle import ego_vehicle

SOURCES = [s for s in PATH_SOURCES if s != "route"]  # "route" needs nuPlan frames
COMPOSITES = [f"{s}+{t}" for s in SOURCES for t in TRAJ_PLANNERS]
ALL = list(REGISTRY) + COMPOSITES + ["cv:lattice", "cv:refline+st"]
# the NLP planners take a few seconds per case
ALL_P = [pytest.param(n, marks=pytest.mark.slow) if "optim" in n else n for n in ALL]

# planners that must stop behind a stopped car in a single-lane road (on a wide road some pass it)
STOPPERS = ["refline+speed", "refline+st", "astar+st", "dwa", "refline+dwa", "lattice"]

SCENARIOS = scenarios()


@pytest.fixture(scope="module")
def planners():
    """One instance per name (construction JIT-compiles numba kernels / builds the NLP once)."""
    return {}


def _get(cache, name):
    if name not in cache:
        cache[name] = get_planner(name)
    return cache[name]


# ----------------------------------------------------------------------------- registry


def test_registry_names():
    for name in REGISTRY:
        p = get_planner(name)
        assert p.name == name
        assert isinstance(p.params(), dict)
    with pytest.raises(KeyError):
        get_planner("no_such_planner")


def test_unknown_params_rejected():
    with pytest.raises(ValueError, match="unknown params"):
        get_planner("lattice", no_such_param=1)
    with pytest.raises(ValueError, match="unknown params"):
        get_planner("refline+st", **{"traj.no_such_param": 1})
    with pytest.raises(ValueError, match="prefixes"):
        get_planner("refline+st", **{"foo.bar": 1})
    # goal.* keys are checked like the others (they used to raise TypeError from dataclasses.replace)
    with pytest.raises(ValueError, match=r"unknown params \['goal.no_such_param'\]"):
        get_planner("refline+st", **{"goal.no_such_param": 1})


def test_unknown_names_list_the_known_ones():
    with pytest.raises(KeyError, match="known"):
        get_planner("no_such_planner")
    with pytest.raises(KeyError, match="unknown path source 'nope'"):
        get_planner("nope+st")
    with pytest.raises(KeyError, match="unknown trajectory planner 'nope'"):
        get_planner("refline+nope")


def test_param_overrides():
    p = get_planner("refline+st", **{"traj.margin": 0.7, "goal.margin": 3.0, "goal_mode": "own"})
    assert isinstance(p, Composite) and p.name == "refline+st"
    prm = p.params()
    assert prm["traj.margin"] == 0.7 and prm["goal.margin"] == 3.0 and prm["goal_mode"] == "own"
    assert p.traj.p.margin == 0.7 and p.goal_params.margin == 3.0


def test_cv_prefix():
    p = get_planner("cv:refline+st", **{"traj.margin": 0.7})
    assert isinstance(p, CVPrediction) and p.name == "cv:refline+st"
    assert p.params()["traj.margin"] == 0.7
    out = p.plan(SCENARIOS["oncoming"])
    assert out.info["prediction"] == "constant_velocity"
    assert "prediction" not in SCENARIOS["oncoming"].extra  # input frame untouched


# ----------------------------------------------------------------------------- every planner, every scenario


@pytest.mark.parametrize("name", ALL_P)
def test_finite_trajectory(planners, name):
    p = _get(planners, name)
    for key, frame in SCENARIOS.items():
        p.reset()
        out = p.plan(frame)
        assert isinstance(out, PlanOutput), (name, key)
        assert out.traj.shape == (N_STEPS, 2), (name, key)
        assert np.isfinite(out.traj).all(), (name, key)
        assert not out.info.get("fallback"), (name, key, out.info.get("fallback"))


@pytest.mark.parametrize("name", ALL_P)
def test_deterministic(planners, name):
    p = _get(planners, name)
    for frame in (SCENARIOS["oncoming"], SCENARIOS["curve_left"]):
        p.reset()
        a = p.plan(frame).traj
        p.reset()
        b = p.plan(frame).traj
        assert np.array_equal(a, b)
    # a fresh instance gives the same result too
    q = get_planner(name)
    p.reset()
    assert np.array_equal(q.plan(SCENARIOS["oncoming"]).traj, p.plan(SCENARIOS["oncoming"]).traj)


# ----------------------------------------------------------------------------- behaviour


def test_baselines():
    frame = make_frame(speed=4.0)
    cv = get_planner("constant_velocity").plan(frame).traj
    assert cv[:, 0] == pytest.approx(0.0) and cv[:, 1] == pytest.approx(4.0 * 0.5 * np.arange(1, 7))
    assert np.array_equal(get_planner("uniad").plan(frame).traj, frame.uniad_plan)
    assert np.array_equal(get_planner("uniad_pre_optim").plan(frame).traj, frame.uniad_plan_pre_optim)


@pytest.mark.parametrize("name", STOPPERS)
def test_stops_before_stopped_car_in_single_lane(planners, name):
    frame = SCENARIOS["blocked_lane"]
    p = _get(planners, name)
    p.reset()
    traj = p.plan(frame).traj
    rear_of_lead = STOPPED_CAR_Y - 4.5 / 2
    assert traj[:, 1].max() + ego_vehicle().front < rear_of_lead, traj
    assert np.all(np.diff(traj[:, 1]) >= -1e-6)  # no reversing
    assert CollisionChecker(frame).clearance(traj).min() > 0


@pytest.mark.parametrize("name", ["optim", "refline+optim", "astar+optim"])
def test_optim_avoids_stopped_car_in_single_lane(planners, name):
    frame = SCENARIOS["blocked_lane"]
    p = _get(planners, name)
    p.reset()
    out = p.plan(frame)
    assert CollisionChecker(frame).clearance(out.traj).min() > 0, (out.traj, out.info.get("chosen"))


@pytest.mark.parametrize("name", ["refline+st", "lattice", "refline+speed", "optim"])
def test_keeps_speed_on_free_road(planners, name):
    p = _get(planners, name)
    p.reset()
    traj = p.plan(SCENARIOS["straight"]).traj
    step = np.diff(np.r_[0.0, traj[:, 1]])
    assert step.min() > 0.5 * 8.0 * 0.5  # does not brake for nothing
    assert np.abs(traj[:, 0]).max() < 1.0  # stays in the lane


@pytest.mark.parametrize("name", ["refline+st", "lattice", "astar+st", "hybrid_astar+st", "rrt_star+st"])
def test_follows_left_curve(planners, name):
    p = _get(planners, name)
    p.reset()
    traj = p.plan(SCENARIOS["curve_left"]).traj
    assert traj[-1, 0] < -0.5  # turns left (-x)
