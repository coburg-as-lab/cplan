"""ClassicalNuPlanPlanner from every frozen preset: hydra instantiation, and one planning step on a synthetic
scenario built from the real nuPlan map (Las Vegas): ego on a lane at 5 m/s, a slower lead vehicle ahead.

Needs nuplan-devkit + tuplan_garage (+ hydra) and NUPLAN_MAPS_ROOT. Run on a node-local copy of the maps:
readers of the Boston map.gpkg (SQLite WAL mode) can hang on network file systems.
"""

import os

import numpy as np
import pytest

pytest.importorskip("nuplan")
pytest.importorskip("tuplan_garage")

from cplan_nuplan import presets  # noqa: E402

pytestmark = pytest.mark.nuplan
PRESETS = presets.final_preset_names()
MAP_NAME = "us-nv-las-vegas-strip"


@pytest.mark.parametrize("name", PRESETS)
def test_instantiate_with_hydra(name):
    pytest.importorskip("hydra")
    from cplan_nuplan.adapter import ClassicalNuPlanPlanner, effective_params, flatten_params

    planner = presets.build_planner(name)
    assert isinstance(planner, ClassicalNuPlanPlanner)
    cfg = presets.load_preset(name)
    assert planner.name() == f"Classical[{cfg['planner_name']}]"
    # every planner param of the preset is a known param of the cplan planner
    eff = effective_params(cfg["planner_name"], flatten_params(cfg["planner_params"]))
    assert eff
    # the same planner without hydra
    plain = presets.build_planner(name, use_hydra=False)
    assert plain._opt == planner._opt and plain._planner_params == planner._planner_params


@pytest.mark.parametrize(
    "override",
    [{"native_dense": False}, {"speed_limit_scale": 0.9}, {"drivable_layers": "navsim"}, {"time_advance": 0.1}],
)
def test_instantiate_with_overrides(override):
    pytest.importorskip("hydra")
    planner = presets.build_planner("classical_route_lattice_final", override)
    key, value = next(iter(override.items()))
    assert planner._opt[key] == value


# ----------------------------------------------------------------------------- synthetic scenario


@pytest.fixture(scope="module")
def scenario():
    root = os.environ.get("NUPLAN_MAPS_ROOT")
    if not root or not os.path.isdir(os.path.join(root, MAP_NAME)):
        pytest.skip("NUPLAN_MAPS_ROOT with the Las Vegas map is not available")
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    map_api = get_maps_api(root, os.environ.get("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"), MAP_NAME)
    fids = sorted(map_api._get_vector_map_layer(SemanticMapLayer.LANE)["lane_fid"].tolist())
    for fid in fids[:300]:
        lane = map_api.get_map_object(str(fid), SemanticMapLayer.LANE)
        chain, length = [lane], 0.0
        while length < 150.0 and len(chain) < 20:
            obj = chain[-1]
            length += obj.baseline_path.length
            nxt = sorted(obj.outgoing_edges, key=lambda e: str(e.id))
            if not nxt:
                break
            chain.append(nxt[0])
        if length >= 150.0 and lane.baseline_path.length > 30.0:
            break
    else:
        pytest.skip("no lane with 150 m of successors found")
    roadblocks = list(dict.fromkeys(str(o.get_roadblock_id()) for o in chain))
    return map_api, chain, roadblocks


def _inputs(map_api, chain, roadblocks, step=0):
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    path = chain[0].baseline_path.discrete_path
    p0, lead = path[2], path[min(len(path) - 1, 25)]
    vp = get_pacifica_parameters()
    t0 = 1_000_000_000 + step * 100_000

    def ego(t_us):
        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(p0.x, p0.y, p0.heading),
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(t_us),
            vehicle_parameters=vp,
        )

    def obs(t_us):
        agent = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(lead.x, lead.y, lead.heading), 4.5, 1.9, 1.6),
            StateVector2D(3.0 * np.cos(lead.heading), 3.0 * np.sin(lead.heading)),
            SceneObjectMetadata(t_us, "lead", 1, "lead"),
        )
        return DetectionsTracks(TrackedObjects([agent]))

    times = [t0 - 100_000, t0]
    history = SimulationHistoryBuffer.initialize_from_list(2, [ego(t) for t in times], [obs(t) for t in times], 0.1)
    end = chain[-1].baseline_path.discrete_path[-1]
    init = PlannerInitialization(
        route_roadblock_ids=roadblocks, mission_goal=StateSE2(end.x, end.y, end.heading), map_api=map_api
    )
    inp = PlannerInput(iteration=SimulationIteration(TimePoint(t0), step), history=history, traffic_light_data=[])
    return init, inp


def _plan(name, scenario):
    map_api, chain, roadblocks = scenario
    planner = presets.build_planner(name, use_hydra=False)
    init, inp = _inputs(map_api, chain, roadblocks)
    planner.initialize(init)
    traj = planner.compute_planner_trajectory(inp)
    states = traj.get_sampled_trajectory()
    xy = np.array(
        [
            [s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, s.dynamic_car_state.rear_axle_velocity_2d.x]
            for s in states
        ]
    )
    return planner, traj, xy


@pytest.mark.slow
@pytest.mark.parametrize("name", PRESETS)
def test_plan_one_step(name, scenario):
    planner, traj, xy = _plan(name, scenario)
    assert planner._stats["errors"] == 0, planner._stats  # no adapter fallback (braking)
    assert traj.end_time.time_us - traj.start_time.time_us >= 8_000_000 - 1
    assert np.all(np.isfinite(xy))
    # starts at the ego and moves forward along its heading
    p0 = scenario[1][0].baseline_path.discrete_path[2]
    np.testing.assert_allclose(xy[0, :2], [p0.x, p0.y], atol=1e-6)
    fwd = (xy[-1, :2] - xy[0, :2]) @ [np.cos(p0.heading), np.sin(p0.heading)]
    assert fwd > 1.0
    # deterministic: a fresh planner gives the identical trajectory
    _, _, xy2 = _plan(name, scenario)
    np.testing.assert_array_equal(xy, xy2)
