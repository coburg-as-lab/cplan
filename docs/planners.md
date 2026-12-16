# Planners

The planners follow a path and trajectory planning lecture: grid and sampling-based path search,
then trajectory generation along or around the path. Each section gives the idea, where the code
lives and the parameters that matter most in practice. The full parameter list with defaults is the
`Params` dataclass of each class; every number a planner uses lives there.

Names in `code` are the keys for `cplan.planners.get_planner` (see [Interface](interface.md)).
In a composite, path-source parameters take the prefix `src.` and trajectory-planner parameters
`traj.`; e.g. `get_planner("astar+st", **{"src.w_divider": 4.0, "traj.margin": 0.5})`.

| | path sources (where) | | trajectory planners (when / how fast) |
|---|---|---|---|
| `refline` | reference line fitted into the drivable mask | `speed` | speed caps and stop points along the fixed path |
| `route` | route centreline given by the adapter (nuPlan example) | `st` | s-t graph search (DP + smoothing) along the fixed path |
| `astar` | 8-connected grid A* | `lattice` | Frenet lattice around the path (Werling et al.) |
| `hybrid_astar` | Hybrid A* over (x, y, heading) | `optim` | nonlinear trajectory optimisation (CasADi / IPOPT) |
| `rrt_star` | RRT* with turning-radius constraint | `dwa` | dynamic window approach following the path |

![Path source output and trajectory planner output for three combinations](assets/composition.png)

*Path source (dashed path to the shared goal, star) and trajectory planner (six waypoints at
0.5 ... 3 s, coloured by speed) on one synthetic frame; see [all combinations](#all-combinations-on-one-scene).*

Any source can be combined with any trajectory planner (`"rrt_star+optim"`, `"route+dwa"`, ...).
`lattice`, `optim`, `dwa`, `astar`, `hybrid_astar` and `rrt_star` also exist as stand-alone planners
with their own goal logic from the command and the masks (no shared goal).

Baselines: `constant_velocity` (straight ahead at the current speed), `uniad` / `uniad_pre_optim`
(the perception model's own plan carried in the frame, e.g. UniAD's in the nuScenes example; named
after UniAD).

---

## Path sources

### `refline`: reference line from the drivable mask (`cplan/refline.py`)

Inputs without an HD map have no lane centrelines. `reference_line` scores a fan of clothoid-like
candidate paths from the ego pose by how far they stay on the drivable mask, filters them by the
command, and falls back to the current yaw-rate arc when the masks are poor. The default command rule
(`cmd_rule="lateral3s"`) is the one of UniAD's command labels: the lateral offset at the distance the
ego is expected to travel in 3 s (`cmd_lat` = 2 m); `cmd_rule="heading"` classifies by heading change
(`turn_deg`, `straight_max_deg`) instead. Also provides the `Frenet` helper used by the lattice, DWA
and goal code.

Key parameters (`RefLineParams`): `lookahead` (40 m, scoring distance), `curvatures` / `onsets`
(candidate fan), `cmd_rule` / `cmd_lat` (command filter), `min_cmd_score` / `min_score` (fallback
thresholds).

### `route`: route centreline (`cplan/route.py`, adapters with a route)

Returns `frame.extra["route_centerline"]` (in the nuPlan example computed by the adapter with
PDM-Closed's route method). Optional blending makes the path start at the ego: `blend_mode` `position` (translate),
`pose` (cubic Hermite in the lateral offset, starts with the ego heading) or `pose5` (quintic, also
matches the current path curvature), joining the centreline after
`max(blend_dist, blend_time * v)` m. Re-planned every cycle, the pose blends act as a path-following
law. `missing="error"` (default) raises on frames without a route; `missing="refline"` falls back to
the mask reference line.

### `astar`: grid A* (`cplan/planners/astar.py`)

1. A planning grid around the ego (`res` 0.5 m; `x_half`, `y_back`, `y_front`) from the drivable mask
   and *static* obstacles (tracks slower than `static_speed`), inflated by the ego half width plus
   `obs_margin`. Moving agents are left to the trajectory planner. Stopped vehicles in the ego's lane
   ahead are treated as lead traffic (wait behind) rather than obstacles to plan around
   (`lead_corridor`, `lead_halfwidth`, `lead_max_dyaw_deg`).
2. Costs: 1 per metre plus soft bands near obstacles (`w_obs`, `soft_obs_band`) and road edges
   (`w_edge`, `soft_edge_band`), and a per-metre penalty on lane dividers (`w_divider`).
3. 8-connected A* with the octile heuristic, no corner cutting; the goal is snapped to the nearest
   free, connected cell within `goal_snap_lat` of the reference line. Optional soft guide towards the
   reference line: `w_ref`, `ref_band`.
4. Smoothing: shortcutting and a clamped cubic B-spline tangent to the ego heading, checked against
   the grid.

### `hybrid_astar`: Hybrid A* (`cplan/planners/astar.py`)

Same world model as `astar`; nodes are continuous poses reached by arcs of length `prim_length` with
`n_steer` curvatures up to `tan(max_steer_deg) / wheel base` (bicycle model; the wheel base comes from
the active vehicle when it defines one). Cells of `hyb_cell` m x `heading_bin_deg` close duplicates;
the exact footprint is checked against obstacles. The heuristic is the grid-A* cost-to-go from the
goal (holonomic with obstacles). Goal tolerance `goal_tol`, `heading_tol_deg`; search budget
`max_expansions` (on exhaustion the expanded pose closest to the goal is used). Steering costs
`w_steer`, `w_steer_change`.

### `rrt_star`: RRT* (`cplan/planners/rrt_star.py`)

Free space = drivable mask minus static obstacles on a 0.256 m grid, obstacles inflated by one
covering-circle radius of the ego plus `inflate_margin`, drivable mask eroded by `drv_margin`.
Sampling is biased towards the goal (`goal_bias`) and a Gaussian band around the reference line
(`guide_bias`, `guide_sigma`); extend by `step`, choose-parent and rewire within
`min(gamma sqrt(log n / n), r_near_max)`. Edges must respect a minimum turning radius (`r_min_turn`,
default from the active vehicle) and pay for proximity to edges and obstacles (`w_edge`, `w_obs`) and
heading change (`w_turn`). `n_iter` iterations, fixed `seed`; the core loop is compiled with numba.
Smoothing: shortcutting with turning-radius check, then a smoothing spline kept only if collision free.

---

## Trajectory planners

All trajectory planners take a `PathResult` from a path source and return 6 waypoints at 0.5 s.

### `speed`: speed profile along the path (`cplan/compose.py`, `cplan/speed.py`)

Baseline: speed limit and curve limit (`a_lat_max`), forward pass with `a_max`, backward pass with
`b_max`, then lower speed caps and earlier stop points until the circle-model check against the
agents' forecasts passes (`min_clearance`). Desired speed `cruise="current"`: keep the current speed,
at least `v_des_min`.

### `st`: s-t graph search (`cplan/st.py`)

The path stays fixed; only s(t) is chosen (lecture s-t diagram; DP + QP speed optimisation of Apollo's
EM planner, Fan et al. 2018).

1. Blocked s-t field: the ego footprint (5 circles along the path heading) against every predicted
   agent on a `dt_field` x `ds_grid` grid up to `t_plan` (4 s); a cell is blocked below `margin`.
2. Dynamic programming over (t, s, v) with constant-acceleration actions (`da`, `dt_dp`) on binned
   states (`ds_bin`, `dv_bin`), costs for acceleration / jerk (`w_a`, `w_j`), speed tracking (`w_v`,
   `cruise`), following distance (`d_stop`, `t_headway`, `w_follow`) and a terminal braking condition.
   The search can yield, follow, go first or stop exactly.
3. Smoothing: piecewise-constant jerk least squares inside the corridor the DP chose (`smooth`).
4. Fallbacks: soft DP with blocked cells as cost, constant-acceleration candidates, emergency stop.

`cruise="speed_limit"` uses `frame.extra["speed_limit"]` (nuPlan). `vref_ramp` limits the target
speed by what the car can reach (fixes a crawl on initially curved paths).

### `lattice`: Frenet lattice (`cplan/planners/lattice.py`)

Werling et al. (ICRA 2010). The path becomes a Frenet frame; from the ego's Frenet state, the lattice
samples end states:

- lateral end offsets `d_offsets` (plus the current offset, `hold_d0`), durations `T_samples`,
  quintic d(t);
- longitudinal velocity keeping (end speed `v_des + dv_samples`, quartic), stopping (`stop_T`), and
  following a lead vehicle (`follow`, gap `follow_D0 + follow_tau * v_lead`).

Candidates are checked for kinematics (`a_max`, `b_max`, `kappa_max`, `a_lat_max`; curvature check
`kappa_check` `segment` or `arc`) and collisions (circle model), then ranked by the Werling cost
`k_lat (k_j J_d + k_t T + k_d d_T^2) + k_lon (k_j J_s + k_t T + k_v (v_des - v_T)^2)` plus soft terms
for proximity (`k_prox`, `safety_margin`), predicted occupancy (`k_occ`) and leaving the drivable area
(`k_offroad`; `offroad_mode` `fraction` or `corners` / `corners_soft` with `offroad_margin`).
If no candidate is feasible: the cheapest collision-free, kinematically feasible one that leaves the
road, then the best kinematically feasible one with a collision penalty (`nocol_rank`), then the
cheapest of all with a collision penalty; on a runtime error, braking straight ahead. Desired
speed: `v_des_mode` `current` or `speed_limit`; `v_max`.

### `optim`: trajectory optimisation (`cplan/planners/optim.py`)

Direct multiple shooting on a kinematic unicycle (x, y, yaw, v; controls a, omega) at `dt` = 0.25 s
over `nlp_horizon` (3 s), solved with IPOPT through CasADi.

- Hard constraints: `a_min <= a <= a_max`, `0 <= v <= v_max`, `|omega| <= kappa_max v`,
  `|v omega| <= a_lat_max`.
- Cost: comfort (`w_acc`, `w_jerk`, `w_yaw_acc`, `w_alat`, normalised by comfort scales), speed
  tracking (`w_speed`, reference from the path's curve limit or, with `vref_mode="idm"`, an
  Intelligent Driver Model profile behind the nearest object in the corridor), lateral offset from the
  path (`w_lat`), a smooth hinge for leaving the drivable corridor (`w_drv`, `drv_margin`; with
  `drv_check="corners"` also the footprint corners), and a smooth hinge on clearance to predicted
  agents (`w_col`, `col_margin`, up to `max_agents`).
- Non-convexity is handled by solving from several initial guesses (follow, shifted left / right by
  `guess_offset`, brake, constant yaw rate, warm start from the previous frame with `warm_start`) and
  keeping the best feasible solution.

The stand-alone `optim` builds its own reference from a fan of curvature profiles scored on the
masks and the command; `<source>+optim` tracks the source's path (smoothed by `path_smooth_sigma`).

### `dwa`: dynamic window approach (`cplan/planners/dwa.py`)

Fox, Burgard and Thrun (1997). Candidates (v, omega) from the dynamic window reachable within
`window_time` under `a_max`, `b_max`, `yaw_acc_max`, limited by `v_max`, `kappa_max` and `a_lat_max`
(`n_v` x `n_omega` samples), rolled out as constant arcs for `sim_horizon`. Admissible if the car can
stop before the first predicted conflict (`b_max`, `min_clearance`). Objective
`w_heading * heading + w_dist * dist + w_velocity * velocity + w_road * road`, plus for `<source>+dwa`
`w_path * path` (mean lateral offset from the reference path, capped at `path_cap`). The heading goal
is the path point at the look-ahead `clip(v0 t_look, L_min, L_max)` (`goal_mode="ego"`) or beyond
each candidate's end point (`goal_mode="end"`). If the chosen arc has a predicted conflict, the output
slows down along it (speed caps, then stop points). Options used on nuPlan: `velocity_norm="window"`,
`v_curve` (curve speed limit), `path_eval="arclength"`, `drop_overlapping=False`.

---

## All combinations on one scene

Every path source (rows) with every trajectory planner (columns), default parameters, on the
synthetic frame of the figures above: a two-lane road curving left, a car parked half in the ego lane
and an oncoming car 70 m ahead whose forecast follows its lane (beyond the crop here; see the
[home page](index.md) figure); ego speed 8 m/s, command left. The grey line is
the path source's path, the dots the six waypoints coloured by speed. A panel marked with a lattice
tier used one of the lattice's fallback tiers (`no_collision_free`: no kinematically feasible
candidate was collision free, the best one was chosen with a collision penalty). One frame shows behaviour, not quality: see [results](results.md) for benchmarks.

![All 25 path source x trajectory planner combinations on one synthetic scene](assets/gallery.png)

The figures are generated by `docs/figures/make_figures.py` ([how to regenerate](getting_started.md#documentation-and-figures)).

---

## Choosing a planner

On the benchmarks that were run (see [results](results.md)), the Frenet
lattice was the strongest trajectory planner in closed loop on nuPlan and NAVSIM (with the `route`
source) and in open-loop L2 on nuScenes. The lowest open-loop collision rates on nuScenes (UniAD
metric, about 0.26-0.37 %) came from `hybrid_astar` combinations and from `optim` with its untuned
defaults. Search-based sources (`astar`, `hybrid_astar`, `rrt_star`) minimise path
length to a goal 10-50 m ahead and therefore cut corners in curves; on nuPlan, where the drivable area
includes oncoming lanes, this costs driving-direction compliance compared with the `route` source.
