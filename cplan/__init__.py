"""Classical motion planners behind one interface: PerceptionFrame in, PlanOutput out.

Path sources (map reference line, `A*`, hybrid `A*`, `RRT*`) and trajectory planners (speed profile, s-t
DP, Frenet lattice, DWA, NLP optimisation) are combined as `"<path source>+<trajectory planner>"`
(cplan.compose). Planners read a cplan.interface.PerceptionFrame and return a PlanOutput; get one
with cplan.planners.get_planner.

Conventions throughout the package: the planning frame is the ego (lidar) frame at the current
time, x right, y forward, metres; yaw in rad from +x (straight ahead = pi/2); times in seconds.
Plans are N_STEPS = 6 waypoints at 0.5 s steps (t = 0.5 ... 3 s).

Main modules:

- cplan.interface: PerceptionFrame, PlanOutput, BEV grid conventions and constants.
- cplan.route: path source "route" for adapters that provide a route centreline.
- cplan.planners: the registry (get_planner) and the stand-alone planners.
- cplan.compose: path sources, trajectory planners and their composites.
- cplan.collision, cplan.speed, cplan.refline, cplan.st: shared planning components.
- cplan.vehicle: the active ego footprint; cplan.predict: constant-velocity predictions.

Benchmark adapters are not part of the package: examples/nuscenes (open loop on perception dumps) and
examples/nuplan (nuPlan closed-loop simulation) in the source repository show how to write one.
"""
