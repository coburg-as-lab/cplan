"""nuScenes example: run cplan planners open loop on stored perception frames and score them.

Part of the nuScenes example in `examples/nuscenes/` (not installed with cplan; put `examples/nuscenes` on
`PYTHONPATH`, as the example's scripts do). Modules:

- [`data`][cplan_nuscenes.data]: the `.npz` perception dump format -> `PerceptionFrame` / `FrameGT`
  (format in `examples/nuscenes/README.md`), plus synthetic dumps for tests.
- [`eval`][cplan_nuscenes.eval]: an exact replica of UniAD's open-loop planning metric (L2, collision) and STP-3 L2.
- [`paths`][cplan_nuscenes.paths]: dump and result locations (flags, environment, user config).

This `__init__` imports nothing.
"""
