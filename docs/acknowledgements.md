# Acknowledgements

cplan's examples and published results build on the following projects; please cite them when you
use the corresponding parts:

- **nuPlan** (Caesar et al., *nuPlan: A closed-loop ML-based planning benchmark for autonomous
  vehicles*, 2021) and its devkit: closed-loop simulation, maps and metrics.
- **tuPlan garage / PDM-Closed** (Dauner et al., *Parting with Misconceptions about Learning-based
  Vehicle Motion Planning*, CoRL 2023): route centreline and drivable-area utilities used by the nuPlan
  adapter, Val14 / Test14 splits, and the PDM-Closed baseline.
- **NAVSIM** (Dauner et al., *NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and
  Benchmarking*, NeurIPS 2024; and NAVSIM v2 with pseudo-simulation): published results.
- **UniAD** (Hu et al., *Planning-oriented Autonomous Driving*, CVPR 2023): perception of the
  published nuScenes results, the conventions of the `PerceptionFrame` and the open-loop planning
  metric replicated in `cplan_nuscenes.eval`.
- **nuScenes** (Caesar et al., CVPR 2020) and **interPlan** (Hallgarten et al., 2024).

The planners follow the original methods: Hart, Nilsson and Raphael (A*, 1968); Dolgov et al.
(Hybrid A*, 2010); Karaman and Frazzoli (RRT*, 2011); Werling et al. (Frenet lattice, ICRA 2010);
Fan et al. (Baidu Apollo EM planner, 2018) for the s-t search; Fox, Burgard and Thrun (DWA, 1997);
Treiber et al. (IDM, 2000); Andersson et al. (CasADi, 2019) and Wächter and Biegler (IPOPT, 2006).

