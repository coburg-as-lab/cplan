"""cplan.interface: BEV grid conventions and PlanOutput validation."""

import numpy as np
import pytest

from cplan.interface import DT, HORIZON, MAP_GRID, N_STEPS, OCC_GRID, Grid, PlanOutput


def test_horizon():
    assert N_STEPS * DT == HORIZON == 3.0


@pytest.mark.parametrize("grid", [OCC_GRID, MAP_GRID, Grid(half=10.0, res=1.0, n=20, ox=1.0, oy=-2.0)])
def test_cell_centres_round_trip(grid):
    r, c = np.mgrid[0 : grid.size, 0 : grid.size]
    xy = grid.cell_centres(r, c)
    r2, c2 = grid.to_cell(xy)
    assert np.array_equal(r, r2) and np.array_equal(c, c2)
    assert grid.inside(r, c).all()


def test_rows_are_y_and_cols_are_x():
    r, c = OCC_GRID.to_cell(np.array([[0.0, 10.0], [10.0, 0.0]]))
    r0, c0 = OCC_GRID.to_cell(np.zeros(2))
    assert r[0] > r0 and c[0] == c0  # ahead -> higher row
    assert c[1] > c0 and r[1] == r0  # right -> higher column


def test_lookup_outside_value():
    g = np.zeros((OCC_GRID.size, OCC_GRID.size), bool)
    g[OCC_GRID.to_cell(np.array([1.0, 2.0]))] = True
    vals = OCC_GRID.lookup(g, np.array([[1.0, 2.0], [0.0, 0.0], [500.0, 0.0]]), outside=True)
    assert vals.tolist() == [True, False, True]


def test_lookup_rejects_3d():
    with pytest.raises(AssertionError):
        OCC_GRID.lookup(np.zeros((2, 200, 200)), np.zeros((1, 2)))


def test_plan_output_validation():
    out = PlanOutput(np.zeros((N_STEPS, 2), np.float32))
    assert out.traj.dtype == np.float64 and out.info == {}
    with pytest.raises(ValueError):
        PlanOutput(np.zeros((N_STEPS + 1, 2)))
    bad = np.zeros((N_STEPS, 2))
    bad[2, 1] = np.nan
    with pytest.raises(ValueError):
        PlanOutput(bad)
