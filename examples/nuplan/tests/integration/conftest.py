"""Integration tests need nuplan-devkit, tuplan_garage and the nuPlan maps (NUPLAN_MAPS_ROOT)."""

import pytest


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "integration" in str(item.fspath):
            item.add_marker(pytest.mark.nuplan)
