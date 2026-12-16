"""Repository-wide pytest setup (core tests in tests/, example tests in examples/*/tests).

Tests marked ``nuplan`` are skipped when nuplan-devkit is not importable (CI runs without it).
"""

import importlib.util

import pytest

HAS_NUPLAN = importlib.util.find_spec("nuplan") is not None


def pytest_collection_modifyitems(config, items):
    if HAS_NUPLAN:
        return
    skip = pytest.mark.skip(reason="nuplan-devkit not installed")
    for item in items:
        if item.get_closest_marker("nuplan") is not None:  # not item.keywords: it also holds directory names
            item.add_marker(skip)
