"""Shared test setup. Tests marked `model` download a real model, so they run only when asked for."""
import os

import pytest


def pytest_collection_modifyitems(items):
    if os.getenv("RUN_MODEL_TESTS") != "1":
        for item in items:
            if item.get_closest_marker("model"):
                item.add_marker(pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run"))
