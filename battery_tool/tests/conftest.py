"""Pytest configuration and shared fixtures for battery_tool tests."""
import pytest
from pathlib import Path
from battery_tool.core.config import Config


@pytest.fixture(scope="session")
def project_root():
    """Return the project root (parent of battery_tool/)."""
    return Path(__file__).parent.parent.parent


@pytest.fixture(scope="session")
def testdata_dir(project_root):
    """Return the testdata directory path (inside battery_tool/)."""
    return project_root / "battery_tool" / "tests" / "testdata"


@pytest.fixture(scope="session")
def config():
    """Return a Config instance with default thresholds."""
    return Config(
        current_threshold=100,
        current_std_window=60,
        min_cycle_duration_seconds=7200,
        zero_gap_ratio_cc_max=0.01,
        zero_gap_ratio_oscillation_min=0.05,
        zero_gap_window_seconds=60,
    )
