import pytest
from pathlib import Path
import polars as pl
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from plugins.cycle_processing.reader import CycleReader
from plugins.cycle_processing.cycle_detector import CycleDetector
from plugins.cycle_processing.time_stitcher import TimeStitcher
from plugins.cycle_processing.validator import Validator


class TestValidator:
    @pytest.fixture
    def validator(self, config):
        return Validator(config)

    @pytest.fixture
    def full_pipeline_df(self, testdata_dir, config):
        """Run reader + detector + stitcher on 28-46 data."""
        reader = CycleReader()
        detector = CycleDetector(config)
        stitcher = TimeStitcher(config)
        df = reader.read_folder(testdata_dir / "28-46")
        df = detector.process(df)
        df = stitcher.process(df)
        return df

    def test_28_46_validates_19_cycles(self, full_pipeline_df, validator):
        assert validator.validate_folder_count(full_pipeline_df, 19, "28-46") is True

    def test_validation_report_populated(self, full_pipeline_df, validator):
        validator.process(full_pipeline_df)
        assert "total_cycles" in validator.validation_report
        assert validator.validation_report["total_cycles"] == 19
        assert validator.validation_report.get("all_four_phases") is True

    def test_no_incomplete_cycles(self, full_pipeline_df, validator):
        validator.process(full_pipeline_df)
        assert "incomplete_cycles" not in validator.validation_report

    def test_no_short_cycles(self, full_pipeline_df, validator):
        validator.process(full_pipeline_df)
        assert "short_cycles" not in validator.validation_report