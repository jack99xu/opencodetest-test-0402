import pytest
from pathlib import Path
import polars as pl
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from plugins.cycle_processing.reader import CycleReader
from plugins.cycle_processing.cycle_detector import CycleDetector
from battery_tool.core.data_model import Phase


class TestCycleDetector:
    @pytest.fixture
    def detector(self, config):
        return CycleDetector(config)

    @pytest.fixture
    def reader(self):
        return CycleReader()

    def test_28_46_detects_19_cycles(self, testdata_dir, detector, reader):
        """28-46 folder should yield exactly 19 complete cycles."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        unique_cycles = result.filter(pl.col("cycle_number").is_not_null())["cycle_number"].n_unique()
        assert unique_cycles == 19, f"Expected 19 cycles, got {unique_cycles}"

    def test_114_150_detects_37_cycles(self, testdata_dir, detector, reader):
        """114-150 folder should yield exactly 37 complete cycles."""
        df = reader.read_folder(testdata_dir / "114-150")
        result = detector.process(df)
        unique_cycles = result.filter(pl.col("cycle_number").is_not_null())["cycle_number"].n_unique()
        assert unique_cycles == 37, f"Expected 37 cycles, got {unique_cycles}"

    def test_each_cycle_has_four_phases(self, testdata_dir, detector, reader):
        """Each complete cycle must have all 4 phases."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        complete = result.filter(pl.col("cycle_number").is_not_null())
        cycle_phases = complete.group_by("cycle_number").agg(
            pl.col("phase").unique().alias("phases")
        )
        for row in cycle_phases.iter_rows(named=True):
            assert len(row["phases"]) == 4, f"Cycle {row['cycle_number']} has {len(row['phases'])} phases: {row['phases']}"

    def test_preface_discharge_filtered(self, testdata_dir, detector, reader):
        """Pre-discharge at folder start should have null cycle_number."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        # First few rows should have null cycle_number (pre-discharge)
        first_rows = result.head(100)
        assert first_rows["cycle_number"].null_count() > 0, "Pre-discharge should have null cycle_number"

    def test_phase_values_are_valid(self, testdata_dir, detector, reader):
        """All phase values should be valid Phase enum values."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        valid_phases = {p.value for p in Phase}
        phases = result.filter(pl.col("phase").is_not_null())["phase"].unique().to_list()
        for phase in phases:
            assert phase in valid_phases, f"Invalid phase value: {phase}"

    def test_cycle_numbers_are_sequential(self, testdata_dir, detector, reader):
        """Cycle numbers should be sequential starting from 1."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        cycle_nums = sorted(result.filter(pl.col("cycle_number").is_not_null())["cycle_number"].unique().to_list())
        expected = list(range(1, len(cycle_nums) + 1))
        assert cycle_nums == expected, f"Cycle numbers not sequential: {cycle_nums}"

    def test_no_rows_dropped(self, testdata_dir, detector, reader):
        """All rows should be preserved, only columns added."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        assert len(result) == len(df), f"Row count changed: {len(df)} -> {len(result)}"

    def test_original_columns_preserved(self, testdata_dir, detector, reader):
        """Original columns should be preserved."""
        df = reader.read_folder(testdata_dir / "28-46")
        result = detector.process(df)
        original_cols = set(df.columns)
        result_cols = set(result.columns)
        assert original_cols.issubset(result_cols), f"Missing columns: {original_cols - result_cols}"
