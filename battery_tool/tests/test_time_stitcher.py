import pytest
import polars as pl
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from battery_tool.core.config import Config
from plugins.cycle_processing.time_stitcher import TimeStitcher


class TestTimeStitcher:
    @pytest.fixture
    def stitcher(self, config):
        return TimeStitcher(config)

    @pytest.fixture
    def detected_df(self, testdata_dir, config):
        """Run reader + detector on 28-46 data."""
        from plugins.cycle_processing.reader import CycleReader
        from plugins.cycle_processing.cycle_detector import CycleDetector
        reader = CycleReader()
        detector = CycleDetector(config)
        df = reader.read_folder(testdata_dir / "28-46")
        return detector.process(df)

    def test_elapsed_seconds_monotonically_increasing(self, detected_df, stitcher):
        """elapsed_seconds should be monotonically non-decreasing."""
        result = stitcher.process(detected_df)
        elapsed = result["elapsed_seconds"].to_list()
        for i in range(1, len(elapsed)):
            assert elapsed[i] >= elapsed[i-1], f"Not monotonic at index {i}: {elapsed[i-1]} -> {elapsed[i]}"

    def test_first_row_starts_at_zero(self, detected_df, stitcher):
        """First row should have elapsed_seconds = 0."""
        result = stitcher.process(detected_df)
        assert result["elapsed_seconds"][0] == 0

    def test_midnight_rollover_handled(self, detected_df, stitcher):
        """Data spanning midnight should have continuous elapsed_seconds."""
        result = stitcher.process(detected_df)
        # 28-46 folder spans ~2.5 days, so it must cross midnight
        # Check that elapsed_seconds at the end is > 86400 (1 day)
        max_elapsed = result["elapsed_seconds"].max()
        assert max_elapsed > 86400, f"Expected > 86400s (1 day), got {max_elapsed}"

    def test_elapsed_seconds_reasonable_range(self, detected_df, stitcher):
        """28-46 folder (~19 cycles, ~2.5 days) should have elapsed < 300000s."""
        result = stitcher.process(detected_df)
        max_elapsed = result["elapsed_seconds"].max()
        assert max_elapsed < 300000, f"Unexpected max elapsed: {max_elapsed}"

    def test_no_midnight_rollover(self, stitcher):
        """Data within a single day should compute correct elapsed seconds."""
        df = pl.DataFrame({
            "time": ["08:00:00", "08:00:01", "08:00:02", "08:00:03"],
            "current": [0.0, 100.0, 100.0, 0.0],
            "voltage": [3.2, 3.3, 3.4, 3.5],
            "ah": [0.0, 0.1, 0.2, 0.0],
            "curAh": [0.0, 0.1, 0.2, 0.0],
            "voltage1": [3.2, 3.3, 3.4, 3.5],
            "voltage2": [3.2, 3.3, 3.4, 3.5],
            "voltage3": [3.2, 3.3, 3.4, 3.5],
            "voltage4": [3.2, 3.3, 3.4, 3.5],
            "phase": ["charge", "charge", "charge", "rest"],
            "cycle_number": [1, 1, 1, 1],
            "row_idx": [0, 1, 2, 3],
        })
        result = stitcher.process(df)
        assert result["elapsed_seconds"].to_list() == [0, 1, 2, 3]

    def test_single_midnight_rollover(self, stitcher):
        """Data crossing midnight once should compute correct elapsed seconds."""
        df = pl.DataFrame({
            "time": ["23:59:58", "23:59:59", "00:00:00", "00:00:01", "00:00:02"],
            "current": [0.0, 0.0, 0.0, 0.0, 0.0],
            "voltage": [3.2, 3.2, 3.2, 3.2, 3.2],
            "ah": [0.0, 0.0, 0.0, 0.0, 0.0],
            "curAh": [0.0, 0.0, 0.0, 0.0, 0.0],
            "voltage1": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage2": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage3": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage4": [3.2, 3.2, 3.2, 3.2, 3.2],
            "phase": ["rest", "rest", "rest", "rest", "rest"],
            "cycle_number": [None, None, None, None, None],
            "row_idx": [0, 1, 2, 3, 4],
        })
        result = stitcher.process(df)
        elapsed = result["elapsed_seconds"].to_list()
        assert elapsed == [0, 1, 2, 3, 4]

    def test_multiple_midnight_rollovers(self, stitcher):
        """Data crossing midnight multiple times should compute correct elapsed seconds."""
        df = pl.DataFrame({
            "time": ["23:59:59", "00:00:00", "12:00:00", "23:59:59", "00:00:00"],
            "current": [0.0, 0.0, 0.0, 0.0, 0.0],
            "voltage": [3.2, 3.2, 3.2, 3.2, 3.2],
            "ah": [0.0, 0.0, 0.0, 0.0, 0.0],
            "curAh": [0.0, 0.0, 0.0, 0.0, 0.0],
            "voltage1": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage2": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage3": [3.2, 3.2, 3.2, 3.2, 3.2],
            "voltage4": [3.2, 3.2, 3.2, 3.2, 3.2],
            "phase": ["rest", "rest", "rest", "rest", "rest"],
            "cycle_number": [None, None, None, None, None],
            "row_idx": [0, 1, 2, 3, 4],
        })
        result = stitcher.process(df)
        elapsed = result["elapsed_seconds"].to_list()
        # Row 0: 23:59:59 = 86399s, offset=0, elapsed=0
        # Row 1: 00:00:00 = 0s, offset=86400, elapsed=86400-86399=1
        # Row 2: 12:00:00 = 43200s, offset=86400, elapsed=129600-86399=43201
        # Row 3: 23:59:59 = 86399s, offset=86400, elapsed=172799-86399=86400
        # Row 4: 00:00:00 = 0s, offset=172800, elapsed=172800-86399=86401
        assert elapsed == [0, 1, 43201, 86400, 86401]

    def test_original_time_column_preserved(self, stitcher):
        """Original time column should not be modified."""
        df = pl.DataFrame({
            "time": ["08:00:00", "08:00:01", "08:00:02"],
            "current": [0.0, 100.0, 0.0],
            "voltage": [3.2, 3.3, 3.4],
            "ah": [0.0, 0.1, 0.0],
            "curAh": [0.0, 0.1, 0.0],
            "voltage1": [3.2, 3.3, 3.4],
            "voltage2": [3.2, 3.3, 3.4],
            "voltage3": [3.2, 3.3, 3.4],
            "voltage4": [3.2, 3.3, 3.4],
            "phase": ["rest", "charge", "rest"],
            "cycle_number": [1, 1, 1],
            "row_idx": [0, 1, 2],
        })
        result = stitcher.process(df)
        assert result["time"].to_list() == ["08:00:00", "08:00:01", "08:00:02"]

    def test_no_rows_dropped(self, detected_df, stitcher):
        """No rows should be dropped during processing."""
        result = stitcher.process(detected_df)
        assert result.height == detected_df.height
