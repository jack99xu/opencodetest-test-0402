"""Integration tests for the full battery data pipeline."""
import pytest
from pathlib import Path
import tempfile
import polars as pl
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from battery_tool.core.config import Config
from battery_tool.core.pipeline import Pipeline, FOLDER_CYCLE_MAP


class TestIntegration:
    """Integration tests for the full pipeline."""

    @pytest.fixture
    def config(self):
        """Return a Config instance with default thresholds."""
        return Config(
            current_threshold=100,
            current_std_window=60,
            min_cycle_duration_seconds=7200,
            zero_gap_ratio_cc_max=0.01,
            zero_gap_ratio_oscillation_min=0.05,
            zero_gap_window_seconds=60,
            data_root="battery_tool/tests/testdata",
            output_root="battery_tool/tests/test_output",
        )

    def test_folder_cycle_map_totals_200(self):
        """FOLDER_CYCLE_MAP should sum to exactly 200 cycles."""
        total = sum(end - start + 1 for start, end in FOLDER_CYCLE_MAP.values())
        assert total == 200, f"Expected 200 total cycles, got {total}"

    def test_folder_cycle_map_has_10_folders(self):
        """FOLDER_CYCLE_MAP should have exactly 10 folder entries."""
        assert len(FOLDER_CYCLE_MAP) == 10

    def test_folder_cycle_map_contiguous(self):
        """FOLDER_CYCLE_MAP ranges should be contiguous with no gaps."""
        sorted_ranges = sorted(FOLDER_CYCLE_MAP.values(), key=lambda x: x[0])
        for i in range(1, len(sorted_ranges)):
            prev_end = sorted_ranges[i - 1][1]
            curr_start = sorted_ranges[i][0]
            assert curr_start == prev_end + 1, (
                f"Gap between {sorted_ranges[i-1]} and {sorted_ranges[i]}"
            )

    def test_pipeline_processes_test_folders(self, config, tmp_path):
        """Pipeline should process 28-46 and 114-150 test folders."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        # Check output exists
        output_dir = tmp_path / "output" / "testdata"
        assert (output_dir / "cycles.parquet").exists()
        assert (output_dir / "cycles").exists()

    def test_pipeline_test_data_cycle_count(self, config, tmp_path):
        """Pipeline on test data should produce 19 + 37 = 56 cycles."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        df = pl.read_parquet(str(output_dir / "cycles.parquet"))
        unique_cycles = df["cycle_number"].n_unique()
        assert unique_cycles == 56, f"Expected 56 cycles, got {unique_cycles}"

    def test_pipeline_test_data_global_cycles(self, config, tmp_path):
        """Global cycle numbering should start at 28 for first test folder."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        df = pl.read_parquet(str(output_dir / "cycles.parquet"))
        min_cycle = df["cycle_number"].min()
        max_cycle = df["cycle_number"].max()
        assert min_cycle == 28, f"Expected min cycle 28, got {min_cycle}"
        assert max_cycle == 150, f"Expected max cycle 150, got {max_cycle}"

    def test_pipeline_test_data_elapsed_seconds_monotonic(self, config, tmp_path):
        """Elapsed seconds should be monotonic within each cycle."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        df = pl.read_parquet(str(output_dir / "cycles.parquet"))
        for cycle in df["cycle_number"].unique():
            cycle_df = df.filter(pl.col("cycle_number") == cycle)
            elapsed = cycle_df["elapsed_seconds"].to_list()
            assert elapsed == sorted(elapsed), (
                f"Cycle {cycle} has non-monotonic elapsed_seconds"
            )

    def test_pipeline_test_data_all_four_phases(self, config, tmp_path):
        """Each cycle should have all four phases."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        df = pl.read_parquet(str(output_dir / "cycles.parquet"))
        expected_phases = {"charge", "discharge", "rest_after_charge", "rest_after_discharge"}
        for cycle in df["cycle_number"].unique():
            cycle_df = df.filter(pl.col("cycle_number") == cycle)
            phases = set(cycle_df["phase"].to_list())
            assert phases == expected_phases, (
                f"Cycle {cycle} missing phases, got {phases}"
            )

    def test_pipeline_test_data_csv_export(self, config, tmp_path):
        """Pipeline should export CSV files for selected cycles."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        cycles_dir = output_dir / "cycles"
        # Test data has cycles 28-46 and 114-150, so only cycle 150 is in csv_export_cycles
        assert (cycles_dir / "cycle_150.csv").exists(), "Missing cycle_150.csv"
        # Verify CSV has data
        csv_df = pl.read_csv(str(cycles_dir / "cycle_150.csv"))
        assert len(csv_df) > 0, "cycle_150.csv is empty"

    def test_pipeline_test_data_plots_generated(self, config, tmp_path):
        """Pipeline should generate visualization plots."""
        config.output_root = str(tmp_path / "output")
        pipeline = Pipeline(config)
        pipeline.run()

        output_dir = tmp_path / "output" / "testdata"
        plots_dir = output_dir / "plots"
        assert plots_dir.exists()
        png_files = list(plots_dir.glob("*.png"))
        assert len(png_files) > 0, "No PNG plots generated"

    @pytest.mark.slow
    def test_full_pipeline_200_cycles(self):
        """Full pipeline on real data should produce exactly 200 cycles."""
        pytest.skip("Requires full dataset - run manually via main.py")

    @pytest.mark.slow
    def test_full_pipeline_global_cycle_range(self):
        """Full pipeline should have global cycles 1-200."""
        pytest.skip("Requires full dataset - run manually via main.py")

    @pytest.mark.slow
    def test_full_pipeline_all_folders_processed(self):
        """Full pipeline should process all 10 folders."""
        pytest.skip("Requires full dataset - run manually via main.py")


class TestAssignGlobalCycles:
    """Unit tests for _assign_global_cycles method."""

    def test_assign_global_cycles_basic(self):
        """Basic cycle renumbering should work."""
        config = Config()
        pipeline = Pipeline(config)
        df = pl.DataFrame({"cycle_number": [1, 1, 2, 2, 3, 3]})
        result = pipeline._assign_global_cycles(df, 10)
        assert sorted(result["cycle_number"].unique().to_list()) == [10, 11, 12]

    def test_assign_global_cycles_empty_df(self):
        """Empty DataFrame should return unchanged."""
        config = Config()
        pipeline = Pipeline(config)
        df = pl.DataFrame({"cycle_number": []}).cast({"cycle_number": pl.Int64})
        result = pipeline._assign_global_cycles(df, 10)
        assert result.height == 0

    def test_assign_global_cycles_single_cycle(self):
        """Single cycle should be renumbered correctly."""
        config = Config()
        pipeline = Pipeline(config)
        df = pl.DataFrame({"cycle_number": [1, 1, 1]})
        result = pipeline._assign_global_cycles(df, 50)
        assert result["cycle_number"].to_list() == [50, 50, 50]

    def test_assign_global_cycles_preserves_other_columns(self):
        """Other columns should be preserved during renumbering."""
        config = Config()
        pipeline = Pipeline(config)
        df = pl.DataFrame({
            "cycle_number": [1, 2],
            "voltage": [3200.0, 3300.0],
            "current": [42000.0, -64000.0],
        })
        result = pipeline._assign_global_cycles(df, 100)
        assert result["cycle_number"].to_list() == [100, 101]
        assert result["voltage"].to_list() == [3200.0, 3300.0]
        assert result["current"].to_list() == [42000.0, -64000.0]
