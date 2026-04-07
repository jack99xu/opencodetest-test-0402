import pytest
from pathlib import Path
import polars as pl
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from plugins.cycle_processing.reader import CycleReader
from plugins.cycle_processing.cycle_detector import CycleDetector
from plugins.cycle_processing.phase_segmenter import PhaseSegmenter
from battery_tool.core.data_model import Phase


class TestPhaseSegmenter:
    @pytest.fixture
    def segmenter(self, config):
        return PhaseSegmenter(config)

    @pytest.fixture
    def detected_df(self, testdata_dir, config):
        """Run reader + detector on 28-46 data."""
        reader = CycleReader()
        detector = CycleDetector(config)
        df = reader.read_folder(testdata_dir / "28-46")
        return detector.process(df)

    def test_charge_segments_have_sub_phase(self, detected_df, segmenter):
        """All charge rows should have a non-null sub_phase."""
        result = segmenter.process(detected_df)
        charge_rows = result.filter(pl.col("phase") == Phase.CHARGE.value)
        assert charge_rows["sub_phase"].null_count() == 0

    def test_cc_and_oscillation_both_present(self, detected_df, segmenter):
        """Charge segments should contain both cc_charge and oscillation_charge."""
        result = segmenter.process(detected_df)
        charge_subphases = result.filter(
            pl.col("phase") == Phase.CHARGE.value
        )["sub_phase"].unique().to_list()
        assert "cc_charge" in charge_subphases, f"Missing cc_charge, found: {charge_subphases}"
        assert "oscillation_charge" in charge_subphases, f"Missing oscillation_charge, found: {charge_subphases}"

    def test_rest_segments_mapped_correctly(self, detected_df, segmenter):
        """Rest and discharge sub_phases should match their phase."""
        result = segmenter.process(detected_df)
        for phase_val in ["rest_after_charge", "discharge", "rest_after_discharge"]:
            subset = result.filter(pl.col("phase") == phase_val)
            if subset.height > 0:
                assert (subset["sub_phase"] == phase_val).all(), f"Phase {phase_val} has wrong sub_phase"

    def test_no_rows_dropped(self, detected_df, segmenter):
        """All rows should be preserved after segmentation."""
        result = segmenter.process(detected_df)
        assert len(result) == len(detected_df), f"Row count changed: {len(detected_df)} -> {len(result)}"

    def test_original_columns_preserved(self, detected_df, segmenter):
        """Original columns should be preserved, only sub_phase added."""
        result = segmenter.process(detected_df)
        original_cols = set(detected_df.columns)
        result_cols = set(result.columns)
        assert original_cols.issubset(result_cols), f"Missing columns: {original_cols - result_cols}"
        assert "sub_phase" in result_cols, "sub_phase column not added"

    def test_non_charge_sub_phase_matches_phase(self, detected_df, segmenter):
        """Non-charge phases should have sub_phase equal to phase."""
        result = segmenter.process(detected_df)
        non_charge = result.filter(pl.col("phase") != Phase.CHARGE.value)
        if non_charge.height > 0:
            assert (non_charge["sub_phase"] == non_charge["phase"]).all()
