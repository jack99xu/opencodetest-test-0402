from battery_tool.core.config import Config
from battery_tool.processors.base import BaseProcessor
from battery_tool.core.data_model import Phase
import polars as pl


class PhaseSegmenter(BaseProcessor):
    """Subdivides charge phase into CC and oscillation sub-phases using zero-current gap detection."""

    def __init__(self, config: Config):
        self.config = config

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        zero_gap_window = self.config.zero_gap_window_seconds
        zero_gap_ratio_cc_max = self.config.zero_gap_ratio_cc_max
        zero_gap_ratio_oscillation_min = self.config.zero_gap_ratio_oscillation_min

        # Step 1: Map non-charge sub_phases directly from phase
        non_charge_sub_phase_map = {
            Phase.REST_AFTER_CHARGE.value: Phase.REST_AFTER_CHARGE.value,
            Phase.DISCHARGE.value: Phase.DISCHARGE.value,
            Phase.REST_AFTER_DISCHARGE.value: Phase.REST_AFTER_DISCHARGE.value,
        }

        df = df.with_columns([
            pl.when(pl.col("phase") != Phase.CHARGE.value)
            .then(pl.col("phase").replace_strict(non_charge_sub_phase_map, default=None))
            .otherwise(None)
            .alias("sub_phase")
        ])

        # Step 2: For charge rows, detect CC vs oscillation using zero-gap ratio
        charge_mask = pl.col("phase") == Phase.CHARGE.value

        # Compute rolling zero-current ratio across entire DataFrame
        # (current == 0) as float, then rolling_mean gives the ratio
        df = df.with_columns([
            (pl.col("current") == 0).cast(pl.Float64).alias("is_zero")
        ])

        df = df.with_columns([
            pl.col("is_zero").rolling_mean(window_size=zero_gap_window, min_samples=1)
            .alias("zero_gap_ratio")
        ])

        # Classify charge rows based on zero_gap_ratio
        df = df.with_columns([
            pl.when(charge_mask)
            .then(
                pl.when(pl.col("zero_gap_ratio") < zero_gap_ratio_cc_max)
                .then(pl.lit("cc_charge"))
                .when(pl.col("zero_gap_ratio") >= zero_gap_ratio_oscillation_min)
                .then(pl.lit("oscillation_charge"))
                # Gap between thresholds: use nearest threshold classification
                .otherwise(pl.lit("cc_charge"))
            )
            .otherwise(pl.col("sub_phase"))
            .alias("sub_phase")
        ])

        # Clean up temporary columns
        df = df.drop(["is_zero", "zero_gap_ratio"])

        return df
