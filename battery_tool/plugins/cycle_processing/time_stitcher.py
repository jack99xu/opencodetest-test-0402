from battery_tool.core.config import Config
from battery_tool.processors.base import BaseProcessor
import polars as pl


class TimeStitcher(BaseProcessor):
    """Calculates elapsed_seconds for each row, handling midnight time resets (23:59:59 → 00:00:00)
    and ensuring monotonically increasing elapsed time."""

    def __init__(self, config: Config):
        self.config = config

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        # Step 1: Parse time string "HH:MM:SS" to seconds
        time_parts = df["time"].str.split(":")
        time_seconds = (
            time_parts.list.get(0).cast(pl.Int64) * 3600
            + time_parts.list.get(1).cast(pl.Int64) * 60
            + time_parts.list.get(2).cast(pl.Int64)
        )

        df = df.with_columns([time_seconds.alias("time_seconds")])

        # Step 2: Detect midnight rollovers (time_seconds[i] < time_seconds[i-1])
        df = df.with_columns([
            (pl.col("time_seconds") < pl.col("time_seconds").shift(1))
            .fill_null(False)
            .alias("is_rollover")
        ])

        # Step 3: Cumulative midnight offset (each rollover adds 86400 seconds)
        df = df.with_columns([
            (pl.col("is_rollover").cast(pl.Int64).cum_sum() * 86400)
            .alias("midnight_offset")
        ])

        # Step 4: Compute absolute seconds and elapsed from first row
        first_absolute = df["time_seconds"][0]  # first row has offset 0

        df = df.with_columns([
            (pl.col("time_seconds") + pl.col("midnight_offset") - first_absolute)
            .alias("elapsed_seconds")
        ])

        # Step 5: Clean up intermediate columns
        return df.drop(["time_seconds", "is_rollover", "midnight_offset"])
