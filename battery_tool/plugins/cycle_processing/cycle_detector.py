from battery_tool.core.config import Config
from battery_tool.processors.base import BaseProcessor
from battery_tool.core.data_model import Phase
import polars as pl


class CycleDetector(BaseProcessor):
    """Splits raw CSV data into complete charge→rest→discharge→rest cycles using ah=0 as boundary signal."""

    def __init__(self, config: Config):
        self.config = config

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        threshold = self.config.current_threshold
        min_duration = self.config.min_cycle_duration_seconds

        # Ensure row_idx exists
        if "row_idx" not in df.columns:
            df = df.with_row_index("row_idx")

        # Step 1: Detect ah=0 transitions (from >0 to 0)
        df_with_prev = df.with_columns([
            pl.col("ah").shift(1).alias("ah_prev"),
        ])
        transition_indices = df_with_prev.filter(
            (pl.col("ah_prev") > 0) & (pl.col("ah") == 0)
        )["row_idx"].to_list()

        if not transition_indices:
            return df.with_columns([
                pl.lit(None, dtype=pl.String).alias("phase"),
                pl.lit(None, dtype=pl.Int64).alias("cycle_number"),
            ])

        # Step 2 & 3: Build phase segments between transitions
        # For each segment, determine if it's charge or discharge based on max/min current
        segments = []  # list of (start_idx, end_idx, seg_type)
        prev_idx = 0
        for t_idx in transition_indices:
            segment = df.filter((pl.col("row_idx") >= prev_idx) & (pl.col("row_idx") < t_idx))
            if segment.height == 0:
                prev_idx = t_idx
                continue

            max_curr = segment["current"].max()
            min_curr = segment["current"].min()

            if max_curr is not None and max_curr > threshold:
                seg_type = "charge"
            elif min_curr is not None and min_curr < -threshold:
                seg_type = "discharge"
            else:
                seg_type = "unknown"

            segments.append((prev_idx, t_idx, seg_type))
            prev_idx = t_idx

        # Step 4: Filter pre-discharge (first segment is typically pre-discharge)
        if segments and segments[0][2] == "discharge":
            segments = segments[1:]

        # Step 5: Split each segment into active + rest phases
        # Key insight: rest_after_discharge rows appear at the START of the next charge segment
        # (current=0 rows before charging begins), not at the end of discharge segments.
        # rest_after_charge rows appear at the END of charge segments.
        #
        # Strategy: For each segment, find first_active_idx and last_active_idx.
        # - Rows before first_active: initial rest
        # - Rows from first_active to last_active: active phase
        # - Rows after last_active: trailing rest
        #
        # Phase assignment depends on segment type and position:
        # - Charge segment: active=charge, trailing_rest=rest_after_charge
        # - Discharge segment: active=discharge
        # - Initial rest of charge segment: rest_after_discharge (if preceded by discharge)
        phase_segments = []  # list of (start_idx, end_idx, phase_str)

        for seg_i, (start_idx, end_idx, seg_type) in enumerate(segments):
            seg_data = df.filter((pl.col("row_idx") >= start_idx) & (pl.col("row_idx") < end_idx))

            if seg_type == "charge":
                active_mask = pl.col("current") > threshold
                active_phase = Phase.CHARGE.value
            elif seg_type == "discharge":
                active_mask = pl.col("current") < -threshold
                active_phase = Phase.DISCHARGE.value
            else:
                phase_segments.append((start_idx, end_idx - 1, Phase.UNKNOWN.value))
                continue

            active_rows = seg_data.filter(active_mask)
            if active_rows.height == 0:
                # No active rows - treat as rest
                # Determine rest type based on previous segment
                prev_seg_type = segments[seg_i - 1][2] if seg_i > 0 else None
                if prev_seg_type == "discharge":
                    rest_phase = Phase.REST_AFTER_DISCHARGE.value
                elif prev_seg_type == "charge":
                    rest_phase = Phase.REST_AFTER_CHARGE.value
                else:
                    rest_phase = Phase.UNKNOWN.value
                phase_segments.append((start_idx, end_idx - 1, rest_phase))
                continue

            first_active_idx = active_rows["row_idx"].min()
            last_active_idx = active_rows["row_idx"].max()

            # Initial rest (before active phase)
            # For charge segments: these are rest_after_discharge (rest before charging starts)
            # For discharge segments: these are also rest_after_discharge (rest after previous charge's rest, before discharge starts)
            # Actually, discharge initial rest = rest_after_charge (rest after the previous charge ended)
            # Wait - let's think about the cycle: charge → rest_after_charge → discharge → rest_after_discharge
            # The discharge segment's initial rest is the tail of rest_after_charge from the previous cycle
            # But the charge segment's initial rest is rest_after_discharge from the previous cycle
            if first_active_idx > start_idx:
                if seg_type == "charge":
                    initial_rest_phase = Phase.REST_AFTER_DISCHARGE.value
                else:
                    # Discharge segment's initial rest = rest_after_charge
                    initial_rest_phase = Phase.REST_AFTER_CHARGE.value
                phase_segments.append((start_idx, first_active_idx - 1, initial_rest_phase))

            # Active phase
            phase_segments.append((first_active_idx, last_active_idx, active_phase))

            # Trailing rest (after active phase) - typically rest_after_charge for charge segments
            if last_active_idx < end_idx - 1:
                if seg_type == "charge":
                    trailing_rest_phase = Phase.REST_AFTER_CHARGE.value
                else:
                    trailing_rest_phase = Phase.REST_AFTER_DISCHARGE.value
                phase_segments.append((last_active_idx + 1, end_idx - 1, trailing_rest_phase))

        # Merge consecutive same-phase segments
        merged = []
        for seg in phase_segments:
            if merged and merged[-1][2] == seg[2]:
                # Merge with previous segment
                merged[-1] = (merged[-1][0], seg[1], seg[2])
            else:
                merged.append(seg)
        phase_segments = merged

        # Step 6: Identify complete cycles (charge → rest_after_charge → discharge → rest_after_discharge)
        cycle_number = 0
        i = 0
        phase_assignments = []  # list of (start_idx, end_idx, phase, cycle_number)

        while i < len(phase_segments):
            if (i + 3 < len(phase_segments)
                    and phase_segments[i][2] == Phase.CHARGE.value
                    and phase_segments[i + 1][2] == Phase.REST_AFTER_CHARGE.value
                    and phase_segments[i + 2][2] == Phase.DISCHARGE.value
                    and phase_segments[i + 3][2] == Phase.REST_AFTER_DISCHARGE.value):
                cycle_number += 1
                for j in range(4):
                    start_idx, end_idx, phase = phase_segments[i + j]
                    phase_assignments.append((start_idx, end_idx, phase, cycle_number))
                i += 4
            else:
                start_idx, end_idx, phase = phase_segments[i]
                phase_assignments.append((start_idx, end_idx, phase, None))
                i += 1

        # Step 7: Build result DataFrame efficiently using Polars join
        if not phase_assignments:
            return df.with_columns([
                pl.lit(None, dtype=pl.String).alias("phase"),
                pl.lit(None, dtype=pl.Int64).alias("cycle_number"),
            ])

        # Create a full row_idx -> phase/cycle_number mapping
        # Use range expansion for efficient join
        full_row_idx = []
        full_phase = []
        full_cycle = []
        for start_idx, end_idx, phase, cyc_num in phase_assignments:
            count = end_idx - start_idx + 1
            full_row_idx.extend(range(start_idx, end_idx + 1))
            full_phase.extend([phase] * count)
            full_cycle.extend([cyc_num] * count)

        mapping_full = pl.DataFrame({
            "row_idx": full_row_idx,
            "phase": full_phase,
            "cycle_number": pl.Series(full_cycle, dtype=pl.Int64),
        })

        # Join with original df
        result = df.join(mapping_full, on="row_idx", how="left")

        # Step 8: Validate cycle duration (≥ min_duration seconds)
        result = self._validate_cycle_durations(result, min_duration)

        return result

    def _validate_cycle_durations(self, df: pl.DataFrame, min_duration: int) -> pl.DataFrame:
        """Validate that each cycle meets minimum duration requirement."""
        # Parse time strings to seconds
        time_parts = df["time"].str.split(":")
        time_seconds = (
            time_parts.list.get(0).cast(pl.Int64) * 3600
            + time_parts.list.get(1).cast(pl.Int64) * 60
            + time_parts.list.get(2).cast(pl.Int64)
        )

        df = df.with_columns([time_seconds.alias("time_seconds")])

        # Get cycle numbers
        complete_cycles = df.filter(pl.col("cycle_number").is_not_null())
        if complete_cycles.height == 0:
            return df.drop("time_seconds")

        cycle_numbers = complete_cycles["cycle_number"].unique().to_list()

        invalid_cycles = []
        for cyc_num in cycle_numbers:
            cycle_data = df.filter(pl.col("cycle_number") == cyc_num)
            if cycle_data.height < 2:
                invalid_cycles.append(cyc_num)
                continue

            # Calculate duration handling midnight resets
            first_time = cycle_data["time_seconds"][0]
            last_time = cycle_data["time_seconds"][-1]

            if last_time >= first_time:
                duration = last_time - first_time
            else:
                # Midnight reset
                duration = (24 * 3600 - first_time) + last_time

            if duration < min_duration:
                invalid_cycles.append(cyc_num)

        # Set invalid cycles to null
        if invalid_cycles:
            df = df.with_columns([
                pl.when(pl.col("cycle_number").is_in(invalid_cycles))
                .then(None)
                .otherwise(pl.col("cycle_number"))
                .alias("cycle_number")
            ])

        return df.drop("time_seconds")
