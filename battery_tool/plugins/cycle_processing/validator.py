from battery_tool.core.config import Config
from battery_tool.processors.base import BaseProcessor
from battery_tool.core.data_model import Phase
import polars as pl


class Validator(BaseProcessor):
    """Validates cycle data after full pipeline processing."""

    def __init__(self, config: Config):
        self.config = config
        self.validation_report = {}

    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        """Validate cycle data. Does NOT modify DataFrame."""
        complete = df.filter(pl.col("cycle_number").is_not_null())
        unique_cycles = complete["cycle_number"].n_unique()

        self.validation_report = {
            "total_cycles": unique_cycles,
            "phases_present": sorted(complete["phase"].unique().to_list()),
            "all_four_phases": set(complete["phase"].unique().to_list()) == {
                Phase.CHARGE.value, Phase.REST_AFTER_CHARGE.value,
                Phase.DISCHARGE.value, Phase.REST_AFTER_DISCHARGE.value,
            },
        }

        # Check each cycle has 4 phases
        cycle_phases = complete.group_by("cycle_number").agg(
            pl.col("phase").unique().alias("phases")
        )
        incomplete = cycle_phases.filter(pl.col("phases").list.len() < 4)
        if incomplete.height > 0:
            self.validation_report["incomplete_cycles"] = incomplete["cycle_number"].to_list()

        # Check cycle durations
        if "elapsed_seconds" in df.columns:
            cycle_durations = complete.group_by("cycle_number").agg(
                (pl.col("elapsed_seconds").max() - pl.col("elapsed_seconds").min()).alias("duration")
            )
            short = cycle_durations.filter(
                pl.col("duration") < self.config.min_cycle_duration_seconds
            )
            if short.height > 0:
                self.validation_report["short_cycles"] = short["cycle_number"].to_list()

        # Print report
        print(f"=== 校验报告 ===")
        print(f"总循环数: {self.validation_report['total_cycles']}")
        print(f"阶段: {self.validation_report['phases_present']}")
        print(f"四阶段完整: {self.validation_report.get('all_four_phases', False)}")
        if "incomplete_cycles" in self.validation_report:
            print(f"不完整循环: {self.validation_report['incomplete_cycles']}")
        if "short_cycles" in self.validation_report:
            print(f"时长不足循环: {self.validation_report['short_cycles']}")
        print(f"================")

        return df

    def validate_folder_count(self, df: pl.DataFrame, expected_count: int, folder_name: str) -> bool:
        """Validate that a single folder's cycle count matches expected."""
        complete = df.filter(pl.col("cycle_number").is_not_null())
        actual_count = complete["cycle_number"].n_unique()
        if actual_count != expected_count:
            print(f"校验失败 [{folder_name}]: 期望{expected_count}次, 实际{actual_count}次")
            return False
        print(f"校验通过 [{folder_name}]: {actual_count}次循环")
        return True