from pathlib import Path
import polars as pl
from battery_tool.core.config import Config
from battery_tool.readers.base import BaseReader
from battery_tool.processors.base import BaseProcessor
from battery_tool.exporters.base import BaseExporter
from battery_tool.visualizers.base import BaseVisualizer

# Direct imports of plugin implementations
from plugins.cycle_processing.reader import CycleReader
from plugins.cycle_processing.cycle_detector import CycleDetector
from plugins.cycle_processing.phase_segmenter import PhaseSegmenter
from plugins.cycle_processing.time_stitcher import TimeStitcher
from plugins.cycle_processing.validator import Validator
from plugins.cycle_processing.exporter import Exporter
from plugins.cycle_processing.visualizer import CycleVisualizer

# Resolve project root: battery_tool/src/battery_tool/core -> battery_tool/
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent

# Global cycle number mapping: folder name -> (start_cycle, end_cycle)
FOLDER_CYCLE_MAP = {
    "1-27": (1, 27),
    "28-46": (28, 46),
    "47-50": (47, 50),
    "51-66": (51, 66),
    "67-87": (67, 87),
    "88-100": (88, 100),
    "101-113": (101, 113),
    "114-150": (114, 150),
    "151-157": (151, 157),
    "158-200": (158, 200),
}


class Pipeline:
    def __init__(self, config: Config):
        self.config = config
        self._reader: BaseReader = CycleReader()
        self._processors: list[BaseProcessor] = [
            CycleDetector(config),
            PhaseSegmenter(config),
            TimeStitcher(config),
        ]
        self._validator: Validator = Validator(config)
        self._exporter: BaseExporter = Exporter(config)
        self._visualizer: BaseVisualizer = CycleVisualizer(config)

    def run(self):
        """Execute full pipeline on all folders."""
        data_root = _PROJECT_ROOT / self.config.data_root
        output_root = _PROJECT_ROOT / self.config.output_root

        folders = sorted([
            d for d in data_root.iterdir()
            if d.is_dir() and "-" in d.name
        ], key=lambda x: int(x.name.split("-")[0]))

        all_cycles = []
        global_offset = 0

        for folder in folders:
            folder_name = folder.name
            expected_start, expected_end = FOLDER_CYCLE_MAP.get(folder_name, (0, 0))
            expected_count = expected_end - expected_start + 1
            print(f"处理文件夹: {folder_name} (期望 {expected_count} 次循环)")

            df = self._reader.read_folder(folder)

            for processor in self._processors:
                df = processor.process(df)

            # Filter out rows without cycle assignment (non-cycle data)
            df = df.filter(pl.col("cycle_number").is_not_null())

            if df.height == 0:
                print(f"  警告: 文件夹 {folder_name} 未检测到有效循环数据")
                continue

            # Assign global cycle numbers
            df = self._assign_global_cycles(df, expected_start)

            all_cycles.append(df)
            global_offset += expected_count

        if not all_cycles:
            print("错误: 未检测到任何有效循环数据")
            return

        full_df = pl.concat(all_cycles)

        # Validate
        self._validator.process(full_df)

        # Export
        output_dir = output_root / data_root.name
        output_dir.mkdir(parents=True, exist_ok=True)
        self._exporter.export(full_df, output_dir)

        # Visualize
        self._visualizer.visualize(full_df, output_dir / "plots")

        total = full_df["cycle_number"].n_unique()
        print(f"\n处理完成! 总循环数: {total}")
        print(f"输出目录: {output_dir}")

    def _assign_global_cycles(self, df: pl.DataFrame, start_cycle: int) -> pl.DataFrame:
        """Assign global cycle numbers starting from start_cycle."""
        if df.height == 0:
            return df
        local_cycles = sorted([c for c in df["cycle_number"].unique().to_list() if c is not None])
        mapping = {local: start_cycle + i for i, local in enumerate(local_cycles)}
        # Apply mapping using replace_strict
        return df.with_columns(
            pl.col("cycle_number").replace_strict(mapping, default=pl.col("cycle_number"))
        )