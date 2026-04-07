from pathlib import Path
import polars as pl
from battery_tool.readers.base import BaseReader


class CycleReader(BaseReader):
    """Reads module data (-1.csv) and cell voltage (-2.csv), merges by row index."""

    def read_folder(self, folder_path: Path) -> pl.DataFrame:
        folder = Path(folder_path)

        # Find -1.csv (module data) and -2.csv (cell voltage)
        module_files = list(folder.glob("*-1.csv"))
        cell_files = list(folder.glob("*-2.csv"))

        if not module_files:
            raise FileNotFoundError(
                f"No module data file (*-1.csv) found in {folder}"
            )
        if not cell_files:
            raise FileNotFoundError(
                f"No cell voltage file (*-2.csv) found in {folder}"
            )

        module_file = module_files[0]
        cell_file = cell_files[0]

        # Lazy read with schema overrides for memory efficiency
        # Preserve row order from CSV (chronological order)
        module_df = (
            pl.scan_csv(
                str(module_file),
                schema_overrides={
                    "time": pl.String,
                    "current": pl.Float64,
                    "voltage": pl.Float64,
                    "ah": pl.Float64,
                    "curAh": pl.Float64,
                    "fault": pl.String,
                },
            )
            .select(["time", "current", "voltage", "ah", "curAh"])
            .with_row_index("row_idx")
        )

        cell_df = (
            pl.scan_csv(
                str(cell_file),
                schema_overrides={
                    "time": pl.String,
                    "voltage1": pl.Float64,
                    "voltage2": pl.Float64,
                    "voltage3": pl.Float64,
                    "voltage4": pl.Float64,
                },
            )
            .with_row_index("row_idx")
        )

        # Join on row_index to preserve all rows (time resets at midnight)
        merged = module_df.join(cell_df, on="row_idx", how="inner").collect()

        # Drop join-related columns, keep only needed columns
        merged = merged.select([
            "time", "current", "voltage", "ah", "curAh",
            "voltage1", "voltage2", "voltage3", "voltage4"
        ])

        return merged