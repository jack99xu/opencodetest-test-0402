from battery_tool.core.config import Config
from battery_tool.exporters.base import BaseExporter
from pathlib import Path
import polars as pl


class Exporter(BaseExporter):
    """Exports processed DataFrame to Parquet (all cycles) and CSV (selected cycles)."""
    
    def __init__(self, config: Config):
        self.config = config
    
    def export(self, df: pl.DataFrame, output_dir: Path):
        """Export DataFrame to Parquet and CSV.
        
        Parquet: all cycles with zstd compression
        CSV: selected cycles only (from config.csv_export_cycles)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Parquet: all cycles, zstd compression
        parquet_path = output_dir / "cycles.parquet"
        df.write_parquet(str(parquet_path), compression="zstd")
        print(f"Parquet saved: {parquet_path}")

        # CSV: selected cycles only
        cycles_dir = output_dir / "cycles"
        cycles_dir.mkdir(exist_ok=True)
        for cycle_num in self.config.csv_export_cycles:
            cycle_df = df.filter(pl.col("cycle_number") == cycle_num)
            if cycle_df.height > 0:
                csv_path = cycles_dir / f"cycle_{cycle_num}.csv"
                cycle_df.write_csv(str(csv_path))
                print(f"CSV saved: {csv_path} ({cycle_df.height} rows)")
            else:
                print(f"CSV skipped: cycle {cycle_num} not found")