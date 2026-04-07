from abc import ABC, abstractmethod
from pathlib import Path
import polars as pl


class BaseExporter(ABC):
    @abstractmethod
    def export(self, df: pl.DataFrame, output_dir: Path):
        """Export DataFrame to Parquet/CSV."""
        ...