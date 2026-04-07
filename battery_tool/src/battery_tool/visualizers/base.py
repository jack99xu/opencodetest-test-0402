from abc import ABC, abstractmethod
from pathlib import Path
import polars as pl


class BaseVisualizer(ABC):
    @abstractmethod
    def visualize(self, df: pl.DataFrame, output_dir: Path):
        """Generate visualization charts."""
        ...