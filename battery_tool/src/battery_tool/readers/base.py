from abc import ABC, abstractmethod
from pathlib import Path
import polars as pl


class BaseReader(ABC):
    @abstractmethod
    def read_folder(self, folder_path: Path) -> pl.DataFrame:
        """Read a subfolder's CSV files and merge module + cell data."""
        ...