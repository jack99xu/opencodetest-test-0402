from abc import ABC, abstractmethod
import polars as pl


class BaseProcessor(ABC):
    @abstractmethod
    def process(self, df: pl.DataFrame) -> pl.DataFrame:
        """Process DataFrame and return modified version."""
        ...