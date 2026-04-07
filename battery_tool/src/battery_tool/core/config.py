from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class Config:
    current_threshold: float = 100
    current_std_window: int = 60
    min_cycle_duration_seconds: int = 7200
    zero_gap_ratio_cc_max: float = 0.01
    zero_gap_ratio_oscillation_min: float = 0.05
    zero_gap_window_seconds: int = 60
    data_root: str = "模组一"
    output_root: str = "output"
    csv_export_cycles: list = field(default_factory=lambda: [1, 50, 100, 150, 200])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})