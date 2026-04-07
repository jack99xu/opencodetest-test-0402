import pytest
from pathlib import Path
import polars as pl
import tempfile
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from plugins.cycle_processing.exporter import Exporter


class TestExporter:
    @pytest.fixture
    def exporter(self, config):
        return Exporter(config)

    @pytest.fixture
    def sample_df(self):
        """Create a sample DataFrame with multiple cycles."""
        rows = []
        for cn in [1, 50, 100, 150, 200]:
            for t in range(100):
                rows.append({
                    "cycle_number": cn,
                    "phase": "charge" if t < 50 else "discharge",
                    "sub_phase": "cc_charge" if t < 25 else "discharge",
                    "voltage": 13000.0 + t * 0.5,
                    "voltage1": 3200.0 + t * 0.1,
                    "voltage2": 3201.0 + t * 0.1,
                    "voltage3": 3199.0 + t * 0.1,
                    "voltage4": 3200.5 + t * 0.1,
                    "elapsed_seconds": t * 60,
                    "ah": t * 0.01,
                    "curAh": t * 0.01,
                    "current": 42000.0 if t < 50 else -64000.0,
                    "time": f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}",
                })
        return pl.DataFrame(rows)

    def test_parquet_export(self, exporter, sample_df):
        """Test that Parquet file is created with all rows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            exporter.export(sample_df, output_dir)
            assert (output_dir / "cycles.parquet").exists()
            read_df = pl.read_parquet(str(output_dir / "cycles.parquet"))
            assert len(read_df) == 500  # 5 cycles * 100 rows

    def test_csv_export_selected_cycles(self, exporter, sample_df):
        """Test that CSV files are created for selected cycles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            exporter.export(sample_df, output_dir)
            cycles_dir = output_dir / "cycles"
            for cn in [1, 50, 100, 150, 200]:
                assert (cycles_dir / f"cycle_{cn}.csv").exists(), f"Missing cycle_{cn}.csv"
                csv_df = pl.read_csv(str(cycles_dir / f"cycle_{cn}.csv"))
                assert len(csv_df) == 100