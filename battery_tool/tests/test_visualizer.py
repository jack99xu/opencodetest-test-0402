import pytest
from pathlib import Path
import polars as pl
import tempfile
import sys

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from plugins.cycle_processing.visualizer import CycleVisualizer


class TestVisualizer:
    @pytest.fixture
    def visualizer(self, config):
        return CycleVisualizer(config)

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

    def test_generates_png_files(self, visualizer, sample_df):
        """Test that all 7 PNG chart types are generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            
            # Check all expected files exist and are non-empty
            expected = [
                "all_cycles_module_voltage.png",
                "all_cycles_cell_voltage.png",
                "compare_cc_discharge_module_voltage.png",
                "capacity_per_cycle.png",
            ]
            for cn in [1, 50, 100, 150, 200]:
                expected.append(f"cycle_{cn}_module_voltage.png")
                expected.append(f"cycle_{cn}_cell_voltage.png")
            
            for fname in expected:
                fpath = output_dir / fname
                assert fpath.exists(), f"Missing: {fname}"
                assert fpath.stat().st_size > 0, f"Empty: {fname}"

    def test_all_cycles_module_voltage(self, visualizer, sample_df):
        """Test that all_cycles_module_voltage.png is generated correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            fpath = output_dir / "all_cycles_module_voltage.png"
            assert fpath.exists()
            assert fpath.stat().st_size > 0

    def test_all_cycles_cell_voltage(self, visualizer, sample_df):
        """Test that all_cycles_cell_voltage.png is generated correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            fpath = output_dir / "all_cycles_cell_voltage.png"
            assert fpath.exists()
            assert fpath.stat().st_size > 0

    def test_single_cycle_module_voltage(self, visualizer, sample_df):
        """Test that cycle_N_module_voltage.png files are generated for N=1,50,100,150,200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            for cn in [1, 50, 100, 150, 200]:
                fpath = output_dir / f"cycle_{cn}_module_voltage.png"
                assert fpath.exists(), f"Missing: cycle_{cn}_module_voltage.png"
                assert fpath.stat().st_size > 0, f"Empty: cycle_{cn}_module_voltage.png"

    def test_single_cycle_cell_voltage(self, visualizer, sample_df):
        """Test that cycle_N_cell_voltage.png files are generated for N=1,50,100,150,200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            for cn in [1, 50, 100, 150, 200]:
                fpath = output_dir / f"cycle_{cn}_cell_voltage.png"
                assert fpath.exists(), f"Missing: cycle_{cn}_cell_voltage.png"
                assert fpath.stat().st_size > 0, f"Empty: cycle_{cn}_cell_voltage.png"

    def test_compare_cc_discharge_module_voltage(self, visualizer, sample_df):
        """Test that compare_cc_discharge_module_voltage.png is generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            fpath = output_dir / "compare_cc_discharge_module_voltage.png"
            assert fpath.exists()
            assert fpath.stat().st_size > 0

    def test_capacity_per_cycle(self, visualizer, sample_df):
        """Test that capacity_per_cycle.png is generated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            visualizer.visualize(sample_df, output_dir)
            fpath = output_dir / "capacity_per_cycle.png"
            assert fpath.exists()
            assert fpath.stat().st_size > 0
