"""Tests for CycleReader."""
import pytest
from pathlib import Path
from plugins.cycle_processing.reader import CycleReader


class TestCycleReader:
    @pytest.fixture
    def reader(self):
        return CycleReader()

    def test_read_28_46(self, testdata_dir, reader):
        """Test reading 28-46 folder returns correct shape and columns."""
        folder = testdata_dir / "28-46"
        df = reader.read_folder(folder)
        
        # Expect all rows (~221721) since we join on row_index
        assert len(df) > 200000, f"Expected >200000 rows, got {len(df)}"
        assert df.shape[1] == 9, f"Expected 9 columns, got {df.shape[1]}"
        
        expected_cols = [
            "time", "current", "voltage", "ah", "curAh",
            "voltage1", "voltage2", "voltage3", "voltage4"
        ]
        assert df.columns == expected_cols, f"Columns mismatch: {df.columns}"

    def test_read_114_150(self, testdata_dir, reader):
        """Test reading 114-150 folder returns correct shape."""
        folder = testdata_dir / "114-150"
        df = reader.read_folder(folder)
        
        # Expect all rows (~399079) since we join on row_index
        assert len(df) > 300000, f"Expected >300000 rows, got {len(df)}"
        assert df.shape[1] == 9

    def test_missing_module_file(self, testdata_dir, reader, tmp_path):
        """Test FileNotFoundError when -1.csv is missing."""
        with pytest.raises(FileNotFoundError, match="module data"):
            reader.read_folder(tmp_path)

    def test_missing_cell_file(self, testdata_dir, reader, tmp_path):
        """Test FileNotFoundError when -2.csv is missing."""
        # Create a -1.csv file but no -2.csv
        csv_file = tmp_path / "test-1.csv"
        csv_file.write_text("time,current,voltage,ah,curAh,fault\n00:00:00,0.0,13282.0,0.0,0.0,Normal\n")
        
        with pytest.raises(FileNotFoundError, match="cell voltage"):
            reader.read_folder(tmp_path)