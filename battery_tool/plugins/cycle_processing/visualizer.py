from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from battery_tool.visualizers.base import BaseVisualizer
from battery_tool.core.config import Config


class CycleVisualizer(BaseVisualizer):
    """Visualizer for battery cycle data - generates 7 types of PNG charts."""
    
    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    def visualize(self, df: pl.DataFrame, output_dir: Path):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self._plot_all_cycles_module_voltage(df, output_dir)
        self._plot_all_cycles_cell_voltage(df, output_dir)
        self._plot_single_cycle_voltage(df, output_dir)
        self._plot_compare_cc_discharge(df, output_dir)
        self._plot_capacity_per_cycle(df, output_dir)

    def _plot_all_cycles_module_voltage(self, df: pl.DataFrame, output_dir: Path):
        """All 200 cycles module voltage overlay (every 5th cycle as faint line, cycle 1 and 200 as bold colored lines)."""
        fig, ax = plt.subplots(figsize=(16, 10))
        cycle_nums = sorted(df["cycle_number"].unique().to_list())
        
        # Every 5th cycle as faint line
        for cn in cycle_nums[::5]:
            cdf = df.filter(pl.col("cycle_number") == cn).sort("elapsed_seconds")
            if cdf.height > 0:
                ax.plot(cdf["elapsed_seconds"], cdf["voltage"], alpha=0.3, lw=0.8, color="gray")
        
        # Highlight first and last
        for cn, color, label in [
            (min(cycle_nums), "blue", f"Cycle {min(cycle_nums)}"),
            (max(cycle_nums), "red", f"Cycle {max(cycle_nums)}"),
        ]:
            cdf = df.filter(pl.col("cycle_number") == cn).sort("elapsed_seconds")
            if cdf.height > 0:
                ax.plot(cdf["elapsed_seconds"], cdf["voltage"], color=color, lw=2.0, label=label)
        
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Module Voltage (mV)")
        ax.set_title("All Cycles - Module Voltage")
        ax.legend()
        fig.savefig(output_dir / "all_cycles_module_voltage.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_all_cycles_cell_voltage(self, df: pl.DataFrame, output_dir: Path):
        """All 200 cycles cell voltage overlay (every 5th cycle, 4 cells each)."""
        fig, ax = plt.subplots(figsize=(16, 10))
        cycle_nums = sorted(df["cycle_number"].unique().to_list())
        
        for cn in cycle_nums[::5]:
            cdf = df.filter(pl.col("cycle_number") == cn).sort("elapsed_seconds")
            if cdf.height > 0:
                for i in range(1, 5):
                    ax.plot(cdf["elapsed_seconds"], cdf[f"voltage{i}"], alpha=0.2, lw=0.5, color="gray")
        
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Cell Voltage (mV)")
        ax.set_title("All Cycles - Cell Voltage")
        fig.savefig(output_dir / "all_cycles_cell_voltage.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_single_cycle_voltage(self, df: pl.DataFrame, output_dir: Path):
        """Individual cycle voltage plots for selected cycles (N=1,50,100,150,200)."""
        for cn in self.config.csv_export_cycles:
            cdf = df.filter(pl.col("cycle_number") == cn).sort("elapsed_seconds")
            if cdf.height == 0:
                continue
            
            # Module voltage
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(cdf["elapsed_seconds"], cdf["voltage"], lw=1.0, color="blue")
            ax.set_xlabel("Elapsed Time (s)")
            ax.set_ylabel("Module Voltage (mV)")
            ax.set_title(f"Cycle {cn} - Module Voltage")
            fig.savefig(output_dir / f"cycle_{cn}_module_voltage.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            
            # Cell voltage (4 cells on same plot)
            fig, ax = plt.subplots(figsize=(12, 6))
            for i in range(1, 5):
                ax.plot(cdf["elapsed_seconds"], cdf[f"voltage{i}"], label=f"Cell {i}")
            ax.set_xlabel("Elapsed Time (s)")
            ax.set_ylabel("Cell Voltage (mV)")
            ax.set_title(f"Cycle {cn} - Cell Voltage")
            ax.legend()
            fig.savefig(output_dir / f"cycle_{cn}_cell_voltage.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    def _plot_compare_cc_discharge(self, df: pl.DataFrame, output_dir: Path):
        """CC charge and discharge voltage comparison for selected cycles (aligned to start of CC/discharge)."""
        compare_cycles = [cn for cn in self.config.csv_export_cycles 
                         if cn in df["cycle_number"].unique().to_list()]
        if not compare_cycles:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 6))
        
        # CC charge comparison (aligned to start of CC)
        ax = axes[0]
        for cn in compare_cycles:
            ccdf = df.filter(
                (pl.col("cycle_number") == cn) & (pl.col("sub_phase") == "cc_charge")
            ).sort("elapsed_seconds")
            if ccdf.height > 0:
                t0 = ccdf["elapsed_seconds"][0]
                ax.plot(ccdf["elapsed_seconds"] - t0, ccdf["voltage"], label=f"Cycle {cn}")
        ax.set_xlabel("Time from CC Start (s)")
        ax.set_ylabel("Module Voltage (mV)")
        ax.set_title("CC Charge Voltage Comparison")
        ax.legend()
        
        # Discharge comparison (aligned to start of discharge)
        ax = axes[1]
        for cn in compare_cycles:
            ddf = df.filter(
                (pl.col("cycle_number") == cn) & (pl.col("sub_phase") == "discharge")
            ).sort("elapsed_seconds")
            if ddf.height > 0:
                t0 = ddf["elapsed_seconds"][0]
                ax.plot(ddf["elapsed_seconds"] - t0, ddf["voltage"], label=f"Cycle {cn}")
        ax.set_xlabel("Time from Discharge Start (s)")
        ax.set_ylabel("Module Voltage (mV)")
        ax.set_title("Discharge Voltage Comparison")
        ax.legend()
        
        fig.savefig(output_dir / "compare_cc_discharge_module_voltage.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_capacity_per_cycle(self, df: pl.DataFrame, output_dir: Path):
        """Charge and discharge capacity per cycle (line chart with markers)."""
        cap = df.group_by("cycle_number").agg([
            (pl.col("ah").max() - pl.col("ah").min()).alias("capacity_delta")
        ]).sort("cycle_number")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(cap["cycle_number"], cap["capacity_delta"], marker="o", ms=3, lw=1.0)
        ax.set_xlabel("Cycle Number")
        ax.set_ylabel("Capacity Delta (Ah)")
        ax.set_title("Capacity Per Cycle")
        fig.savefig(output_dir / "capacity_per_cycle.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
