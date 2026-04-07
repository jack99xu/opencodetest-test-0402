"""Synthetic data generator for battery cycle testing."""
import polars as pl


def generate_synthetic_cycle_data(
    n_cycles: int = 5,
    rows_per_phase: int = 100,
) -> pl.DataFrame:
    """Generate synthetic battery cycle data for testing.
    
    Creates n_cycles complete cycles, each with 4 phases:
    charge -> rest_after_charge -> discharge -> rest_after_discharge
    
    Each phase has rows_per_phase rows.
    """
    rows = []
    time_sec = 0
    
    for cycle in range(1, n_cycles + 1):
        # Phase 1: Charge (current > 0, ah increasing)
        for i in range(rows_per_phase):
            rows.append({
                "time": f"{time_sec // 3600:02d}:{(time_sec % 3600) // 60:02d}:{time_sec % 60:02d}",
                "current": 42000.0,
                "voltage": 13000.0 + i * 0.5,
                "ah": float(i * 10),
                "curAh": float(i * 10),
                "voltage1": 3250.0 + i * 0.1,
                "voltage2": 3251.0 + i * 0.1,
                "voltage3": 3249.0 + i * 0.1,
                "voltage4": 3250.5 + i * 0.1,
            })
            time_sec += 1
        
        # Phase 2: Rest after charge (current ≈ 0, ah constant then reset)
        for i in range(rows_per_phase):
            rows.append({
                "time": f"{time_sec // 3600:02d}:{(time_sec % 3600) // 60:02d}:{time_sec % 60:02d}",
                "current": 0.0,
                "voltage": 13500.0,
                "ah": 0.0 if i > 0 else float(rows_per_phase * 10),  # reset after first row
                "curAh": 0.0 if i > 0 else float(rows_per_phase * 10),
                "voltage1": 3300.0,
                "voltage2": 3301.0,
                "voltage3": 3299.0,
                "voltage4": 3300.5,
            })
            time_sec += 1
        
        # Phase 3: Discharge (current < 0, ah increasing)
        for i in range(rows_per_phase):
            rows.append({
                "time": f"{time_sec // 3600:02d}:{(time_sec % 3600) // 60:02d}:{time_sec % 60:02d}",
                "current": -64000.0,
                "voltage": 13000.0 - i * 0.3,
                "ah": float(i * 10),
                "curAh": float(i * 10),
                "voltage1": 3200.0 - i * 0.05,
                "voltage2": 3201.0 - i * 0.05,
                "voltage3": 3199.0 - i * 0.05,
                "voltage4": 3200.5 - i * 0.05,
            })
            time_sec += 1
        
        # Phase 4: Rest after discharge (current ≈ 0, ah reset to 0)
        for i in range(rows_per_phase):
            rows.append({
                "time": f"{time_sec // 3600:02d}:{(time_sec % 3600) // 60:02d}:{time_sec % 60:02d}",
                "current": 0.0,
                "voltage": 12500.0,
                "ah": 0.0,
                "curAh": 0.0,
                "voltage1": 3150.0,
                "voltage2": 3151.0,
                "voltage3": 3149.0,
                "voltage4": 3150.5,
            })
            time_sec += 1
        
        # Add gap between cycles (simulates folder boundary)
        time_sec += 100
    
    return pl.DataFrame(rows)
