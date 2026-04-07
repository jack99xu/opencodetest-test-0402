from enum import Enum


class Phase(str, Enum):
    """Main phase of a battery cycle."""
    CHARGE = "charge"
    REST_AFTER_CHARGE = "rest_after_charge"
    DISCHARGE = "discharge"
    REST_AFTER_DISCHARGE = "rest_after_discharge"
    UNKNOWN = "unknown"


class SubPhase(str, Enum):
    """Sub-phase within a main phase."""
    CC_CHARGE = "cc_charge"
    OSCILLATION_CHARGE = "oscillation_charge"
    REST_AFTER_CHARGE = "rest_after_charge"
    DISCHARGE = "discharge"
    REST_AFTER_DISCHARGE = "rest_after_discharge"


from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class CycleRecord:
    """Record representing a complete battery cycle."""
    cycle_number: int
    start_time: datetime
    end_time: datetime
    duration_seconds: float
    
    # Charge phase data
    charge_start: Optional[datetime] = None
    charge_end: Optional[datetime] = None
    charge_duration_seconds: Optional[float] = None
    charge_ah: Optional[float] = None
    
    # Discharge phase data  
    discharge_start: Optional[datetime] = None
    discharge_end: Optional[datetime] = None
    discharge_duration_seconds: Optional[float] = None
    discharge_ah: Optional[float] = None
    
    # Rest phases
    rest_after_charge_duration_seconds: Optional[float] = None
    rest_after_discharge_duration_seconds: Optional[float] = None
    
    # Summary
    phase: Optional[Phase] = None
    sub_phase: Optional[SubPhase] = None
    notes: Optional[str] = None