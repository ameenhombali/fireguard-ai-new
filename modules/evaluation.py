"""Evaluation metrics schema for comparing firefighting strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class EvaluationMetrics:
    """Measured outcome metrics for one strategy run."""

    strategy_name: str
    burned_area_km2: float
    containment_time_minutes: Optional[int]
    resource_consumed: float
    agent_travel_distance_cells: float
    remaining_active_fires: int

    def to_dict(self) -> Dict[str, object]:
        """Serialize metrics for display in tables and charts."""
        return {
            "Strategy": self.strategy_name,
            "Burned Area (km²)": round(self.burned_area_km2, 4),
            "Containment Time (min)": (
                self.containment_time_minutes
                if self.containment_time_minutes is not None
                else "Not contained"
            ),
            "Resource Consumed": round(self.resource_consumed, 2),
            "Agent Travel Distance (cells)": round(self.agent_travel_distance_cells, 2),
            "Remaining Active Fires": self.remaining_active_fires,
        }
