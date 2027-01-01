"""Autonomous firefighting agents with grid movement, prioritisation, and suppression."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from modules.fire_simulation import (
    CELL_BURNING,
    CELL_UNBURNED,
    GRID_SIZE,
    NEIGHBOURS,
    SimulationState,
    suppress_cell,
)

GridPosition = Tuple[int, int]


@dataclass
class FirefightingAgent:
    """Represents a single autonomous firefighting unit on the 64x64 grid."""

    agent_id: str
    position: GridPosition
    max_speed_cells_per_step: int = 2
    suppression_capacity: float = 1.0
    remaining_resources: float = 100.0
    max_resources: float = 100.0
    target: Optional[GridPosition] = None
    status: str = "idle"
    distance_traveled_cells: float = 0.0
    cells_suppressed: int = 0
    water_used: float = 0.0
    path_history: List[GridPosition] = field(default_factory=list)

    def __post_init__(self) -> None:
        row, col = self.position
        if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
            raise ValueError(
                f"Agent position {self.position} is outside the {GRID_SIZE}x{GRID_SIZE} grid."
            )
        if self.remaining_resources < 0 or self.max_resources <= 0:
            raise ValueError("Agent resource values must be positive.")
        if self.max_speed_cells_per_step < 1:
            raise ValueError("max_speed_cells_per_step must be >= 1.")
        if not self.path_history:
            self.path_history.append(self.position)

    @property
    def is_available(self) -> bool:
        """True if the agent still has water resources for suppression."""
        return self.remaining_resources > 0.0


def create_default_fleet() -> List[FirefightingAgent]:
    """Return a clean initial fleet of 4 autonomous units near grid quadrants."""
    return [
        FirefightingAgent(agent_id="FG-01", position=(14, 14), max_speed_cells_per_step=3, suppression_capacity=1.0, remaining_resources=100.0, max_resources=100.0),
        FirefightingAgent(agent_id="FG-02", position=(14, 49), max_speed_cells_per_step=3, suppression_capacity=1.0, remaining_resources=100.0, max_resources=100.0),
        FirefightingAgent(agent_id="FG-03", position=(49, 14), max_speed_cells_per_step=3, suppression_capacity=1.0, remaining_resources=100.0, max_resources=100.0),
        FirefightingAgent(agent_id="FG-04", position=(49, 49), max_speed_cells_per_step=3, suppression_capacity=1.0, remaining_resources=100.0, max_resources=100.0),
    ]


def euclidean_distance(a: GridPosition, b: GridPosition) -> float:
    """Compute grid-cell Euclidean distance between two positions."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def score_fire_cell(state: SimulationState, row: int, col: int) -> float:
    """Score a burning cell's priority using intensity and adjacent unburned fuel exposure.

    Higher score = more urgent target to suppress.
    """
    intensity = float(state.intensity[row, col])
    unburned_fuel_neighbors = 0.0
    for dr, dc, _, _, _ in NEIGHBOURS:
        nr, nc = row + dr, col + dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
            if state.grid[nr, nc] == CELL_UNBURNED and state.fuel_load[nr, nc] > 0.0:
                unburned_fuel_neighbors += float(state.fuel_load[nr, nc])
    # Normalized exposure in [0, 1]
    exposure = unburned_fuel_neighbors / 8.0
    return 0.6 * intensity + 0.4 * exposure


def identify_active_fires(state: SimulationState) -> List[GridPosition]:
    """Return list of all currently burning (row, col) cells."""
    coords = np.argwhere(state.grid == CELL_BURNING)
    return [(int(r), int(c)) for r, c in coords]


def move_agent_toward(agent: FirefightingAgent, target: GridPosition) -> float:
    """Move an agent up to ``max_speed_cells_per_step`` grid cells toward ``target``.

    Uses 8-connected greedy stepping along the shortest grid axis deltas.
    Returns Euclidean distance traveled in this step (in grid cells).
    """
    moved = 0.0
    cur_r, cur_c = agent.position
    tgt_r, tgt_c = target

    for _ in range(agent.max_speed_cells_per_step):
        if (cur_r, cur_c) == (tgt_r, tgt_c):
            break
        step_r = 0 if tgt_r == cur_r else (1 if tgt_r > cur_r else -1)
        step_c = 0 if tgt_c == cur_c else (1 if tgt_c > cur_c else -1)
        next_r = max(0, min(GRID_SIZE - 1, cur_r + step_r))
        next_c = max(0, min(GRID_SIZE - 1, cur_c + step_c))
        if (next_r, next_c) == (cur_r, cur_c):
            break
        moved += math.hypot(next_r - cur_r, next_c - cur_c)
        cur_r, cur_c = next_r, next_c
        agent.path_history.append((cur_r, cur_c))

    agent.position = (cur_r, cur_c)
    agent.distance_traveled_cells += moved
    return moved


def assign_targets_baseline(
    agents: List[FirefightingAgent],
    state: SimulationState,
) -> Dict[str, Optional[GridPosition]]:
    """Baseline assignment: each available agent independently picks its nearest burning cell.

    Does NOT prevent multiple agents from clustering on the exact same fire cell
    and ignores fire intensity / unburned-fuel risk.
    """
    active_fires = identify_active_fires(state)
    assignments: Dict[str, Optional[GridPosition]] = {}

    for agent in agents:
        if not agent.is_available:
            agent.target = None
            agent.status = "depleted"
            assignments[agent.agent_id] = None
            continue
        if not active_fires:
            agent.target = None
            agent.status = "idle"
            assignments[agent.agent_id] = None
            continue

        nearest = min(active_fires, key=lambda pos: euclidean_distance(agent.position, pos))
        agent.target = nearest
        agent.status = "en_route"
        assignments[agent.agent_id] = nearest

    return assignments


def assign_targets_coordinated(
    agents: List[FirefightingAgent],
    state: SimulationState,
) -> Dict[str, Optional[GridPosition]]:
    """Coordinated assignment: prioritises high-risk fires and avoids duplicate targeting.

    Utility balances:
    - Fire urgency (intensity + adjacent unburned fuel exposure)
    - Travel distance penalty
    - Unique target reservation so agents spread out across distinct active fires
      whenever enough fires exist.
    """
    active_fires = identify_active_fires(state)
    assignments: Dict[str, Optional[GridPosition]] = {}

    if not active_fires:
        for agent in agents:
            agent.target = None
            agent.status = "idle" if agent.is_available else "depleted"
            assignments[agent.agent_id] = None
        return assignments

    fire_scores: Dict[GridPosition, float] = {
        pos: score_fire_cell(state, pos[0], pos[1]) for pos in active_fires
    }
    reserved_targets: Set[GridPosition] = set()

    # Agents with more remaining resources are assigned first to the highest-value targets
    ordered_agents = sorted(
        agents,
        key=lambda a: (a.is_available, a.remaining_resources),
        reverse=True,
    )

    for agent in ordered_agents:
        if not agent.is_available:
            agent.target = None
            agent.status = "depleted"
            assignments[agent.agent_id] = None
            continue

        # Prefer unreserved fires; only share a target if fewer fires remain than agents
        candidates = [f for f in active_fires if f not in reserved_targets] or active_fires

        def _utility(fire_pos: GridPosition) -> float:
            dist = euclidean_distance(agent.position, fire_pos)
            risk = fire_scores[fire_pos]
            # Higher risk increases utility; larger distance reduces utility
            return (risk * 25.0) - dist

        best_target = max(candidates, key=_utility)
        reserved_targets.add(best_target)
        agent.target = best_target
        agent.status = "en_route"
        assignments[agent.agent_id] = best_target

    return assignments


def execute_agent_actions(
    agents: List[FirefightingAgent],
    state: SimulationState,
    water_cost_per_drop: float = 6.0,
    suppression_range: float = 1.5,
) -> List[dict]:
    """Move each agent toward its target and suppress burning cells within reach.

    Returns a list of suppression activity log entries recorded during this step.
    """
    logs: List[dict] = []

    for agent in agents:
        if not agent.is_available:
            agent.status = "depleted"
            continue
        if agent.target is None:
            agent.status = "idle"
            continue

        move_agent_toward(agent, agent.target)

        # Check target or nearest burning cell within suppression range
        tr, tc = agent.target
        if euclidean_distance(agent.position, (tr, tc)) <= suppression_range and state.grid[tr, tc] == CELL_BURNING:
            target_to_hit: Optional[GridPosition] = (tr, tc)
        else:
            # Opportunistic suppression of an adjacent burning cell while moving
            target_to_hit = None
            ar, ac = agent.position
            for dr, dc, _, _, _ in NEIGHBOURS:
                nr, nc = ar + dr, ac + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and state.grid[nr, nc] == CELL_BURNING:
                    target_to_hit = (nr, nc)
                    break

        if target_to_hit is not None and agent.remaining_resources > 0.0:
            sr, sc = target_to_hit
            extinguished = suppress_cell(state, sr, sc, strength=agent.suppression_capacity)
            used = min(agent.remaining_resources, water_cost_per_drop)
            agent.remaining_resources = max(0.0, agent.remaining_resources - used)
            agent.water_used += used
            agent.status = "suppressing" if agent.remaining_resources > 0 else "depleted"
            if extinguished:
                agent.cells_suppressed += 1
            logs.append(
                {
                    "step": state.step,
                    "agent_id": agent.agent_id,
                    "cell": f"({sr}, {sc})",
                    "extinguished": extinguished,
                    "water_used": round(used, 2),
                    "remaining_resources": round(agent.remaining_resources, 2),
                }
            )
        else:
            agent.status = "en_route"

    return logs
