"""Resource optimisation strategies and fair benchmark comparison runner.

Compares ``baseline`` vs ``optimised`` (coordinated) autonomous firefighting
under IDENTICAL initial conditions (same scenario preset, same random seed,
same initial fleet). Never fabricates improvements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from modules.agents import (
    FirefightingAgent,
    assign_targets_baseline,
    assign_targets_coordinated,
    create_default_fleet,
    execute_agent_actions,
)
from modules.evaluation import EvaluationMetrics
from modules.fire_simulation import (
    SimulationState,
    create_scenario_simulation,
    step_simulation,
)

GridPosition = Tuple[int, int]


@dataclass(frozen=True)
class StrategyConfig:
    """Configuration describing a firefighting allocation strategy."""

    name: str
    description: str


BASELINE_STRATEGY = StrategyConfig(
    name="baseline",
    description=(
        "Simple nearest-active-fire assignment without target deconfliction "
        "or fire-risk/intensity prioritisation."
    ),
)

OPTIMISED_STRATEGY = StrategyConfig(
    name="optimised",
    description=(
        "Coordinated multi-factor assignment balancing fire intensity, adjacent "
        "unburned fuel exposure, travel distance, remaining resources, and "
        "unique target reservation (no unnecessary clustering)."
    ),
)


def list_strategies() -> List[StrategyConfig]:
    """Return supported firefighting allocation strategies."""
    return [BASELINE_STRATEGY, OPTIMISED_STRATEGY]


def assign_targets_placeholder(
    agents: List[FirefightingAgent],
    strategy: str = "baseline",
) -> Dict[str, Optional[GridPosition]]:
    """Kept for backward compatibility with Phase 2 interface tests."""
    if strategy not in {BASELINE_STRATEGY.name, OPTIMISED_STRATEGY.name}:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    return {agent.agent_id: agent.target for agent in agents}


def run_strategy_episode(
    scenario_name: str,
    strategy: str = "optimised",
    seed: int = 42,
    max_steps: int = 30,
    agents: Optional[List[FirefightingAgent]] = None,
) -> Tuple[EvaluationMetrics, SimulationState, List[FirefightingAgent], List[dict]]:
    """Run one complete simulation + autonomous firefighting episode."""
    if strategy not in {BASELINE_STRATEGY.name, OPTIMISED_STRATEGY.name}:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    state = create_scenario_simulation(preset_name=scenario_name, seed=seed)
    fleet = agents if agents is not None else create_default_fleet()
    assign_fn = assign_targets_baseline if strategy == "baseline" else assign_targets_coordinated

    suppression_log: List[dict] = []
    containment_time_min: Optional[int] = None

    for _ in range(max_steps):
        if state.burning_cells == 0:
            containment_time_min = state.elapsed_minutes
            break
        assign_fn(fleet, state)
        step_logs = execute_agent_actions(fleet, state)
        suppression_log.extend(step_logs)
        if state.burning_cells == 0:
            containment_time_min = state.elapsed_minutes
            break
        step_simulation(state)

    if containment_time_min is None and state.burning_cells == 0:
        containment_time_min = state.elapsed_minutes

    metrics = EvaluationMetrics(
        strategy_name=strategy,
        burned_area_km2=state.burned_area_km2,
        containment_time_minutes=containment_time_min,
        resource_consumed=sum(a.water_used for a in fleet),
        agent_travel_distance_cells=sum(a.distance_traveled_cells for a in fleet),
        remaining_active_fires=state.burning_cells,
    )
    return metrics, state, fleet, suppression_log


def compare_strategies(
    scenario_name: str = "Calm Dry Forest (Test Scenario)",
    seed: int = 42,
    max_steps: int = 30,
) -> Dict[str, object]:
    """Compare baseline and optimised strategies under identical initial conditions."""
    base_metrics, base_state, base_fleet, base_log = run_strategy_episode(
        scenario_name=scenario_name,
        strategy="baseline",
        seed=seed,
        max_steps=max_steps,
    )
    opt_metrics, opt_state, opt_fleet, opt_log = run_strategy_episode(
        scenario_name=scenario_name,
        strategy="optimised",
        seed=seed,
        max_steps=max_steps,
    )
    return {
        "scenario_name": scenario_name,
        "seed": seed,
        "max_steps": max_steps,
        "baseline": {
            "metrics": base_metrics,
            "state": base_state,
            "fleet": base_fleet,
            "suppression_log": base_log,
        },
        "optimised": {
            "metrics": opt_metrics,
            "state": opt_state,
            "fleet": opt_fleet,
            "suppression_log": opt_log,
        },
    }
