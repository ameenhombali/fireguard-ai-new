"""Multi-scenario resource optimisation benchmarking and stress tests (Phase 7).

Uses the real 64x64 simulation engine (``modules.fire_simulation``) and real
autonomous agent logic (``modules.agents``). Both strategies run under
identical initial conditions (same scenario, seed, and fleet configuration).
No results or improvements are ever fabricated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from modules.agents import (
    FirefightingAgent,
    assign_targets_baseline,
    assign_targets_coordinated,
    execute_agent_actions,
)
from modules.fire_simulation import (
    GRID_SIZE,
    SimulationState,
    WeatherConfig,
    build_elevation_grid,
    build_fuel_grid,
    ignite_cell,
    step_simulation,
)

PROCESSED_DIR = Path("data/processed")
BENCHMARK_CSV_PATH = PROCESSED_DIR / "phase7_benchmark_results.csv"
BENCHMARK_JSON_PATH = PROCESSED_DIR / "phase7_benchmark_summary.json"


@dataclass(frozen=True)
class BenchmarkScenario:
    """Definition of a reproducible synthetic benchmark scenario."""

    name: str
    description: str
    weather: WeatherConfig
    ignition_points: List[Tuple[int, int]]
    fuel_pattern: str = "uniform"
    elevation_pattern: str = "flat"
    max_steps: int = 30


BENCHMARK_SCENARIOS: List[BenchmarkScenario] = [
    BenchmarkScenario(
        name="Small Wildfire",
        description="Single ignition, mild dry wind (10 km/h East), uniform fuel.",
        weather=WeatherConfig(
            wind_speed_kmh=10.0,
            wind_direction_deg=90.0,
            temperature_c=31.0,
            relative_humidity_pct=32.0,
        ),
        ignition_points=[(32, 24)],
        fuel_pattern="uniform",
        elevation_pattern="flat",
        max_steps=30,
    ),
    BenchmarkScenario(
        name="Medium Wildfire",
        description="Two simultaneous ignitions, moderate East wind (18 km/h), dry.",
        weather=WeatherConfig(
            wind_speed_kmh=18.0,
            wind_direction_deg=90.0,
            temperature_c=34.0,
            relative_humidity_pct=25.0,
        ),
        ignition_points=[(26, 22), (38, 30)],
        fuel_pattern="uniform",
        elevation_pattern="gentle_east",
        max_steps=30,
    ),
    BenchmarkScenario(
        name="Large Wildfire",
        description="Three spread ignitions on dense patchy fuel, 24 km/h NE wind.",
        weather=WeatherConfig(
            wind_speed_kmh=24.0,
            wind_direction_deg=45.0,
            temperature_c=36.0,
            relative_humidity_pct=20.0,
        ),
        ignition_points=[(24, 24), (36, 36), (44, 22)],
        fuel_pattern="dense_patches",
        elevation_pattern="gentle_east",
        max_steps=30,
    ),
    BenchmarkScenario(
        name="Multiple Simultaneous Wildfires",
        description="Five simultaneous outbreaks across grid quadrants, 20 km/h East.",
        weather=WeatherConfig(
            wind_speed_kmh=20.0,
            wind_direction_deg=90.0,
            temperature_c=35.0,
            relative_humidity_pct=22.0,
        ),
        ignition_points=[(16, 20), (16, 44), (32, 32), (48, 20), (48, 44)],
        fuel_pattern="uniform",
        elevation_pattern="flat",
        max_steps=30,
    ),
    BenchmarkScenario(
        name="High-Wind Wildfire",
        description="Two outbreaks, strong 38 km/h NE wind, hot/very dry, rising NE ridge.",
        weather=WeatherConfig(
            wind_speed_kmh=38.0,
            wind_direction_deg=45.0,
            temperature_c=39.0,
            relative_humidity_pct=15.0,
        ),
        ignition_points=[(44, 18), (38, 26)],
        fuel_pattern="dense_patches",
        elevation_pattern="ridge_ne",
        max_steps=30,
    ),
]


def create_fleet(
    n_agents: int = 4,
    water_capacity: float = 100.0,
    speed: int = 3,
) -> List[FirefightingAgent]:
    """Create a deterministic fleet of ``n_agents`` positioned around the 64x64 grid."""
    if n_agents < 1:
        raise ValueError("n_agents must be >= 1")
    if water_capacity <= 0:
        raise ValueError("water_capacity must be > 0")

    base_stations = [
        (14, 14),
        (14, 49),
        (49, 14),
        (49, 49),
        (14, 32),
        (49, 32),
        (32, 14),
        (32, 49),
    ]
    fleet: List[FirefightingAgent] = []
    for i in range(n_agents):
        pos = base_stations[i % len(base_stations)]
        fleet.append(
            FirefightingAgent(
                agent_id=f"FG-{i + 1:02d}",
                position=pos,
                max_speed_cells_per_step=speed,
                suppression_capacity=1.0,
                remaining_resources=float(water_capacity),
                max_resources=float(water_capacity),
            )
        )
    return fleet


def _build_scenario_state(scenario: BenchmarkScenario, seed: int) -> SimulationState:
    fuel = build_fuel_grid(scenario.fuel_pattern, seed=seed)
    elev = build_elevation_grid(scenario.elevation_pattern)
    state = SimulationState(
        fuel_load=fuel,
        elevation_m=elev,
        weather=scenario.weather,
        seed=seed,
        scenario_name=scenario.name,
        is_test_scenario=True,
    )
    for r, c in scenario.ignition_points:
        ignite_cell(state, r, c)
    state.record_snapshot()
    return state


def run_benchmark_episode(
    scenario: BenchmarkScenario,
    strategy: str,
    seed: int = 42,
    n_agents: int = 4,
    water_capacity: float = 100.0,
    speed: int = 3,
) -> Dict[str, object]:
    """Run one reproducible benchmark episode and return all measured metrics."""
    if strategy not in {"baseline", "optimised"}:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    state = _build_scenario_state(scenario, seed=seed)
    fleet = create_fleet(n_agents=n_agents, water_capacity=water_capacity, speed=speed)
    assign_fn = assign_targets_baseline if strategy == "baseline" else assign_targets_coordinated

    containment_time_min: Optional[int] = None

    for _ in range(scenario.max_steps):
        if state.burning_cells == 0:
            containment_time_min = state.elapsed_minutes
            break
        assign_fn(fleet, state)
        execute_agent_actions(fleet, state)
        if state.burning_cells == 0:
            containment_time_min = state.elapsed_minutes
            break
        step_simulation(state)

    if containment_time_min is None and state.burning_cells == 0:
        containment_time_min = state.elapsed_minutes

    water_consumed = float(sum(a.water_used for a in fleet))
    cells_suppressed = int(sum(a.cells_suppressed for a in fleet))
    travel_dist = float(sum(a.distance_traveled_cells for a in fleet))
    efficiency = (cells_suppressed / water_consumed) if water_consumed > 0 else 0.0

    return {
        "scenario": scenario.name,
        "strategy": strategy,
        "seed": seed,
        "n_agents": n_agents,
        "water_capacity_per_agent": water_capacity,
        "initial_ignitions": len(scenario.ignition_points),
        "contained": state.burning_cells == 0,
        "burned_area_km2": round(state.burned_area_km2, 4),
        "burned_cells": state.burned_cells,
        "remaining_active_fires": state.burning_cells,
        "containment_time_min": containment_time_min,
        "water_consumed": round(water_consumed, 2),
        "cells_suppressed": cells_suppressed,
        "travel_distance_cells": round(travel_dist, 2),
        "resource_efficiency_cells_per_water": round(efficiency, 4),
        "final_step": state.step,
    }


def _pick_winner(base: Dict[str, object], opt: Dict[str, object]) -> str:
    """Honestly pick the better strategy or 'tie' using containment & burned area."""
    def _rank_key(r: Dict[str, object]) -> Tuple[int, float, int, float]:
        ct = r["containment_time_min"]
        return (
            0 if r["contained"] else 1,
            float(r["burned_area_km2"]),
            int(r["remaining_active_fires"]),
            float(ct) if ct is not None else float("inf"),
        )

    b_key = _rank_key(base)
    o_key = _rank_key(opt)
    if b_key < o_key:
        return "baseline"
    if o_key < b_key:
        return "optimised"
    return "tie"


def run_full_benchmark_suite(
    seeds: Optional[List[int]] = None,
    fleet_configs: Optional[List[Tuple[int, float]]] = None,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run all 5 scenarios across seeds and fleet configurations."""
    seeds_to_use = seeds if seeds is not None else [42, 7]
    configs_to_use = fleet_configs if fleet_configs is not None else [(2, 100.0), (4, 100.0), (6, 150.0)]

    rows: List[Dict[str, object]] = []
    comparisons: List[Dict[str, object]] = []

    for scenario in BENCHMARK_SCENARIOS:
        for n_agents, water_cap in configs_to_use:
            for seed in seeds_to_use:
                base = run_benchmark_episode(
                    scenario, "baseline", seed=seed, n_agents=n_agents, water_capacity=water_cap
                )
                opt = run_benchmark_episode(
                    scenario, "optimised", seed=seed, n_agents=n_agents, water_capacity=water_cap
                )
                winner = _pick_winner(base, opt)
                base["winner"] = winner
                opt["winner"] = winner
                rows.extend([base, opt])
                comparisons.append(
                    {
                        "scenario": scenario.name,
                        "n_agents": n_agents,
                        "water_capacity": water_cap,
                        "seed": seed,
                        "winner": winner,
                        "burned_area_delta_opt_minus_base": round(
                            float(opt["burned_area_km2"]) - float(base["burned_area_km2"]), 4
                        ),
                    }
                )

    df = pd.DataFrame(rows)

    winner_counts = pd.Series([c["winner"] for c in comparisons]).value_counts().to_dict()
    summary: Dict[str, object] = {
        "total_paired_experiments": len(comparisons),
        "total_episodes_run": len(rows),
        "seeds": seeds_to_use,
        "fleet_configs": [{"n_agents": n, "water_capacity": w} for n, w in configs_to_use],
        "winner_counts": {str(k): int(v) for k, v in winner_counts.items()},
        "grid_size": GRID_SIZE,
        "note": (
            "All scenarios use synthetic configurable weather/fuel/elevation presets "
            "with identical initial conditions per paired baseline/optimised run."
        ),
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(BENCHMARK_CSV_PATH, index=False)
        with BENCHMARK_JSON_PATH.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return df, summary


def load_saved_benchmark_results() -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, object]]]:
    """Load saved Phase 7 benchmark outputs if present."""
    if not BENCHMARK_CSV_PATH.exists() or not BENCHMARK_JSON_PATH.exists():
        return None, None
    df = pd.read_csv(BENCHMARK_CSV_PATH)
    with BENCHMARK_JSON_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    return df, summary


if __name__ == "__main__":
    df, summary = run_full_benchmark_suite(save_outputs=True)
    print(json.dumps(summary, indent=2))
    print("\n--- Per-Scenario Mean Results (4 agents, 100 water, across seeds) ---")
    sub = df[(df["n_agents"] == 4) & (df["water_capacity_per_agent"] == 100.0)]
    print(
        sub.groupby(["scenario", "strategy"])[
            [
                "burned_area_km2",
                "remaining_active_fires",
                "water_consumed",
                "cells_suppressed",
                "travel_distance_cells",
                "resource_efficiency_cells_per_water",
            ]
        ]
        .mean()
        .round(3)
        .to_string()
    )
