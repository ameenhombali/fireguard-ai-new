"""Unit and stress tests for resource optimisation and Phase 7 benchmarking."""

import pytest

from modules.agents import create_default_fleet
from modules.benchmarking import (
    BENCHMARK_SCENARIOS,
    create_fleet,
    run_benchmark_episode,
)
from modules.optimization import (
    assign_targets_placeholder,
    compare_strategies,
    list_strategies,
    run_strategy_episode,
)


def test_strategies_defined() -> None:
    names = {s.name for s in list_strategies()}
    assert names == {"baseline", "optimised"}


def test_unknown_strategy_raises() -> None:
    fleet = create_default_fleet()
    with pytest.raises(ValueError):
        assign_targets_placeholder(fleet, strategy="invalid_strategy")


def test_compare_strategies_runs_under_identical_seed() -> None:
    result = compare_strategies(
        scenario_name="Calm Dry Forest (Test Scenario)",
        seed=42,
        max_steps=20,
    )
    assert "baseline" in result and "optimised" in result
    b = result["baseline"]["metrics"]
    o = result["optimised"]["metrics"]
    assert b.burned_area_km2 >= 0.0
    assert o.burned_area_km2 >= 0.0
    assert b.resource_consumed >= 0.0
    assert o.resource_consumed >= 0.0


def test_run_strategy_episode_reproducible() -> None:
    m1, _, _, _ = run_strategy_episode("High-Wind Ridge (Test Scenario)", strategy="optimised", seed=7, max_steps=15)
    m2, _, _, _ = run_strategy_episode("High-Wind Ridge (Test Scenario)", strategy="optimised", seed=7, max_steps=15)
    assert m1 == m2


def test_fleet_validation_edge_cases() -> None:
    with pytest.raises(ValueError):
        create_fleet(n_agents=0)
    with pytest.raises(ValueError):
        create_fleet(n_agents=2, water_capacity=0.0)


def test_all_five_benchmark_scenarios_run_and_reproduce() -> None:
    assert len(BENCHMARK_SCENARIOS) == 5
    for sc in BENCHMARK_SCENARIOS:
        r1 = run_benchmark_episode(sc, strategy="optimised", seed=42, n_agents=4, water_capacity=100.0)
        r2 = run_benchmark_episode(sc, strategy="optimised", seed=42, n_agents=4, water_capacity=100.0)
        assert r1 == r2
        assert r1["burned_area_km2"] >= 0.0
        assert r1["water_consumed"] >= 0.0
        assert r1["travel_distance_cells"] >= 0.0


def test_multi_outbreak_stress_with_limited_fleet() -> None:
    multi = next(s for s in BENCHMARK_SCENARIOS if s.name == "Multiple Simultaneous Wildfires")
    res = run_benchmark_episode(multi, strategy="optimised", seed=42, n_agents=2, water_capacity=50.0)
    assert res["n_agents"] == 2
    assert res["water_consumed"] <= 100.0  # Cannot exceed total tank capacity
    assert res["final_step"] <= multi.max_steps
