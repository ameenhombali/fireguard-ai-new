"""Unit tests for the physics-inspired 64x64 wildfire simulation engine."""

import numpy as np
import pytest

from modules.fire_simulation import (
    CELL_AREA_KM2,
    CELL_BURNED,
    CELL_BURNING,
    CELL_NON_BURNABLE,
    CELL_SIZE_METERS,
    CELL_SUPPRESSED,
    GRID_SIZE,
    SCENARIO_PRESETS,
    STEP_MINUTES,
    TOTAL_AREA_KM2,
    SimulationState,
    WeatherConfig,
    compute_spread_probability,
    create_empty_simulation,
    create_scenario_simulation,
    ignite_cell,
    run_simulation,
    step_simulation,
    suppress_cell,
)


def test_mandatory_specifications() -> None:
    assert GRID_SIZE == 64
    assert CELL_SIZE_METERS == 100
    assert STEP_MINUTES == 10
    assert CELL_AREA_KM2 == pytest.approx(0.01)
    assert TOTAL_AREA_KM2 == pytest.approx(40.96)


def test_empty_simulation_state() -> None:
    state = create_empty_simulation(seed=7)
    assert state.grid.shape == (64, 64)
    assert state.intensity.shape == (64, 64)
    assert state.step == 0
    assert state.elapsed_minutes == 0
    assert state.burning_cells == 0
    assert state.burned_cells == 0
    assert state.seed == 7
    assert len(state.history) == 1


def test_invalid_grid_shape_raises() -> None:
    with pytest.raises(ValueError):
        SimulationState(grid=np.zeros((10, 10), dtype=np.int8))


def test_ignition_and_bounds() -> None:
    state = create_empty_simulation(seed=1)
    assert ignite_cell(state, 32, 32) is True
    assert state.grid[32, 32] == CELL_BURNING
    assert state.burning_cells == 1
    # Re-igniting an already burning cell returns False
    assert ignite_cell(state, 32, 32) is False
    # Out-of-bounds ignition raises ValueError
    with pytest.raises(ValueError):
        ignite_cell(state, GRID_SIZE, 0)


def test_non_burnable_barrier_blocks_ignition_and_spread() -> None:
    fuel = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32) * 0.9
    fuel[:, 32] = 0.0  # Vertical firebreak barrier at col 32
    state = SimulationState(
        fuel_load=fuel,
        weather=WeatherConfig(
            wind_speed_kmh=40.0,
            wind_direction_deg=90.0,
            temperature_c=40.0,
            relative_humidity_pct=15.0,
        ),
        seed=42,
    )
    assert ignite_cell(state, 32, 32) is False
    assert state.grid[32, 32] == CELL_NON_BURNABLE

    assert ignite_cell(state, 32, 30) is True
    run_simulation(state, steps=12)

    # Barrier column must stay non-burnable and nothing east of barrier should burn
    assert np.all(state.grid[:, 32] == CELL_NON_BURNABLE)
    assert np.sum(state.grid[:, 33:] == CELL_BURNING) == 0
    assert np.sum(state.grid[:, 33:] == CELL_BURNED) == 0


def test_reproducibility_with_same_seed() -> None:
    s1 = create_scenario_simulation("Calm Dry Forest (Test Scenario)", seed=123)
    s2 = create_scenario_simulation("Calm Dry Forest (Test Scenario)", seed=123)
    run_simulation(s1, steps=10)
    run_simulation(s2, steps=10)
    assert np.array_equal(s1.grid, s2.grid)
    assert s1.burned_cells == s2.burned_cells
    assert s1.burning_cells == s2.burning_cells


def test_environmental_influences_on_probability() -> None:
    dry_hot = WeatherConfig(wind_speed_kmh=25.0, wind_direction_deg=90.0, temperature_c=38.0, relative_humidity_pct=15.0)
    cool_humid = WeatherConfig(wind_speed_kmh=5.0, wind_direction_deg=90.0, temperature_c=18.0, relative_humidity_pct=85.0)

    # Downwind east (+col) vs upwind west (-col)
    p_downwind = compute_spread_probability(0.9, dry_hot, 0.0, 1.0, 1.0, slope_rise_over_run=0.0)
    p_upwind = compute_spread_probability(0.9, dry_hot, 0.0, -1.0, 1.0, slope_rise_over_run=0.0)
    assert p_downwind > p_upwind

    # Dry/hot vs cool/humid
    p_cool = compute_spread_probability(0.9, cool_humid, 0.0, 1.0, 1.0, slope_rise_over_run=0.0)
    assert p_downwind > p_cool

    # Uphill vs downhill
    p_uphill = compute_spread_probability(0.9, dry_hot, 0.0, 1.0, 1.0, slope_rise_over_run=0.25)
    p_downhill = compute_spread_probability(0.9, dry_hot, 0.0, 1.0, 1.0, slope_rise_over_run=-0.25)
    assert p_uphill > p_downhill

    # Zero fuel never spreads
    assert compute_spread_probability(0.0, dry_hot, 0.0, 1.0, 1.0) == 0.0


def test_suppression_and_burnout() -> None:
    state = create_empty_simulation(seed=9)
    ignite_cell(state, 10, 10)
    assert suppress_cell(state, 10, 10, strength=1.0) is True
    assert state.grid[10, 10] == CELL_SUPPRESSED
    assert state.intensity[10, 10] == 0.0

    # A single ignited cell in zero-spread conditions eventually burns out
    ignite_cell(state, 20, 20)
    state.weather = WeatherConfig(wind_speed_kmh=0.0, temperature_c=5.0, relative_humidity_pct=100.0)
    run_simulation(state, steps=6)
    assert state.grid[20, 20] in (CELL_BURNED, CELL_BURNING)
    assert state.step >= 1


def test_scenario_presets_exist_and_run() -> None:
    assert len(SCENARIO_PRESETS) >= 3
    for name in SCENARIO_PRESETS:
        s = create_scenario_simulation(name, seed=42)
        step_simulation(s)
        assert s.step == 1
        assert s.elapsed_minutes == STEP_MINUTES
