"""Physics-inspired 64 x 64 wildfire propagation simulation engine.

Mandatory technical specifications:
- Grid size: 64 x 64 cells
- Cell size: 100 metres (0.01 km^2 per cell, 40.96 km^2 total)
- Step interval: 10 minutes

IMPORTANT SCIENTIFIC NOTICE:
This is a *physics-inspired probabilistic cellular-automaton simulation*.
When external weather/vegetation/DEM datasets are unavailable, configurable
synthetic scenario presets are used and explicitly labelled as test scenarios
(NOT real-world NASA weather or terrain measurements).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Mandatory spatial and temporal specifications
GRID_SIZE: int = 64
CELL_SIZE_METERS: int = 100
CELL_AREA_KM2: float = (CELL_SIZE_METERS * CELL_SIZE_METERS) / 1_000_000.0
TOTAL_AREA_KM2: float = GRID_SIZE * GRID_SIZE * CELL_AREA_KM2
STEP_MINUTES: int = 10

# Discrete cell states
CELL_UNBURNED: int = 0
CELL_BURNING: int = 1
CELL_BURNED: int = 2
CELL_SUPPRESSED: int = 3
CELL_NON_BURNABLE: int = 4

STATE_LABELS = {
    CELL_UNBURNED: "Unburned",
    CELL_BURNING: "Burning",
    CELL_BURNED: "Burned",
    CELL_SUPPRESSED: "Suppressed",
    CELL_NON_BURNABLE: "Non-burnable",
}

# 8-neighbour offsets: (dr, dc, distance_factor, unit_dr, unit_dc)
_SQRT2 = math.sqrt(2.0)
NEIGHBOURS: List[Tuple[int, int, float, float, float]] = [
    (-1, 0, 1.0, -1.0, 0.0),          # N
    (1, 0, 1.0, 1.0, 0.0),            # S
    (0, -1, 1.0, 0.0, -1.0),          # W
    (0, 1, 1.0, 0.0, 1.0),            # E
    (-1, -1, 1.0 / _SQRT2, -1.0 / _SQRT2, -1.0 / _SQRT2),  # NW
    (-1, 1, 1.0 / _SQRT2, -1.0 / _SQRT2, 1.0 / _SQRT2),    # NE
    (1, -1, 1.0 / _SQRT2, 1.0 / _SQRT2, -1.0 / _SQRT2),    # SW
    (1, 1, 1.0 / _SQRT2, 1.0 / _SQRT2, 1.0 / _SQRT2),      # SE
]


@dataclass
class WeatherConfig:
    """Weather parameters for a simulation step (configurable scenario values).

    ``wind_direction_deg`` uses clockwise bearing from North indicating the
    direction the wind blows **TOWARD**:
    0 = North (-row), 90 = East (+col), 180 = South (+row), 270 = West (-col).
    """

    wind_speed_kmh: float = 15.0
    wind_direction_deg: float = 90.0
    temperature_c: float = 32.0
    relative_humidity_pct: float = 30.0

    def __post_init__(self) -> None:
        if self.wind_speed_kmh < 0:
            raise ValueError("wind_speed_kmh must be >= 0")
        if not (0.0 <= self.relative_humidity_pct <= 100.0):
            raise ValueError("relative_humidity_pct must be between 0 and 100")


@dataclass
class ScenarioPreset:
    """Labelled synthetic test scenario preset."""

    name: str
    description: str
    weather: WeatherConfig
    ignition_points: List[Tuple[int, int]]
    fuel_pattern: str = "uniform"
    elevation_pattern: str = "flat"
    is_test_scenario: bool = True


SCENARIO_PRESETS: Dict[str, ScenarioPreset] = {
    "Calm Dry Forest (Test Scenario)": ScenarioPreset(
        name="Calm Dry Forest (Test Scenario)",
        description="Assumed mild wind (12 km/h East), warm/dry conditions, uniform fuel.",
        weather=WeatherConfig(
            wind_speed_kmh=12.0,
            wind_direction_deg=90.0,
            temperature_c=33.0,
            relative_humidity_pct=28.0,
        ),
        ignition_points=[(32, 24)],
        fuel_pattern="uniform",
        elevation_pattern="flat",
    ),
    "High-Wind Ridge (Test Scenario)": ScenarioPreset(
        name="High-Wind Ridge (Test Scenario)",
        description="Assumed strong NE wind (35 km/h), hot/very dry, rising slope to NE.",
        weather=WeatherConfig(
            wind_speed_kmh=35.0,
            wind_direction_deg=45.0,
            temperature_c=38.0,
            relative_humidity_pct=18.0,
        ),
        ignition_points=[(42, 18)],
        fuel_pattern="dense_patches",
        elevation_pattern="ridge_ne",
    ),
    "Humid Low-Fuel (Test Scenario)": ScenarioPreset(
        name="Humid Low-Fuel (Test Scenario)",
        description="Assumed light wind (6 km/h), cooler and humid conditions, sparse fuel.",
        weather=WeatherConfig(
            wind_speed_kmh=6.0,
            wind_direction_deg=180.0,
            temperature_c=22.0,
            relative_humidity_pct=72.0,
        ),
        ignition_points=[(32, 32)],
        fuel_pattern="sparse",
        elevation_pattern="flat",
    ),
    "Barriered Corridor (Test Scenario)": ScenarioPreset(
        name="Barriered Corridor (Test Scenario)",
        description="Assumed moderate wind with non-burnable river/road firebreak corridor.",
        weather=WeatherConfig(
            wind_speed_kmh=22.0,
            wind_direction_deg=90.0,
            temperature_c=34.0,
            relative_humidity_pct=25.0,
        ),
        ignition_points=[(32, 18)],
        fuel_pattern="firebreak_corridor",
        elevation_pattern="gentle_east",
    ),
}


def build_fuel_grid(pattern: str = "uniform", seed: int = 42) -> np.ndarray:
    """Build a 64x64 fuel availability grid in [0.0, 1.0]. Zero = non-burnable."""
    rng = np.random.default_rng(seed)
    if pattern == "uniform":
        return np.full((GRID_SIZE, GRID_SIZE), 0.85, dtype=np.float32)
    if pattern == "sparse":
        return np.clip(rng.normal(0.45, 0.12, size=(GRID_SIZE, GRID_SIZE)), 0.15, 0.75).astype(
            np.float32
        )
    if pattern == "dense_patches":
        fuel = np.clip(rng.normal(0.80, 0.18, size=(GRID_SIZE, GRID_SIZE)), 0.25, 1.0).astype(
            np.float32
        )
        # Small rocky outcrop barrier (non-burnable)
        fuel[18:22, 40:44] = 0.0
        return fuel
    if pattern == "firebreak_corridor":
        fuel = np.full((GRID_SIZE, GRID_SIZE), 0.85, dtype=np.float32)
        # Non-burnable vertical river/road barrier with a small bridge gap
        fuel[:, 34:37] = 0.0
        fuel[28:31, 34:37] = 0.6
        return fuel
    raise ValueError(f"Unknown fuel pattern: {pattern!r}")


def build_elevation_grid(pattern: str = "flat") -> np.ndarray:
    """Build a 64x64 elevation grid in metres (synthetic scenario terrain)."""
    rows = np.arange(GRID_SIZE, dtype=np.float32)[:, None]
    cols = np.arange(GRID_SIZE, dtype=np.float32)[None, :]
    if pattern == "flat":
        return np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    if pattern == "gentle_east":
        return (cols * 4.0) + np.zeros_like(rows)
    if pattern == "ridge_ne":
        return (cols * 8.0) + ((GRID_SIZE - 1 - rows) * 8.0)
    raise ValueError(f"Unknown elevation pattern: {pattern!r}")


def _wind_vector(wind_direction_deg: float) -> Tuple[float, float]:
    """Convert clockwise bearing from North (blowing TOWARD) to (dr, dc) unit vector."""
    rad = math.radians(wind_direction_deg)
    dr = -math.cos(rad)  # North (0 deg) => -1 row
    dc = math.sin(rad)   # East (90 deg) => +1 col
    return dr, dc


@dataclass
class SimulationState:
    """Complete mutable state of the 64x64 wildfire simulation grid."""

    grid: np.ndarray = field(
        default_factory=lambda: np.full((GRID_SIZE, GRID_SIZE), CELL_UNBURNED, dtype=np.int8)
    )
    intensity: np.ndarray = field(
        default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    )
    fuel_load: np.ndarray = field(
        default_factory=lambda: np.full((GRID_SIZE, GRID_SIZE), 0.85, dtype=np.float32)
    )
    elevation_m: np.ndarray = field(
        default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    )
    burn_steps_left: np.ndarray = field(
        default_factory=lambda: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
    )
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    step: int = 0
    seed: int = 42
    scenario_name: str = "Empty"
    is_test_scenario: bool = True
    history: List[dict] = field(default_factory=list)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.grid.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(f"Grid must have shape ({GRID_SIZE}, {GRID_SIZE}), got {self.grid.shape}")
        if self.intensity.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(
                f"Intensity grid must have shape ({GRID_SIZE}, {GRID_SIZE}), got {self.intensity.shape}"
            )
        if self.fuel_load.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(
                f"fuel_load grid must have shape ({GRID_SIZE}, {GRID_SIZE}), got {self.fuel_load.shape}"
            )
        if self.elevation_m.shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(
                f"elevation_m grid must have shape ({GRID_SIZE}, {GRID_SIZE}), got {self.elevation_m.shape}"
            )
        # Mark non-burnable cells explicitly
        non_burn = self.fuel_load <= 0.0
        self.grid[non_burn & (self.grid == CELL_UNBURNED)] = CELL_NON_BURNABLE
        self._rng = np.random.default_rng(self.seed)

    @property
    def elapsed_minutes(self) -> int:
        return self.step * STEP_MINUTES

    @property
    def burning_cells(self) -> int:
        return int(np.sum(self.grid == CELL_BURNING))

    @property
    def burned_cells(self) -> int:
        return int(np.sum(self.grid == CELL_BURNED))

    @property
    def suppressed_cells(self) -> int:
        return int(np.sum(self.grid == CELL_SUPPRESSED))

    @property
    def non_burnable_cells(self) -> int:
        return int(np.sum(self.grid == CELL_NON_BURNABLE))

    @property
    def unburned_cells(self) -> int:
        return int(np.sum(self.grid == CELL_UNBURNED))

    @property
    def burned_area_km2(self) -> float:
        return self.burned_cells * CELL_AREA_KM2

    @property
    def affected_area_km2(self) -> float:
        return (self.burned_cells + self.burning_cells) * CELL_AREA_KM2

    def record_snapshot(self) -> None:
        """Append current step metrics to simulation history."""
        self.history.append(
            {
                "step": self.step,
                "elapsed_minutes": self.elapsed_minutes,
                "burning_cells": self.burning_cells,
                "burned_cells": self.burned_cells,
                "suppressed_cells": self.suppressed_cells,
                "unburned_cells": self.unburned_cells,
                "burned_area_km2": round(self.burned_area_km2, 4),
                "affected_area_km2": round(self.affected_area_km2, 4),
            }
        )


def compute_spread_probability(
    fuel_target: float,
    weather: WeatherConfig,
    unit_dr: float,
    unit_dc: float,
    dist_factor: float,
    slope_rise_over_run: float = 0.0,
    base_prob: float = 0.16,
) -> float:
    """Compute 10-minute ignition probability from a burning cell to a neighbour.

    Explicit physics-inspired approximation (NOT calibrated real-world spread rate):
    - fuel factor: linear in target cell fuel availability [0, 1]
    - temperature factor: clipped linear response around 5..40 C
    - humidity factor: higher RH reduces spread probability
    - wind factor: exponential boost aligned with wind direction
    - slope factor: uphill spread accelerates, downhill slows
    - dist factor: 1.0 cardinal, 1/sqrt(2) diagonal
    """
    if fuel_target <= 0.0:
        return 0.0

    f_fuel = min(max(fuel_target, 0.0), 1.0)
    f_temp = min(max((weather.temperature_c - 5.0) / 35.0, 0.2), 1.5)
    f_hum = min(max(1.0 - 0.8 * (weather.relative_humidity_pct / 100.0), 0.15), 1.0)

    w_dr, w_dc = _wind_vector(weather.wind_direction_deg)
    cos_theta = unit_dr * w_dr + unit_dc * w_dc
    f_wind = min(max(math.exp(0.06 * weather.wind_speed_kmh * cos_theta), 0.25), 3.2)

    clamped_slope = min(max(slope_rise_over_run, -0.5), 0.5)
    f_slope = min(max(math.exp(2.5 * clamped_slope), 0.5), 2.5)

    prob = base_prob * f_fuel * f_temp * f_hum * f_wind * f_slope * dist_factor
    return min(max(prob, 0.0), 0.95)


def ignite_cell(
    state: SimulationState,
    row: int,
    col: int,
    initial_intensity: float = 0.85,
) -> bool:
    """Ignite a single burnable cell. Returns True if newly ignited."""
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        raise ValueError(f"Ignition cell ({row}, {col}) is outside {GRID_SIZE}x{GRID_SIZE} grid.")
    if state.fuel_load[row, col] <= 0.0 or state.grid[row, col] == CELL_NON_BURNABLE:
        return False
    if state.grid[row, col] != CELL_UNBURNED:
        return False

    state.grid[row, col] = CELL_BURNING
    state.intensity[row, col] = float(np.clip(initial_intensity * state.fuel_load[row, col], 0.1, 1.0))
    # Burn duration: 2 to 4 steps (20 to 40 minutes) proportional to local fuel load
    state.burn_steps_left[row, col] = int(max(2, round(2 + 2 * state.fuel_load[row, col])))
    return True


def suppress_cell(state: SimulationState, row: int, col: int, strength: float = 1.0) -> bool:
    """Apply suppression to a burning cell. Returns True if extinguished."""
    if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
        raise ValueError(f"Cell ({row}, {col}) is outside {GRID_SIZE}x{GRID_SIZE} grid.")
    if state.grid[row, col] != CELL_BURNING:
        return False
    new_intensity = float(state.intensity[row, col]) - max(0.0, strength)
    if new_intensity <= 0.05:
        state.grid[row, col] = CELL_SUPPRESSED
        state.intensity[row, col] = 0.0
        state.burn_steps_left[row, col] = 0
        return True
    state.intensity[row, col] = new_intensity
    return False


def step_simulation(state: SimulationState) -> dict:
    """Advance the simulation by one 10-minute step."""
    burning_coords = np.argwhere(state.grid == CELL_BURNING)
    new_ignitions: Dict[Tuple[int, int], float] = {}

    for r_arr, c_arr in burning_coords:
        r, c = int(r_arr), int(c_arr)
        elev_src = float(state.elevation_m[r, c])

        for dr, dc, dist_factor, unit_dr, unit_dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                continue
            if state.grid[nr, nc] != CELL_UNBURNED:
                continue
            fuel_t = float(state.fuel_load[nr, nc])
            if fuel_t <= 0.0:
                continue

            dist_m = CELL_SIZE_METERS / dist_factor
            slope = (float(state.elevation_m[nr, nc]) - elev_src) / dist_m
            prob = compute_spread_probability(
                fuel_target=fuel_t,
                weather=state.weather,
                unit_dr=unit_dr,
                unit_dc=unit_dc,
                dist_factor=dist_factor,
                slope_rise_over_run=slope,
            )

            if state._rng.random() < prob:
                approx_intensity = float(np.clip(0.55 * fuel_t + 0.45 * prob, 0.15, 1.0))
                prev = new_ignitions.get((nr, nc), 0.0)
                if approx_intensity > prev:
                    new_ignitions[(nr, nc)] = approx_intensity

    # Advance existing burning cells
    for r_arr, c_arr in burning_coords:
        r, c = int(r_arr), int(c_arr)
        state.burn_steps_left[r, c] -= 1
        if state.burn_steps_left[r, c] <= 0:
            state.grid[r, c] = CELL_BURNED
            state.intensity[r, c] = 0.0
        else:
            state.intensity[r, c] = float(max(0.1, state.intensity[r, c] * 0.85))

    # Apply new ignitions simultaneously
    for (nr, nc), inten in new_ignitions.items():
        ignite_cell(state, nr, nc, initial_intensity=inten)

    state.step += 1
    state.record_snapshot()
    return state.history[-1]


def run_simulation(state: SimulationState, steps: int) -> SimulationState:
    """Run ``steps`` consecutive 10-minute intervals, stopping early if fire burns out."""
    if steps < 0:
        raise ValueError("steps must be >= 0")
    for _ in range(steps):
        if state.burning_cells == 0:
            break
        step_simulation(state)
    return state


def create_empty_simulation(seed: int = 42) -> SimulationState:
    """Create a clean 64x64 unburned simulation state."""
    state = SimulationState(seed=seed, is_test_scenario=True, scenario_name="Empty")
    state.record_snapshot()
    return state


def create_scenario_simulation(
    preset_name: str = "Calm Dry Forest (Test Scenario)",
    seed: int = 42,
    weather_override: Optional[WeatherConfig] = None,
    ignition_override: Optional[List[Tuple[int, int]]] = None,
) -> SimulationState:
    """Create a seeded 64x64 simulation from a clearly labelled test scenario."""
    if preset_name not in SCENARIO_PRESETS:
        raise ValueError(f"Unknown scenario preset: {preset_name!r}")
    preset = SCENARIO_PRESETS[preset_name]
    weather = weather_override if weather_override is not None else preset.weather
    fuel = build_fuel_grid(preset.fuel_pattern, seed=seed)
    elev = build_elevation_grid(preset.elevation_pattern)
    state = SimulationState(
        fuel_load=fuel,
        elevation_m=elev,
        weather=weather,
        seed=seed,
        scenario_name=preset.name,
        is_test_scenario=True,
    )
    points = ignition_override if ignition_override is not None else preset.ignition_points
    for r, c in points:
        ignite_cell(state, r, c)
    state.record_snapshot()
    return state
