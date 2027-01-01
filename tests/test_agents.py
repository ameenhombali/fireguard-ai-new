"""Unit tests for autonomous firefighting agents and coordination."""

import pytest

from modules.agents import (
    FirefightingAgent,
    assign_targets_baseline,
    assign_targets_coordinated,
    create_default_fleet,
    execute_agent_actions,
    move_agent_toward,
)
from modules.fire_simulation import (
    CELL_SUPPRESSED,
    GRID_SIZE,
    create_empty_simulation,
    ignite_cell,
)


def test_default_fleet_within_bounds() -> None:
    fleet = create_default_fleet()
    assert len(fleet) == 4
    for agent in fleet:
        row, col = agent.position
        assert 0 <= row < GRID_SIZE
        assert 0 <= col < GRID_SIZE
        assert agent.remaining_resources == agent.max_resources


def test_agent_out_of_bounds_raises() -> None:
    with pytest.raises(ValueError):
        FirefightingAgent(agent_id="BAD", position=(GRID_SIZE, 0))


def test_movement_respects_speed_and_bounds() -> None:
    agent = FirefightingAgent(agent_id="A1", position=(0, 0), max_speed_cells_per_step=2)
    dist = move_agent_toward(agent, (10, 10))
    assert agent.position == (2, 2)
    assert dist > 0.0
    assert len(agent.path_history) == 3


def test_coordinated_assignment_avoids_duplicate_targets() -> None:
    state = create_empty_simulation(seed=1)
    fires = [(20, 20), (20, 30), (30, 20), (30, 30)]
    for r, c in fires:
        ignite_cell(state, r, c)

    fleet = create_default_fleet()
    assignments = assign_targets_coordinated(fleet, state)
    assigned_targets = list(assignments.values())
    assert len(set(assigned_targets)) == len(fleet)


def test_baseline_allows_duplicate_targets_when_single_fire() -> None:
    state = create_empty_simulation(seed=1)
    ignite_cell(state, 32, 32)
    fleet = create_default_fleet()
    assignments = assign_targets_baseline(fleet, state)
    assert all(t == (32, 32) for t in assignments.values())


def test_agent_suppresses_fire_and_consumes_water() -> None:
    state = create_empty_simulation(seed=1)
    ignite_cell(state, 10, 10)
    agent = FirefightingAgent(agent_id="A1", position=(10, 11), suppression_capacity=1.0)
    agent.target = (10, 10)
    logs = execute_agent_actions([agent], state)
    assert len(logs) == 1
    assert state.grid[10, 10] == CELL_SUPPRESSED
    assert agent.remaining_resources < agent.max_resources
    assert agent.cells_suppressed == 1
