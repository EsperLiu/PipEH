"""Cited reduced-order water-pipe vibration and energy-harvesting models.

The package keeps the pipe-flow simulator and harvester models separate.  The
harvester module is imported eagerly because it is useful by itself on stored
two-axis traces; the computationally heavier pipe modules are loaded lazily
when their public API is requested.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .energy_harvesting import (
    ElectromagneticHarvesterProperties,
    EnergyHarvestingResult,
    MechanicalUpperBoundProperties,
    simulate_electromagnetic_harvester,
    simulate_mechanical_upper_bound,
)
from .inputs import (
    MechanicalProperties,
    NumericalControls,
    PipeProperties,
    SimulationCase,
    WaterProperties,
)


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DatasetPlan": (".dataset", "DatasetPlan"),
    "DatasetResult": (".dataset", "DatasetResult"),
    "Scenario": (".dataset", "Scenario"),
    "generate_dataset": (".dataset", "generate_dataset"),
    "load_dataset_plan": (".dataset", "load_dataset_plan"),
    "FlowState": (".hydraulics", "FlowState"),
    "PressureModelApplicabilityError": (
        ".hydraulics", "PressureModelApplicabilityError",
    ),
    "flow_state": (".hydraulics", "flow_state"),
    "SimulationResult": (".simulation", "SimulationResult"),
    "simulate_case": (".simulation", "simulate_case"),
}


def __getattr__(name: str) -> Any:
    """Load an infrequently used public simulator symbol on first access."""
    try:
        module_name, symbol_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), symbol_name)
    globals()[name] = value
    return value


__all__ = [
    "DatasetPlan",
    "DatasetResult",
    "ElectromagneticHarvesterProperties",
    "EnergyHarvestingResult",
    "FlowState",
    "MechanicalProperties",
    "MechanicalUpperBoundProperties",
    "NumericalControls",
    "PipeProperties",
    "PressureModelApplicabilityError",
    "Scenario",
    "SimulationCase",
    "SimulationResult",
    "WaterProperties",
    "generate_dataset",
    "flow_state",
    "load_dataset_plan",
    "simulate_electromagnetic_harvester",
    "simulate_case",
    "simulate_mechanical_upper_bound",
]

__version__ = "0.4.0"
