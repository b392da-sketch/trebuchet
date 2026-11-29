"""trebsim - scientific trebuchet dynamics engine (no GUI).

Educational, low-energy virtual laboratory. Simulation results are
model predictions and never certify a real machine as safe.
"""
from .config import (EnvironmentConfig, MachineConfig, ProjectileConfig, SimulationConfig,
                     SolverConfig)
from .engine import SimulationResult, Simulator, simulate
from .models import available_models, make_model

__version__ = "0.1.0"
__all__ = ["EnvironmentConfig", "MachineConfig", "ProjectileConfig", "SimulationConfig",
           "SolverConfig", "SimulationResult", "Simulator", "simulate", "available_models",
           "make_model"]
