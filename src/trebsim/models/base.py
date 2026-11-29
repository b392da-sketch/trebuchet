"""Common interface for trebuchet models.

Each trebuchet type has its *own* kinematics and therefore its own equations
of motion (spec section 2); only the numerical machinery is shared.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import cached_property

import numpy as np

from ..config import MachineConfig, SimulationConfig
from ..symbolic import CompiledSystem


class TrebuchetModel(ABC):
    #: human-readable name
    name: str = "abstract"
    #: generalised coordinate names, in state order
    coords: tuple[str, ...] = ()
    #: index of the arm angle and of the absolute sling angle in q
    arm_index: int = 0
    sling_index: int = 1

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.p = self.param_vector(cfg)

    # -- symbolic system ---------------------------------------------------
    @classmethod
    @abstractmethod
    def compiled(cls) -> CompiledSystem:
        """Return the (cached) compiled symbolic system."""

    @property
    def system(self) -> CompiledSystem:
        return self.compiled()

    @property
    def n(self) -> int:
        return len(self.coords)

    @abstractmethod
    def param_vector(self, cfg: SimulationConfig) -> np.ndarray:
        ...

    # -- initial conditions --------------------------------------------------
    @abstractmethod
    def initial_q(self) -> np.ndarray:
        """Initial coordinates with the pouch resting on the trough."""

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.initial_q(), np.zeros(self.n)

    def _initial_sling_angle(self, tip_y: float) -> float:
        m = self.cfg.machine
        s = (m.trough_height - tip_y) / m.sling_length
        if not -1.0 <= s <= 1.0:
            raise ValueError(
                "Sling cannot reach the trough from the initial arm position "
                f"(tip height {tip_y:.4f} m, sling {m.sling_length:.4f} m)."
            )
        if tip_y < m.trough_height:
            raise ValueError("Initial arm tip is below the trough surface.")
        # projectile lies forward of the tip (under the machine)
        return math.asin(s)

    # -- non-conservative generalised forces ----------------------------------
    @abstractmethod
    def dissipative_forces(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Generalised friction forces Q(q, qd); Q . qd <= 0 always."""

    # -- helpers -------------------------------------------------------------------
    def mass_matrix(self, q):
        return np.asarray(self.system.mass_matrix(q, self.p), dtype=float)

    def bias(self, q, qd):
        return np.asarray(self.system.bias(q, qd, self.p), dtype=float).ravel()

    def point(self, name, q):
        return np.asarray(self.system.point_pos[name](q, self.p), dtype=float)

    def point_jac(self, name, q):
        return np.asarray(self.system.point_jac[name](q, self.p), dtype=float)

    def point_vel(self, name, q, qd):
        return self.system.point_vel(name, q, qd, self.p)

    def point_acc(self, name, q, qd, qdd):
        return self.system.point_acc(name, q, qd, qdd, self.p)

    def kinetic(self, q, qd):
        return self.system.total_kinetic(q, qd, self.p)

    def potential(self, q):
        return self.system.total_potential(q, self.p)

    def energy_parts(self, q, qd) -> dict[str, float]:
        s = self.system
        out = {}
        for b in s.body_names:
            out[f"T_{b}"] = float(s.kinetic[b](q, qd, self.p))
            out[f"V_{b}"] = float(s.potential[b](q, self.p))
        return out

    @property
    def body_masses(self) -> dict[str, float]:
        raise NotImplementedError

    def sling_arm_angle(self, q) -> float:
        """Sling direction relative to the arm direction (rad, unwrapped)."""
        return float(q[self.sling_index] - q[self.arm_index])

    @staticmethod
    def coulomb(rate: float, torque: float, eps: float) -> float:
        """Regularised Coulomb friction: -torque * tanh(rate / eps)."""
        if torque == 0.0:
            return 0.0
        return -torque * math.tanh(rate / eps)

    # max potential energy the counterweight could release (for efficiencies)
    @abstractmethod
    def counterweight_max_drop(self) -> float:
        """Upper bound on counterweight CoM height loss (m)."""


_REGISTRY: dict[str, type[TrebuchetModel]] = {}


def register(machine_type: str):
    def deco(cls):
        _REGISTRY[machine_type] = cls
        cls.machine_type = machine_type
        return cls

    return deco


def make_model(cfg: SimulationConfig) -> TrebuchetModel:
    try:
        cls = _REGISTRY[cfg.machine.machine_type]
    except KeyError:
        raise ValueError(
            f"Unknown machine_type {cfg.machine.machine_type!r}; "
            f"available: {sorted(_REGISTRY)}"
        ) from None
    return cls(cfg)


def available_models() -> list[str]:
    return sorted(_REGISTRY)
