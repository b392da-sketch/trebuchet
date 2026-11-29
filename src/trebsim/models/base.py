"""Common interface for trebuchet models.

Each trebuchet type has its *own* kinematics and therefore its own equations
of motion (spec section 2); only the numerical machinery is shared.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from ..config import MachineConfig, SimulationConfig
from ..symbolic import CompiledSystem


class TrebuchetModel(ABC):
    """Contract between a machine model and the shared engine.

    The engine knows nothing about a particular machine type. It only uses:

    * the compiled symbolic system (bodies, points, mass matrix, bias terms);
    * the body named ``projectile_point`` (a point mass, inertia 0) and the
      point named ``sling_attachment_point`` (where the sling joins the machine);
    * the methods below, which each model implements for its own geometry.

    In particular the engine never assumes a counterweight, a fixed pivot, or
    any ordering of the generalised coordinates. ``validate_contract`` checks
    the names at construction time.
    """

    #: human-readable name
    name: str = "abstract"
    #: generalised coordinate names, in state order (model-defined)
    coords: tuple[str, ...] = ()
    #: body that is released (must be a point mass)
    projectile_point: str = "projectile"
    #: point on the machine where the sling is attached
    sling_attachment_point: str = "tip"
    #: extra named points/bodies whose trajectories are recorded in the timeline
    tracked_points: tuple[str, ...] = ()

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.p = self.param_vector(cfg)
        self.validate_contract()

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

    def validate_contract(self) -> None:
        s = self.system
        if list(self.coords) != s.coord_names:
            raise TypeError(f"{type(self).__name__}.coords {self.coords} != compiled {s.coord_names}")
        if self.projectile_point not in s.body_names:
            raise TypeError(f"{type(self).__name__}: projectile body {self.projectile_point!r} missing")
        if float(s.body_inertia[self.projectile_point](self.p)) != 0.0:
            raise TypeError(f"{type(self).__name__}: projectile must be a point mass")
        for pt in (self.sling_attachment_point, *self.tracked_points):
            if pt not in s.point_pos:
                raise TypeError(f"{type(self).__name__}: point {pt!r} is not defined")

    # -- machine-specific geometry (each model supplies its own) -------------
    @abstractmethod
    def initial_q(self) -> np.ndarray:
        """Initial coordinates with the pouch resting on the trough."""

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.initial_q(), np.zeros(self.n)

    @abstractmethod
    def sling_length(self) -> float:
        """Distance from the sling attachment point to the projectile (m)."""

    @abstractmethod
    def trough_height(self) -> float:
        """Height of the surface the pouch rests on at t = 0 (m)."""

    @abstractmethod
    def sling_arm_angle(self, q) -> float:
        """Sling direction relative to the throwing arm (rad, continuous)."""

    @abstractmethod
    def support_point(self, q) -> np.ndarray:
        """Where the machine's main support acts (used as the reference point
        for angular momentum). Fixed for fixed-frame models; a moving-base
        model returns its current position."""

    @abstractmethod
    def available_energy(self) -> tuple[float, str]:
        """(E_avail in J, one-line description of how it was bounded).

        Upper bound on the energy the machine's energy source can deliver;
        the denominator of the efficiency metrics."""

    def energy_reference(self) -> dict[str, float]:
        """Optional model-specific quantities added to the energy report."""
        return {}

    @abstractmethod
    def dissipative_forces(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Generalised friction forces Q(q, qd); Q . qd <= 0 always."""

    @property
    def assumptions(self) -> list[str]:
        """Model-specific assumptions for the report."""
        return []

    # -- generic helpers (derived from the compiled system) -------------------
    def _initial_sling_angle(self, tip_y: float) -> float:
        h, L = self.trough_height(), self.sling_length()
        tol = 1e-12 * max(L, abs(tip_y), 1.0)  # round-off: tip exactly on the trough
        if abs(tip_y - h) < tol:
            tip_y = h
        s = (h - tip_y) / L
        if not -1.0 <= s <= 1.0:
            raise ValueError(
                "Sling cannot reach the trough from the initial arm position "
                f"(tip height {tip_y:.4f} m, sling {L:.4f} m)."
            )
        if tip_y < h:
            raise ValueError("Initial arm tip is below the trough surface.")
        # projectile lies forward of the tip (under the machine)
        return math.asin(s)

    def mass_matrix(self, q):
        return np.asarray(self.system.mass_matrix(q, self.p), dtype=float)

    def bias(self, q, qd):
        return np.asarray(self.system.bias(q, qd, self.p), dtype=float).ravel()

    def point(self, name, q):
        return np.asarray(self.system.point_pos[name](q, self.p), dtype=float)

    def point_jac(self, name, q):
        return np.asarray(self.system.point_jac[name](q, self.p), dtype=float)

    def point_jdot_qd(self, name, q, qd):
        return np.asarray(self.system.point_jdot_qd[name](q, qd, self.p), dtype=float).ravel()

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
        return {b: float(f(self.p)) for b, f in self.system.body_mass.items()}

    @property
    def body_inertias(self) -> dict[str, float]:
        return {b: float(f(self.p)) for b, f in self.system.body_inertia.items()}

    @property
    def projectile_mass(self) -> float:
        return self.body_masses[self.projectile_point]

    def body_omega(self, name, q, qd) -> float:
        return float(self.system.body_omega[name](q, qd, self.p))

    def angular_momentum(self, q, qd, ref=None) -> float:
        """Total angular momentum (z) about ``ref`` (default: support point)."""
        ref = self.support_point(q) if ref is None else np.asarray(ref, float)
        masses, inertias = self.body_masses, self.body_inertias
        Lz = 0.0
        for b in self.system.body_names:
            r = self.point(b, q) - ref
            v = self.point_vel(b, q, qd)
            Lz += masses[b] * (r[0] * v[1] - r[1] * v[0]) + inertias[b] * self.body_omega(b, q, qd)
        return float(Lz)

    @staticmethod
    def coulomb(rate: float, torque: float, eps: float) -> float:
        """Regularised Coulomb friction: -torque * tanh(rate / eps)."""
        if torque == 0.0:
            return 0.0
        return -torque * math.tanh(rate / eps)


_REGISTRY: dict[str, type[TrebuchetModel]] = {}


def register(machine_type: str):
    def deco(cls):
        _REGISTRY[machine_type] = cls
        cls.machine_type = machine_type
        return cls

    return deco


def unregister(machine_type: str) -> None:
    """Remove a model from the registry (used by tests that register mock models)."""
    _REGISTRY.pop(machine_type, None)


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
