"""Configuration objects (SI units throughout) with JSON round-tripping.

Every parameter carries a *provenance* tag so reports can separate measured
inputs from estimates and arbitrary defaults (spec section 14):

* ``"measured"``  - supplied by the user from a measurement
* ``"estimated"`` - derived/estimated (e.g. inertia from an assumed shape)
* ``"default"``   - an arbitrary default assumption shipped with the code

All shipped values are ``"default"``. The default machine is a small,
low-energy tabletop model (about 10 J of counterweight energy) with a soft
20 g projectile; it is an educational example, not a build recommendation.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any

PROVENANCE_VALUES = ("measured", "estimated", "default")


def _default_provenance(cls) -> dict[str, str]:
    return {f.name: "default" for f in fields(cls) if f.name != "provenance"}


@dataclass
class MachineConfig:
    """Geometry, inertia and losses of a counterweight trebuchet.

    Frame of reference: x forward (direction of throw), y up, origin on the
    ground directly below the main pivot. Angles are absolute, measured
    counter-clockwise from +x; the arm angle ``theta`` is the direction from
    the pivot to the sling end of the arm.
    """

    machine_type: str = "hinged_counterweight"  # or "fixed_counterweight"
    pivot_height: float = 0.60  # m, H
    arm_long: float = 0.75  # m, pivot -> sling attachment, L1
    arm_short: float = 0.25  # m, pivot -> counterweight hinge, L2
    arm_mass: float = 0.40  # kg
    arm_com: float = 0.25  # m from pivot, + toward sling end (uniform beam: (L1-L2)/2)
    arm_inertia_com: float = 0.4 * 1.0**2 / 12  # kg m^2 about arm CoM (uniform beam)
    cw_mass: float = 2.0  # kg
    cw_hinge_to_com: float = 0.10  # m, hinge -> counterweight CoM, Lc
    cw_inertia_com: float = 2.0 * (0.1**2 + 0.1**2) / 12  # kg m^2 (0.1 m cube-ish)
    sling_length: float = 0.70  # m, arm tip -> projectile centre
    trough_height: float = 0.0  # m, height of the surface the pouch slides on
    initial_arm_angle_deg: float = -130.0  # deg; tip down and behind the pivot
    initial_cw_angle_deg: float = 0.0  # deg from vertical (0 = hanging straight down)
    # mechanical losses (all zero = ideal, conservative machine)
    pivot_viscous: float = 0.0  # N m s/rad
    pivot_coulomb: float = 0.0  # N m (constant-magnitude friction torque)
    hinge_viscous: float = 0.0  # N m s/rad
    hinge_coulomb: float = 0.0  # N m
    trough_friction_coeff: float = 0.0  # Coulomb mu between pouch and trough
    coulomb_regularisation: float = 1e-3  # rad/s (or m/s): tanh smoothing scale
    # release
    release_mode: str = "velocity_angle"  # or "sling_arm_angle"
    release_angle_deg: float = 45.0
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        prov = _default_provenance(type(self))
        prov.update(self.provenance or {})
        self.provenance = prov


@dataclass
class ProjectileConfig:
    name: str = "foam ball"
    mass: float = 0.020  # kg
    diameter: float = 0.065  # m
    drag_coefficient: float = 0.47  # smooth sphere, subcritical Re (approximation)
    rigid: bool = True
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        prov = _default_provenance(type(self))
        prov.update(self.provenance or {})
        self.provenance = prov

    @property
    def area(self) -> float:
        return math.pi * self.diameter**2 / 4


@dataclass
class EnvironmentConfig:
    gravity: float = 9.80665  # m/s^2 (standard gravity)
    atmosphere: str = "vacuum"  # "vacuum" | "constant_density"
    air_density: float = 1.225  # kg/m^3 (ISA sea level), used if not vacuum
    wind_x: float = 0.0  # m/s, + = tailwind
    wind_y: float = 0.0
    landing_height: float = 0.0  # m
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        prov = _default_provenance(type(self))
        prov.update(self.provenance or {})
        self.provenance = prov


@dataclass
class SolverConfig:
    method: str = "DOP853"  # any scipy.integrate.solve_ivp method
    rtol: float = 1e-10
    atol: float = 1e-12
    max_step: float = math.inf
    t_max_machine: float = 5.0  # s, give up if no release by then
    t_max_flight: float = 120.0  # s
    baumgarte_alpha: float = 0.0  # 1/s; 0 disables constraint stabilisation
    output_dt: float = 1e-3  # s, sampling of the dense timeline


@dataclass
class SimulationConfig:
    machine: MachineConfig = field(default_factory=MachineConfig)
    projectile: ProjectileConfig = field(default_factory=ProjectileConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    # --- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = "trebsim.SimulationConfig/1"
        # JSON has no infinity; store as string
        if math.isinf(d["solver"]["max_step"]):
            d["solver"]["max_step"] = "inf"
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), indent=2, **kw)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SimulationConfig":
        d = dict(d)
        d.pop("schema", None)
        solver = dict(d.get("solver", {}))
        if solver.get("max_step") == "inf":
            solver["max_step"] = math.inf
        return cls(
            machine=MachineConfig(**d.get("machine", {})),
            projectile=ProjectileConfig(**d.get("projectile", {})),
            environment=EnvironmentConfig(**d.get("environment", {})),
            solver=SolverConfig(**solver),
        )

    @classmethod
    def from_json(cls, s: str) -> "SimulationConfig":
        return cls.from_dict(json.loads(s))
