"""Phase 4: numerical convergence, solver independence, determinism, scaling."""
import dataclasses
import math

import numpy as np
import pytest

from trebsim import MachineConfig, ProjectileConfig, SimulationConfig, SolverConfig, simulate

from helpers import cfg


def _range(solver=None, **mk):
    return simulate(cfg(machine=MachineConfig(**mk), solver=solver)).metrics["range_from_pivot"]


def test_tolerance_convergence():
    ref = _range(SolverConfig(rtol=1e-13, atol=1e-15))
    errs = [abs(_range(SolverConfig(rtol=r, atol=r * 1e-2)) - ref) / ref for r in (1e-5, 1e-7, 1e-9, 1e-11)]
    assert errs[-1] < 1e-9
    assert errs[2] < 1e-7
    # monotone (allowing for round-off once errors reach ~1e-12)
    for a, b in zip(errs, errs[1:]):
        assert b < a or b < 1e-12


@pytest.mark.parametrize("method", ["RK45", "Radau", "LSODA"])
def test_solver_independence(method, default_result):
    r = _range(SolverConfig(method=method, rtol=1e-10, atol=1e-12))
    assert r == pytest.approx(default_result.metrics["range_from_pivot"], rel=1e-6)


def test_deterministic_bitwise():
    a, b = simulate(), simulate()
    for pa, pb in zip(a.phases, b.phases):
        assert np.array_equal(pa.q, pb.q) and np.array_equal(pa.qd, pb.qd)
    assert a.metrics == b.metrics


def test_json_round_trip_reproduces_result(default_result):
    c = SimulationConfig()
    c2 = SimulationConfig.from_json(c.to_json())
    assert c2 == c
    assert simulate(c2).metrics == default_result.metrics


def test_geometric_similarity_scaling(default_result):
    """Frictionless, vacuum: scaling lengths by s, masses by s^3, inertias by s^5
    scales range by s and time/speeds by sqrt(s) (Froude similarity)."""
    s = 3.0
    m = MachineConfig()
    big = dataclasses.replace(
        m, pivot_height=m.pivot_height * s, arm_long=m.arm_long * s, arm_short=m.arm_short * s,
        arm_com=m.arm_com * s, cw_hinge_to_com=m.cw_hinge_to_com * s, sling_length=m.sling_length * s,
        trough_height=m.trough_height * s, arm_mass=m.arm_mass * s**3, cw_mass=m.cw_mass * s**3,
        arm_inertia_com=m.arm_inertia_com * s**5, cw_inertia_com=m.cw_inertia_com * s**5,
        provenance={})
    p = ProjectileConfig(mass=ProjectileConfig().mass * s**3)
    r = simulate(cfg(machine=big, projectile=p))
    d = default_result.metrics
    assert r.metrics["range_from_pivot"] == pytest.approx(s * d["range_from_pivot"], rel=1e-8)
    assert r.metrics["release_time"] == pytest.approx(math.sqrt(s) * d["release_time"], rel=1e-8)
    assert r.metrics["release_speed"] == pytest.approx(math.sqrt(s) * d["release_speed"], rel=1e-8)
    assert r.metrics["efficiency_vs_available"] == pytest.approx(d["efficiency_vs_available"], rel=1e-8)


def test_uniform_mass_scaling_invariance(default_result):
    k = 7.0
    m = MachineConfig()
    heavy = dataclasses.replace(m, arm_mass=m.arm_mass * k, cw_mass=m.cw_mass * k,
                                arm_inertia_com=m.arm_inertia_com * k,
                                cw_inertia_com=m.cw_inertia_com * k, provenance={})
    r = simulate(cfg(machine=heavy, projectile=ProjectileConfig(mass=0.02 * k)))
    assert r.metrics["range_from_pivot"] == pytest.approx(default_result.metrics["range_from_pivot"], rel=1e-8)


def test_release_criteria_hit_target():
    r = simulate()
    assert r.release["angle_deg"] == pytest.approx(45.0, abs=1e-8)
    r2 = simulate(cfg(machine=MachineConfig(release_mode="sling_arm_angle", release_angle_deg=40.0)))
    assert r2.release["sling_arm_angle_deg"] == pytest.approx(40.0, abs=1e-8)


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError):
        simulate(cfg(machine=MachineConfig(sling_length=0.01)))
    with pytest.raises(ValueError):
        simulate(cfg(machine=MachineConfig(machine_type="floating_arm")))


def test_provenance_defaults_and_override():
    m = MachineConfig(cw_mass=3.1, provenance={"cw_mass": "measured"})
    assert m.provenance["cw_mass"] == "measured"
    assert m.provenance["arm_long"] == "default"
