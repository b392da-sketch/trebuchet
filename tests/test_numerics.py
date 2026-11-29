"""Phase 4: numerical convergence, solver independence, determinism, scaling."""
import dataclasses
import math

import numpy as np
import pytest

from trebsim import MachineConfig, ProjectileConfig, SimulationConfig, SolverConfig, simulate

from helpers import cfg


def _range(solver=None, **mk):
    return simulate(cfg(machine=MachineConfig(**mk), solver=solver)).metrics["range_from_origin"]


RTOLS = [10.0**-e for e in range(4, 12)]


@pytest.fixture(scope="module")
def reference_range():
    return _range(SolverConfig(rtol=1e-13, atol=1e-15))


@pytest.mark.parametrize("rtol", RTOLS)
def test_tolerance_convergence(rtol, reference_range):
    """Range error stays within 100 x rtol over the whole tolerance sweep.

    Convergence is not monotone (errors plateau near 4e-8 between rtol 1e-6
    and 1e-8; see docs/validation.md), so no monotonicity is asserted."""
    err = abs(_range(SolverConfig(rtol=rtol, atol=rtol * 1e-2)) - reference_range) / reference_range
    assert err < 100 * rtol


@pytest.mark.parametrize("rtol", RTOLS)
def test_per_run_error_estimate_is_reliable(rtol, reference_range):
    """The per-run convergence check estimates the actual error to within a
    factor of 2 for the default machine across the tolerance sweep."""
    r = simulate(cfg(solver=SolverConfig(rtol=rtol, atol=rtol * 1e-2)), check_convergence=True)
    est = r.diagnostics["convergence"]["rel_diff"]["range_from_origin"]
    act = abs(r.metrics["range_from_origin"] - reference_range) / reference_range
    assert 0.5 * act <= est <= 2 * act + 1e-12


@pytest.mark.parametrize("method", ["RK45", "Radau", "LSODA"])
def test_solver_independence(method, default_result):
    r = _range(SolverConfig(method=method, rtol=1e-10, atol=1e-12))
    assert r == pytest.approx(default_result.metrics["range_from_origin"], rel=1e-6)


def assert_identical(a, b, path="result"):
    """Recursive exact equality over dataclasses, dicts, sequences and arrays."""
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            assert_identical(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), f"{path}: keys differ"
        for k in a:
            assert_identical(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype, path
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), path
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_identical(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("machine", [MachineConfig(), MachineConfig(
    machine_type="fixed_counterweight", pivot_coulomb=0.03, trough_friction_coeff=0.3)])
def test_deterministic_bitwise(machine):
    """Two runs with identical inputs give identical results in every field
    (phases, timestamps, extras, events, release, flight, diagnostics, ...)."""
    c = cfg(machine=machine)
    assert_identical(simulate(c, check_convergence=True), simulate(c, check_convergence=True))


def test_identity_check_detects_differences():
    a = simulate()
    b = simulate()
    b.phases[0].t[-1] += 1e-15
    with pytest.raises(AssertionError):
        assert_identical(a, b)
    b = simulate()
    b.phases.append(b.phases[-1])
    with pytest.raises(AssertionError):
        assert_identical(a, b)


def test_json_round_trip_reproduces_result(default_result):
    c = SimulationConfig()
    c2 = SimulationConfig.from_json(c.to_json())
    assert c2 == c
    assert_identical(simulate(c2), default_result)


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
    assert r.metrics["range_from_origin"] == pytest.approx(s * d["range_from_origin"], rel=1e-8)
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
    assert r.metrics["range_from_origin"] == pytest.approx(default_result.metrics["range_from_origin"], rel=1e-8)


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


def test_confidence_reflects_evidence():
    from trebsim.report import confidence

    c = confidence(simulate())
    assert c["numerical"] == "diagnostics passed, error not estimated"
    assert c["physical"] == "unvalidated"
    c = confidence(simulate(check_convergence=True))
    assert c["numerical"] == "error estimated" and c["physical"] == "unvalidated"
    c = confidence(simulate(cfg(solver=SolverConfig(rtol=1e-4, atol=1e-6))))
    assert c["numerical"] == "failed checks"
