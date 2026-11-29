"""Phase 4: conservation laws and Newtonian consistency of full throws."""
import math

import numpy as np
import pytest

from trebsim import EnvironmentConfig, MachineConfig, Simulator, simulate

from helpers import TIGHT, cfg

LOSSY = dict(pivot_viscous=0.02, pivot_coulomb=0.03, hinge_viscous=0.01, hinge_coulomb=0.02,
             trough_friction_coeff=0.3)


@pytest.mark.parametrize("mtype", ["hinged_counterweight", "fixed_counterweight"])
def test_energy_conserved_without_losses(mtype):
    r = simulate(cfg(machine=MachineConfig(machine_type=mtype)))
    assert r.outcome == "released"
    assert r.diagnostics["max_energy_residual_rel"] < 1e-8
    for ph in r.phases:
        assert np.all(ph.W == 0.0)


@pytest.mark.parametrize("mtype", ["hinged_counterweight", "fixed_counterweight"])
def test_energy_balance_closes_with_losses(mtype):
    r = simulate(cfg(machine=MachineConfig(machine_type=mtype, **LOSSY)))
    assert r.outcome == "released"
    assert r.diagnostics["max_energy_residual_rel"] < 1e-8
    W = np.concatenate([ph.W for ph in r.phases])
    assert W[-1] > 0
    assert np.all(np.diff(W) >= -1e-12)  # dissipation never returns energy


def test_losses_reduce_range(default_result):
    lossy = simulate(cfg(machine=MachineConfig(**LOSSY)))
    assert lossy.metrics["range_from_origin"] < default_result.metrics["range_from_origin"]


def test_angular_momentum_conserved_without_gravity():
    """With g = 0 the only external force (pivot reaction) has no moment
    about the pivot, so total angular momentum about it is conserved."""
    sim = Simulator(cfg(environment=EnvironmentConfig(gravity=0.0), solver=TIGHT))
    q0 = np.array([-2.0, 0.3, 0.1])
    qd0 = np.array([-5.0, 3.0, 8.0])
    sol = sim.integrate_free(q0, qd0, (0, 2.0), t_eval=np.linspace(0, 2, 201))
    n = sim.n
    L = [sim.model.angular_momentum(y[:n], y[n:2 * n]) for y in sol.y.T]
    assert np.max(np.abs(np.array(L) - L[0])) < 1e-9 * abs(L[0])


def test_pivot_reaction_equals_rate_of_change_of_momentum(default_result):
    """Newton's second law for the whole moving system, checked with an
    independent finite-difference of total linear momentum."""
    r = default_result
    sim = Simulator(cfg())
    m = sim.model
    ph = r.phases[1]  # free swing: only gravity and the pivot act
    masses = sim.model.body_masses
    P = np.zeros((2, len(ph.t)))
    for j in range(len(ph.t)):
        for b in m.system.body_names:
            P[:, j] += masses[b] * m.point_vel(b, ph.q[:, j], ph.qd[:, j])
    dt = np.diff(ph.t)
    sel = slice(1, -2)  # uniform interior samples
    dP = (P[:, 2:] - P[:, :-2]) / (ph.t[2:] - ph.t[:-2])
    W = sum(masses.values()) * sim.g
    Fx = ph.extras["support_Rx"][1:-1]
    Fy = ph.extras["support_Ry"][1:-1] - W
    scale = np.max(np.hypot(Fx, Fy))
    err = np.max(np.hypot(dP[0, :-1] - Fx[:-1], dP[1, :-1] - Fy[:-1]))
    assert err < 2e-3 * scale


def test_trough_constraint_and_liftoff(default_result):
    g = default_result.phases[0]
    assert g.name == "ground"
    assert default_result.diagnostics["max_constraint_violation_m"] < 1e-8
    lam = g.extras["normal_force"]
    assert np.all(lam[:-1] > 0)
    assert abs(lam[-1]) < 1e-8 * np.max(lam)


def test_sling_stays_taut_for_default(default_result):
    assert default_result.diagnostics["min_sling_tension_N"] > 0
    assert not default_result.warnings


def test_efficiency_within_physical_bounds(default_result):
    m = default_result.metrics
    assert 0 < m["efficiency_vs_available"] < 1
    assert 0 < m["efficiency_vs_released"] <= 1
    assert 0 < m["range_efficiency"] < 1


def test_hinge_friction_is_internal():
    """Hinge friction is an action-reaction pair between arm and counterweight:
    with g = 0 it must dissipate energy yet leave the angular momentum about
    the pivot unchanged."""
    mc = MachineConfig(hinge_viscous=0.05, hinge_coulomb=0.02)
    sim = Simulator(cfg(machine=mc, environment=EnvironmentConfig(gravity=0.0), solver=TIGHT))
    q0 = np.array([-2.0, 0.3, 0.1])
    qd0 = np.array([-5.0, 3.0, 8.0])
    sol = sim.integrate_free(q0, qd0, (0, 2.0), t_eval=np.linspace(0, 2, 201))
    n = sim.n
    L = np.array([sim.model.angular_momentum(y[:n], y[n:2 * n]) for y in sol.y.T])
    assert np.max(np.abs(L - L[0])) < 1e-9 * abs(L[0])
    W = sol.y[2 * n]
    assert W[-1] > 1e-3 and np.all(np.diff(W) >= -1e-14)
