"""Phase 4: the multibody engine reproduces pendulum benchmarks.

The trebuchet models are reduced to classical systems by parameter choice
(massless arm, ghost projectile, ...) and compared against Phase 2
analytical solutions and an independently hand-derived double pendulum.
"""
import math

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from trebsim import MachineConfig, Simulator
from trebsim import analytical as an
from trebsim.models import FixedCounterweight, HingedCounterweight

from helpers import GHOST, TIGHT, cfg

g = 9.80665


def _period_from_rest(sim, q0, T_guess):
    """Period measured from two successive zeros of the arm rate."""
    n = sim.n

    def ev(t, y):
        return y[n + sim.model.coords.index("theta")]

    ev.direction = 0
    sol = sim.integrate_free(q0, np.zeros(n), (0, 2.2 * T_guess), events=[ev])
    te = sol.t_events[0]
    te = te[te > 1e-6 * T_guess]
    return te[1]  # zeros at T/2 and T


@pytest.mark.parametrize("amp_deg", [1.0, 30.0, 90.0, 150.0])
def test_simple_pendulum_period(amp_deg):
    r = 0.8
    mc = MachineConfig(machine_type="fixed_counterweight", arm_mass=0.0, arm_inertia_com=0.0,
                       arm_short=0.0, cw_hinge_to_com=r, cw_inertia_com=0.0, cw_mass=1.5,
                       initial_arm_angle_deg=-90.0, initial_cw_angle_deg=0.0)
    sim = Simulator(cfg(machine=mc, projectile=GHOST, solver=TIGHT))
    amp = math.radians(amp_deg)
    q0 = np.array([-math.pi / 2 + amp, -math.pi / 2])
    T_exact = an.simple_pendulum_period(r, g, amp)
    assert _period_from_rest(sim, q0, T_exact) == pytest.approx(T_exact, rel=1e-9)


@pytest.mark.parametrize("amp_deg", [5.0, 60.0, 120.0])
def test_physical_pendulum_period(amp_deg):
    ma, da, Ia, M, r, Ic = 0.7, 0.3, 0.05, 2.0, 0.25, 0.01
    mc = MachineConfig(machine_type="fixed_counterweight", arm_mass=ma, arm_com=da,
                       arm_inertia_com=Ia, arm_short=0.0, cw_hinge_to_com=r, cw_inertia_com=Ic,
                       cw_mass=M, initial_arm_angle_deg=-90.0, initial_cw_angle_deg=0.0)
    sim = Simulator(cfg(machine=mc, projectile=GHOST, solver=TIGHT))
    I_O = Ia + ma * da**2 + Ic + M * r**2
    m_tot, d = ma + M, (ma * da + M * r) / (ma + M)
    amp = math.radians(amp_deg)
    T_exact = an.physical_pendulum_period(I_O, m_tot, d, g, amp)
    q0 = np.array([-math.pi / 2 + amp, -math.pi / 2])
    assert _period_from_rest(sim, q0, T_exact) == pytest.approx(T_exact, rel=1e-9)


def _double_pendulum_machine(**kw):
    base = dict(arm_mass=0.5, arm_com=0.1, arm_inertia_com=0.02, arm_short=0.3,
                cw_mass=1.2, cw_hinge_to_com=0.4, cw_inertia_com=0.015)
    base.update(kw)
    return MachineConfig(**base)


def test_hinged_engine_matches_independent_double_pendulum():
    """Arm + hinged counterweight is a compound double pendulum: compare
    trajectories with hand-derived equations (large amplitude, 3 s)."""
    mc = _double_pendulum_machine()
    sim = Simulator(cfg(machine=mc, projectile=GHOST, solver=TIGHT))
    th0, ph0 = math.radians(-60.0), math.radians(40.0)
    q0 = np.array([th0, ph0, -math.pi / 2])
    qd0 = np.array([1.0, -2.0, 0.0])
    ts = np.linspace(0, 3.0, 61)
    sol = sim.integrate_free(q0, qd0, (0, 3.0), t_eval=ts)

    f = an.compound_double_pendulum_rhs(
        m1=mc.arm_mass, a1=-mc.arm_com, J1=mc.arm_inertia_com + mc.arm_mass * mc.arm_com**2,
        l1=mc.arm_short, m2=mc.cw_mass, a2=mc.cw_hinge_to_com, I2=mc.cw_inertia_com, g=g)
    ref = solve_ivp(f, (0, 3.0), [th0 - math.pi / 2, ph0, qd0[0], qd0[1]], method="DOP853",
                    rtol=1e-12, atol=1e-14, t_eval=ts)
    assert np.max(np.abs(sol.y[0] - math.pi / 2 - ref.y[0])) < 1e-7
    assert np.max(np.abs(sol.y[1] - ref.y[1])) < 1e-7


def test_double_pendulum_normal_mode_frequencies():
    """Point-mass double pendulum (arm mass lumped at the hinge): small
    oscillation in each normal mode has the analytical frequency."""
    m1, m2, l1, l2 = 1.0, 1.0, 0.5, 0.5
    mc = MachineConfig(arm_mass=m1, arm_com=-l1, arm_inertia_com=0.0, arm_short=l1,
                       cw_mass=m2, cw_hinge_to_com=l2, cw_inertia_com=0.0)
    sim = Simulator(cfg(machine=mc, projectile=GHOST, solver=TIGHT))
    w, modes = an.double_pendulum_normal_modes(m1, m2, l1, l2, g)
    for i in range(2):
        a = 1e-4 * modes[:, i] / np.max(np.abs(modes[:, i]))
        q0 = np.array([math.pi / 2 + a[0], a[1], -math.pi / 2])  # t1 = theta - pi/2
        T = 2 * math.pi / w[i]
        meas = _period_from_rest(sim, q0, T)
        assert meas == pytest.approx(T, rel=1e-6)  # O(amplitude^2) nonlinearity


def test_symbolic_mass_matrix_matches_hand_derivation():
    """SymPy verification: the generated arm/counterweight block of the mass
    matrix equals the textbook compound double-pendulum mass matrix."""
    M = HingedCounterweight.compiled().symbolic["M"]
    th, ph = sp.symbols("theta phi")
    I_a, m_a, d_a, M_, L2, Lc, I_c, m_p = sp.symbols("I_a m_a d_a M L2 L_c I_c m_p")
    hand = sp.Matrix([[I_a + m_a * d_a**2 + M_ * L2**2, M_ * L2 * Lc * sp.sin(th - ph)],
                      [M_ * L2 * Lc * sp.sin(th - ph), M_ * Lc**2 + I_c]])
    diff = (M[:2, :2].subs(m_p, 0) - hand).applyfunc(sp.simplify)
    assert diff == sp.zeros(2, 2)


@pytest.mark.parametrize("model", [HingedCounterweight, FixedCounterweight])
def test_mass_matrix_symmetric_positive_definite(model):
    rng = np.random.default_rng(1)
    sim = Simulator(cfg(machine=MachineConfig(machine_type=model.machine_type)))
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, sim.n)
        Mq = sim.model.mass_matrix(q)
        assert np.allclose(Mq, Mq.T, atol=1e-15)
        assert np.all(np.linalg.eigvalsh(Mq) > 0)
