"""Analytical reference solutions (Phase 2).

These closed-form results are the yardsticks the numerical engine is tested
against (tests/test_validation_*.py). Each function documents its source
and assumptions. Formulas: docs/mathematical_specification.md section 8.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ellipk


# --------------------------------------------------------------------------
# pendulums
# --------------------------------------------------------------------------
def simple_pendulum_period(length: float, g: float, amplitude: float = 0.0) -> float:
    """Exact period of an ideal simple pendulum released from rest at ``amplitude`` (rad).

    T = 4 sqrt(L/g) K(k),  k = sin(amplitude/2), K the complete elliptic integral
    of the first kind (scipy's ellipk takes the parameter m = k^2).
    Small-amplitude limit: 2 pi sqrt(L/g).
    """
    k = math.sin(abs(amplitude) / 2.0)
    return 4.0 * math.sqrt(length / g) * float(ellipk(k * k))


def physical_pendulum_period(inertia_pivot: float, mass: float, com_distance: float, g: float,
                             amplitude: float = 0.0) -> float:
    """Exact period of a rigid body swinging about a fixed horizontal axis.

    Equivalent simple-pendulum length L_eq = I_O / (m d).
    """
    return simple_pendulum_period(inertia_pivot / (mass * com_distance), g, amplitude)


def double_pendulum_normal_modes(m1: float, m2: float, l1: float, l2: float, g: float):
    """Small-oscillation angular frequencies (rad/s) and mode shapes of a
    point-mass double pendulum (masses m1 at l1 from the pivot, m2 at l2 beyond m1).

    Linearised: M0 x'' + K0 x = 0 with
        M0 = [[(m1+m2) l1^2, m2 l1 l2], [m2 l1 l2, m2 l2^2]],  K0 = diag((m1+m2) g l1, m2 g l2).
    For m1 = m2, l1 = l2 = l:  omega^2 = (g/l)(2 -/+ sqrt 2).
    """
    M0 = np.array([[(m1 + m2) * l1**2, m2 * l1 * l2], [m2 * l1 * l2, m2 * l2**2]])
    K0 = np.diag([(m1 + m2) * g * l1, m2 * g * l2])
    w2, vecs = np.linalg.eig(np.linalg.solve(M0, K0))
    order = np.argsort(w2.real)
    return np.sqrt(w2.real[order]), vecs.real[:, order]


def compound_double_pendulum_rhs(m1, a1, J1, l1, m2, a2, I2, g):
    """Independent, hand-derived equations of a compound double pendulum.

    Link 1 pivots at the origin (angle t1 from the downward vertical, CoM at
    signed distance a1, inertia J1 about the *pivot*); link 2 hangs from a
    joint at distance l1 along link 1 (angle t2 from the downward vertical,
    CoM at a2 from the joint, inertia I2 about its CoM).

        (J1 + m2 l1^2) t1'' + m2 l1 a2 cos(t1-t2) t2'' + m2 l1 a2 sin(t1-t2) t2'^2
            + (m1 a1 + m2 l1) g sin t1 = 0
        m2 l1 a2 cos(t1-t2) t1'' + (m2 a2^2 + I2) t2'' - m2 l1 a2 sin(t1-t2) t1'^2
            + m2 a2 g sin t2 = 0

    Returns f(t, y) for y = [t1, t2, t1', t2'], usable with solve_ivp.
    Used only to cross-check the SymPy-generated engine.
    """
    A11 = J1 + m2 * l1**2
    A22 = m2 * a2**2 + I2
    c = m2 * l1 * a2

    def f(t, y):
        t1, t2, w1, w2 = y
        d = t1 - t2
        A = np.array([[A11, c * math.cos(d)], [c * math.cos(d), A22]])
        b = np.array([-c * math.sin(d) * w2**2 - (m1 * a1 + m2 * l1) * g * math.sin(t1),
                      c * math.sin(d) * w1**2 - m2 * a2 * g * math.sin(t2)])
        acc = np.linalg.solve(A, b)
        return [w1, w2, acc[0], acc[1]]

    return f


# --------------------------------------------------------------------------
# ballistics
# --------------------------------------------------------------------------
def vacuum_trajectory(x0, y0, vx0, vy0, g, y_land=0.0):
    """Exact vacuum ballistics: time of flight, landing x, apex height."""
    # y0 + vy0 t - g t^2 / 2 = y_land  -> positive root
    disc = vy0**2 + 2 * g * (y0 - y_land)
    if disc < 0:
        raise ValueError("projectile never reaches the landing height")
    tf = (vy0 + math.sqrt(disc)) / g
    apex = y0 + (vy0**2 / (2 * g) if vy0 > 0 else 0.0)
    return {"flight_time": tf, "x_land": x0 + vx0 * tf, "y_max": apex}


def flat_ground_range(vx, vy, g):
    """Vacuum range on flat ground from launch level, R = 2 vx vy / g.

    Ignores release height. This is the "range" used throughout Siano,
    *Trebuchet Mechanics* (2006), so it is used when comparing with that work.
    Negative for backward throws."""
    return 2.0 * np.asarray(vx) * np.asarray(vy) / g


def vacuum_optimal_angle(speed: float, height: float, g: float) -> float:
    """Launch angle maximising vacuum range from height h above the landing plane:
    tan(alpha*) = v / sqrt(v^2 + 2 g h)  (45 deg when h = 0)."""
    return math.atan(speed / math.sqrt(speed**2 + 2 * g * height))


def quadratic_drag_vertical_fall(t, g, k):
    """Speed and distance fallen from rest under gravity and quadratic drag
    a = g - k v^2 (k = rho Cd A / 2m):  v = v_t tanh(g t / v_t),
    s = (v_t^2 / g) ln cosh(g t / v_t),  v_t = sqrt(g / k)."""
    vt = math.sqrt(g / k)
    tau = np.asarray(t) * g / vt
    return vt * np.tanh(tau), vt**2 / g * np.log(np.cosh(tau))


def quadratic_drag_horizontal(t, v0, k):
    """Gravity-free horizontal motion with quadratic drag a = -k v^2:
    v = v0 / (1 + k v0 t),  x = ln(1 + k v0 t) / k."""
    t = np.asarray(t)
    return v0 / (1 + k * v0 * t), np.log1p(k * v0 * t) / k


# --------------------------------------------------------------------------
# trebuchet bounds
# --------------------------------------------------------------------------
def ideal_release_speed(cw_mass: float, drop: float, projectile_mass: float, g: float) -> float:
    """Upper bound: all counterweight potential energy M g h -> projectile KE."""
    return math.sqrt(2 * cw_mass * g * drop / projectile_mass)


def ideal_range(cw_mass: float, drop: float, projectile_mass: float) -> float:
    """Vacuum range at 45 deg from ground level of the ideal release speed:
    R = v^2 / g = 2 M h / m  (independent of g)."""
    return 2 * cw_mass * drop / projectile_mass
