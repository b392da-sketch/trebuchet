"""Point-mass projectile flight after release.

Equation of motion (docs/mathematical_specification.md section 7):

    m dv/dt = m g_vec - 1/2 rho Cd A |v - w| (v - w)

with w the (uniform, steady) wind velocity. ``atmosphere="vacuum"`` drops
the drag term. Drag work is integrated as an extra state so that the flight
energy balance  1/2 m v^2 + m g y + W_drag = const  can be checked.

This is the Phase 3/4 baseline (constant Cd, no lift, no spin, no
deformation). Richer aerodynamics are Phase 5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .config import EnvironmentConfig, ProjectileConfig, SolverConfig


@dataclass
class BallisticResult:
    t: np.ndarray  # time since release
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    x_land: float
    y_max: float
    flight_time: float
    impact_speed: float
    W_drag: float
    energy_residual_max: float
    landed: bool


def drag_constant(projectile: ProjectileConfig, env: EnvironmentConfig) -> float:
    """k such that drag acceleration = -k |v_rel| v_rel (1/m)."""
    if env.atmosphere == "vacuum":
        return 0.0
    if env.atmosphere != "constant_density":
        raise ValueError(f"unknown atmosphere {env.atmosphere!r}")
    return 0.5 * env.air_density * projectile.drag_coefficient * projectile.area / projectile.mass


def simulate_flight(x0, y0, vx0, vy0, projectile: ProjectileConfig, env: EnvironmentConfig,
                    solver: SolverConfig) -> BallisticResult:
    g = env.gravity
    k = drag_constant(projectile, env)
    wx, wy = env.wind_x, env.wind_y
    m = projectile.mass

    def rhs(t, s):
        _, _, vx, vy, _ = s
        rx, ry = vx - wx, vy - wy
        sp = math.hypot(rx, ry)
        ax = -k * sp * rx
        ay = -g - k * sp * ry
        # power dissipated by drag (relative to ground frame): -m a_drag . v
        p = m * k * sp * (rx * vx + ry * vy)
        return [vx, vy, ax, ay, p]

    def land(t, s):
        return s[1] - env.landing_height

    land.terminal = True
    land.direction = -1

    s0 = [x0, y0, vx0, vy0, 0.0]
    sol = solve_ivp(rhs, (0.0, solver.t_max_flight), s0, method=solver.method, rtol=solver.rtol,
                    atol=solver.atol, max_step=solver.max_step, events=[land], dense_output=True)
    tf = float(sol.t[-1])
    landed = sol.status == 1 and len(sol.t_events[0]) > 0
    n = max(int(tf / solver.output_dt), 1)
    ts = np.linspace(0.0, tf, n + 1)
    Y = sol.sol(ts)
    Y[:, -1] = sol.y[:, -1]
    x, y, vx, vy, W = Y
    E = 0.5 * m * (vx**2 + vy**2) + m * g * y + W
    # true apex from dense output: vy = 0 root if it exists
    y_max = float(np.max(y))
    if vy0 > 0 and np.any(vy < 0):
        from scipy.optimize import brentq
        j = int(np.argmax(vy < 0))
        ta = brentq(lambda t: sol.sol(t)[3], ts[j - 1], ts[j], xtol=1e-14)
        y_max = max(y_max, float(sol.sol(ta)[1]))
    return BallisticResult(
        t=ts, x=x, y=y, vx=vx, vy=vy, x_land=float(x[-1]), y_max=y_max, flight_time=tf,
        impact_speed=float(math.hypot(vx[-1], vy[-1])), W_drag=float(W[-1]),
        energy_residual_max=float(np.max(np.abs(E - E[0]))), landed=landed,
    )
