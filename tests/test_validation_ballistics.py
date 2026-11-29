"""Phase 4: flight phase against exact solutions."""
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from trebsim import EnvironmentConfig, ProjectileConfig, SolverConfig
from trebsim import analytical as an
from trebsim.ballistics import drag_constant, simulate_flight

S = SolverConfig(rtol=1e-12, atol=1e-14, output_dt=1e-3)
P = ProjectileConfig(mass=0.05, diameter=0.07, drag_coefficient=0.47)


@pytest.mark.parametrize("y0,angle", [(0.0, 45.0), (1.7, 30.0), (3.0, 70.0), (2.0, -10.0)])
def test_vacuum_matches_closed_form(y0, angle):
    env = EnvironmentConfig()
    v = 15.0
    vx, vy = v * math.cos(math.radians(angle)), v * math.sin(math.radians(angle))
    num = simulate_flight(-0.5, y0, vx, vy, P, env, S)
    ref = an.vacuum_trajectory(-0.5, y0, vx, vy, env.gravity)
    assert num.landed
    assert num.flight_time == pytest.approx(ref["flight_time"], rel=1e-10)
    assert num.x_land == pytest.approx(ref["x_land"], rel=1e-10)
    assert num.y_max == pytest.approx(ref["y_max"], rel=1e-10)


def test_quadratic_drag_vertical_fall():
    env = EnvironmentConfig(atmosphere="constant_density")
    k = drag_constant(P, env)
    h = 60.0
    num = simulate_flight(0, h, 0, 0, P, env, S)
    t_ref = brentq(lambda t: an.quadratic_drag_vertical_fall(t, env.gravity, k)[1] - h, 0.1, 100)
    assert num.flight_time == pytest.approx(t_ref, rel=1e-9)
    v_ref, _ = an.quadratic_drag_vertical_fall(t_ref, env.gravity, k)
    assert num.impact_speed == pytest.approx(float(v_ref), rel=1e-9)


def test_quadratic_drag_horizontal_without_gravity():
    env = EnvironmentConfig(atmosphere="constant_density", gravity=0.0)
    k = drag_constant(P, env)
    s = SolverConfig(rtol=1e-12, atol=1e-14, t_max_flight=4.0, output_dt=1e-2)
    num = simulate_flight(0, 1.0, 25.0, 0, P, env, s)
    v_ref, x_ref = an.quadratic_drag_horizontal(num.t, 25.0, k)
    assert np.allclose(num.x, x_ref, rtol=1e-10, atol=1e-12)
    assert np.allclose(num.vx, v_ref, rtol=1e-10)


def test_wind_is_galilean():
    """Uniform wind w: trajectory = still-air trajectory of (v0 - w) shifted by w t."""
    w = 4.0
    env_w = EnvironmentConfig(atmosphere="constant_density", wind_x=w, gravity=0.0)
    env_0 = EnvironmentConfig(atmosphere="constant_density", gravity=0.0)
    s = SolverConfig(rtol=1e-12, atol=1e-14, t_max_flight=3.0, output_dt=1e-2)
    a = simulate_flight(0, 1, 12.0, 0, P, env_w, s)
    b = simulate_flight(0, 1, 12.0 - w, 0, P, env_0, s)
    assert np.allclose(a.x, b.x + w * a.t, rtol=1e-10, atol=1e-10)


def test_drag_energy_balance_and_shorter_range():
    env = EnvironmentConfig(atmosphere="constant_density")
    a = simulate_flight(0, 1.5, 12, 12, P, env, S)
    b = simulate_flight(0, 1.5, 12, 12, P, EnvironmentConfig(), S)
    assert a.energy_residual_max < 1e-9 * 0.5 * P.mass * 288
    assert a.W_drag > 0
    assert a.x_land < b.x_land
