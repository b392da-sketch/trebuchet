"""Phase 2: the analytical reference models are themselves correct."""
import math

import numpy as np
import pytest

from trebsim import analytical as an

g = 9.80665


def test_simple_pendulum_small_amplitude_limit():
    assert an.simple_pendulum_period(1.0, g, 0.0) == pytest.approx(2 * math.pi / math.sqrt(g), rel=1e-15)


def test_simple_pendulum_large_amplitude_series():
    # T/T0 = 1 + a^2/16 + 11 a^4/3072 + 173 a^6/737280 + ...
    a = 0.3
    series = 1 + a**2 / 16 + 11 * a**4 / 3072 + 173 * a**6 / 737280
    T0 = 2 * math.pi * math.sqrt(1 / g)
    assert an.simple_pendulum_period(1.0, g, a) / T0 == pytest.approx(series, rel=1e-7)


def test_simple_pendulum_90deg_known_value():
    # T(90 deg) / T0 = 1.18034059901...
    T0 = 2 * math.pi * math.sqrt(1 / g)
    assert an.simple_pendulum_period(1.0, g, math.pi / 2) / T0 == pytest.approx(1.180340599, rel=1e-9)


def test_double_pendulum_equal_modes():
    w, _ = an.double_pendulum_normal_modes(1.0, 1.0, 1.0, 1.0, g)
    assert w[0] == pytest.approx(math.sqrt(g * (2 - math.sqrt(2))), rel=1e-12)
    assert w[1] == pytest.approx(math.sqrt(g * (2 + math.sqrt(2))), rel=1e-12)


def test_vacuum_trajectory_ground_level_45deg():
    v = 10.0
    r = an.vacuum_trajectory(0, 0, v / math.sqrt(2), v / math.sqrt(2), g)
    assert r["x_land"] == pytest.approx(v**2 / g, rel=1e-14)
    assert r["y_max"] == pytest.approx(v**2 / (4 * g), rel=1e-14)


def test_vacuum_optimal_angle_is_optimal():
    v, h = 15.0, 2.0
    a = an.vacuum_optimal_angle(v, h, g)
    rng = lambda al: an.vacuum_trajectory(0, h, v * math.cos(al), v * math.sin(al), g)["x_land"]
    assert rng(a) > rng(a + 1e-3) and rng(a) > rng(a - 1e-3)


def test_drag_solutions_satisfy_their_odes():
    k, v0 = 0.05, 20.0
    t = np.linspace(0, 3, 301)
    v, s = an.quadratic_drag_vertical_fall(t, g, k)
    dv = np.gradient(v, t)
    assert np.allclose(dv[5:-5], g - k * v[5:-5] ** 2, rtol=1e-3)
    vh, xh = an.quadratic_drag_horizontal(t, v0, k)
    assert np.allclose(np.gradient(xh, t)[5:-5], vh[5:-5], rtol=1e-3)


def test_ideal_range_formula():
    v = an.ideal_release_speed(2.0, 0.5, 0.02, g)
    assert v**2 / g == pytest.approx(an.ideal_range(2.0, 0.5, 0.02), rel=1e-14)
