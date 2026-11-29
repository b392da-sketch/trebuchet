"""The shared engine relies only on the model contract (models/base.py).

A mock machine with no body called "counterweight", no point called "tip",
a reversed coordinate order and its own energy/support definitions must give
exactly the same throw as the equivalent built-in model.
"""
import math
from functools import lru_cache

import numpy as np
import pytest
import sympy as sp

from trebsim import MachineConfig, simulate
from trebsim.models import FixedCounterweight, TrebuchetModel, register
from trebsim.models.base import unregister
from trebsim.models.hinged_cw import _PARAMS, param_vector_common
from trebsim.symbolic import SymBody, SymPoint, build_system

from helpers import cfg


class ReorderedRenamed(TrebuchetModel):
    """Same physics as FixedCounterweight, different names and coordinate order."""

    name = "mock: renamed, reordered"
    coords = ("psi", "theta")
    projectile_point = "payload"
    sling_attachment_point = "ring"
    tracked_points = ("weight",)

    @classmethod
    @lru_cache(maxsize=None)
    def compiled(cls):
        ps, th = sp.symbols("psi theta")
        psd, thd = sp.symbols("psid thetad")
        H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g = sp.symbols(_PARAMS)
        off = sp.Symbol("phi_off")
        ph = th + off
        e = sp.Matrix([sp.cos(th), sp.sin(th)])
        piv = sp.Matrix([0, H])
        arm_c, ring, hinge = piv + d_a * e, piv + L1 * e, piv - L2 * e
        w = hinge + Lc * sp.Matrix([sp.sin(ph), -sp.cos(ph)])
        pay = ring + Ls * sp.Matrix([sp.cos(ps), sp.sin(ps)])
        bodies = [SymBody("payload", m_p, sp.Integer(0), pay[0], pay[1], sp.Integer(0)),
                  SymBody("weight", M, I_c, w[0], w[1], ph),
                  SymBody("beam", m_a, I_a, arm_c[0], arm_c[1], th)]
        return build_system([ps, th], [psd, thd], [H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g, off],
                            g, bodies, [SymPoint("ring", ring[0], ring[1])])

    def param_vector(self, c):
        m = c.machine
        off = math.radians(m.initial_cw_angle_deg) - math.radians(m.initial_arm_angle_deg)
        return np.array(param_vector_common(c) + [off])

    def _ref(self):
        return FixedCounterweight(self.cfg)

    def initial_q(self):
        th, ps = self._ref().initial_q()
        return np.array([ps, th])

    def sling_length(self):
        return self.cfg.machine.sling_length

    def trough_height(self):
        return self.cfg.machine.trough_height

    def sling_arm_angle(self, q):
        return float(q[0] - q[1])

    def support_point(self, q):
        return np.array([0.0, self.cfg.machine.pivot_height])

    def available_energy(self):
        return self._ref().available_energy()

    def dissipative_forces(self, q, qd):
        Qr = self._ref().dissipative_forces(q[::-1], qd[::-1])
        return Qr[::-1]


@pytest.fixture
def mock_type():
    register("mock_reordered")(ReorderedRenamed)
    yield "mock_reordered"
    unregister("mock_reordered")


@pytest.mark.parametrize("losses", [{}, {"pivot_viscous": 0.02, "pivot_coulomb": 0.03,
                                         "trough_friction_coeff": 0.3}])
def test_engine_uses_only_the_contract(mock_type, losses):
    ref = simulate(cfg(machine=MachineConfig(machine_type="fixed_counterweight", **losses)))
    mock = simulate(cfg(machine=MachineConfig(machine_type=mock_type, **losses)))
    assert mock.outcome == ref.outcome == "released"
    for k, v in ref.metrics.items():
        assert mock.metrics[k] == pytest.approx(v, rel=1e-9), k
    assert mock.diagnostics["max_support_load_N"] == pytest.approx(ref.diagnostics["max_support_load_N"], rel=1e-9)
    assert mock.diagnostics["min_sling_tension_N"] == pytest.approx(ref.diagnostics["min_sling_tension_N"], rel=1e-9)
    assert "counterweight_max_drop_m" not in mock.energy
    assert "weight_x" in mock.phases[0].extras and "counterweight_x" not in mock.phases[0].extras


def test_contract_violations_are_rejected(mock_type):
    class NoPayload(ReorderedRenamed):
        projectile_point = "missing"

    with pytest.raises(TypeError, match="projectile"):
        NoPayload(cfg(machine=MachineConfig(machine_type=mock_type)))

    class BadPoint(ReorderedRenamed):
        tracked_points = ("counterweight",)

    with pytest.raises(TypeError, match="counterweight"):
        BadPoint(cfg(machine=MachineConfig(machine_type=mock_type)))
