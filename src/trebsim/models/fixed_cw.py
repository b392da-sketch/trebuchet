"""Fixed-counterweight trebuchet with a sling (2 degrees of freedom).

The counterweight is rigidly attached to the short end of the arm. Its CoM
sits at distance ``cw_hinge_to_com`` from the short-end attachment point, in
the direction it would hang at the initial configuration; it then rotates
with the arm: phi = theta - theta0 + phi0. With this convention the fixed and
hinged models are geometrically identical at t = 0, which makes them directly
comparable. Coordinates: theta (arm), psi (sling), absolute angles.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import sympy as sp

from ..symbolic import SymBody, SymPoint, build_system
from .base import TrebuchetModel, register
from .counterweight_common import FixedPivotCounterweightMixin
from .hinged_cw import _PARAMS, param_vector_common


@register("fixed_counterweight")
class FixedCounterweight(FixedPivotCounterweightMixin, TrebuchetModel):
    name = "Fixed-counterweight trebuchet with sling"
    coords = ("theta", "psi")
    _arm_index = 0
    _sling_index = 1

    @classmethod
    @lru_cache(maxsize=None)
    def compiled(cls):
        th, ps = sp.symbols("theta psi")
        thd, psd = sp.symbols("thetad psid")
        H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g = sp.symbols(_PARAMS)
        off = sp.Symbol("phi_off")  # phi0 - theta0
        ph = th + off
        e = sp.Matrix([sp.cos(th), sp.sin(th)])
        pivot = sp.Matrix([0, H])
        arm_c = pivot + d_a * e
        tip = pivot + L1 * e
        hinge = pivot - L2 * e
        cw_c = hinge + Lc * sp.Matrix([sp.sin(ph), -sp.cos(ph)])
        proj = tip + Ls * sp.Matrix([sp.cos(ps), sp.sin(ps)])
        bodies = [
            SymBody("arm", m_a, I_a, arm_c[0], arm_c[1], th),
            SymBody("counterweight", M, I_c, cw_c[0], cw_c[1], ph),
            SymBody("projectile", m_p, sp.Integer(0), proj[0], proj[1], sp.Integer(0)),
        ]
        points = [SymPoint("tip", tip[0], tip[1]), SymPoint("hinge", hinge[0], hinge[1])]
        return build_system([th, ps], [thd, psd],
                            [H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g, off], g, bodies, points)

    def param_vector(self, cfg):
        m = cfg.machine
        off = math.radians(m.initial_cw_angle_deg) - math.radians(m.initial_arm_angle_deg)
        return np.array(param_vector_common(cfg) + [off], dtype=float)

    def initial_q(self):
        m = self.cfg.machine
        th0 = math.radians(m.initial_arm_angle_deg)
        tip_y = m.pivot_height + m.arm_long * math.sin(th0)
        return np.array([th0, self._initial_sling_angle(tip_y)])

    def dissipative_forces(self, q, qd):
        m = self.cfg.machine
        Q = np.zeros(2)
        Q[0] = -m.pivot_viscous * qd[0] + self.coulomb(qd[0], m.pivot_coulomb, m.coulomb_regularisation)
        return Q

    def counterweight_max_drop(self):
        q0 = self.initial_q()
        c0 = self.point("counterweight", q0)
        r = math.hypot(c0[0], c0[1] - self.cfg.machine.pivot_height)
        return float(c0[1] - (self.cfg.machine.pivot_height - r))
