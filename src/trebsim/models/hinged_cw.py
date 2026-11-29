"""Hinged-counterweight trebuchet with a sling (3 degrees of freedom).

Generalised coordinates (all absolute angles):
    theta - arm direction, pivot -> sling end, CCW from +x
    phi   - counterweight pendulum angle from the downward vertical
    psi   - sling direction, arm tip -> projectile, CCW from +x

Bodies: arm (rigid beam), counterweight (rigid body on a frictional hinge at
the short end of the arm), projectile (point mass on a massless, inextensible
sling). Derivation: docs/mathematical_specification.md section 4.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import sympy as sp

from ..config import SimulationConfig
from ..symbolic import SymBody, SymPoint, build_system
from .base import TrebuchetModel, register
from .counterweight_common import FixedPivotCounterweightMixin

_PARAMS = "H L1 L2 m_a d_a I_a M L_c I_c L_s m_p g".split()


def param_vector_common(cfg: SimulationConfig) -> list[float]:
    m = cfg.machine
    return [
        m.pivot_height, m.arm_long, m.arm_short, m.arm_mass, m.arm_com,
        m.arm_inertia_com, m.cw_mass, m.cw_hinge_to_com, m.cw_inertia_com,
        m.sling_length, cfg.projectile.mass, cfg.environment.gravity,
    ]


@register("hinged_counterweight")
class HingedCounterweight(FixedPivotCounterweightMixin, TrebuchetModel):
    name = "Hinged-counterweight trebuchet with sling"
    coords = ("theta", "phi", "psi")
    _arm_index = 0
    _sling_index = 2

    @classmethod
    @lru_cache(maxsize=None)
    def compiled(cls):
        th, ph, ps = sp.symbols("theta phi psi")
        thd, phd, psd = sp.symbols("thetad phid psid")
        H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g = sp.symbols(_PARAMS)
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
        return build_system([th, ph, ps], [thd, phd, psd],
                            [H, L1, L2, m_a, d_a, I_a, M, Lc, I_c, Ls, m_p, g], g, bodies, points)

    def param_vector(self, cfg):
        return np.array(param_vector_common(cfg), dtype=float)

    def initial_q(self):
        m = self.cfg.machine
        th0 = math.radians(m.initial_arm_angle_deg)
        ph0 = math.radians(m.initial_cw_angle_deg)
        tip_y = m.pivot_height + m.arm_long * math.sin(th0)
        return np.array([th0, ph0, self._initial_sling_angle(tip_y)])

    def dissipative_forces(self, q, qd):
        m = self.cfg.machine
        eps = m.coulomb_regularisation
        Q = np.zeros(3)
        # main pivot: frame <-> arm
        Q[0] += -m.pivot_viscous * qd[0] + self.coulomb(qd[0], m.pivot_coulomb, eps)
        # hinge: arm <-> counterweight; relative rate phid - thetad
        rel = qd[1] - qd[0]
        tau = -m.hinge_viscous * rel + self.coulomb(rel, m.hinge_coulomb, eps)
        Q[1] += tau
        Q[0] -= tau  # equal and opposite on the arm
        return Q

    def counterweight_max_drop(self):
        m = self.cfg.machine
        q0 = self.initial_q()
        y0 = self.point("counterweight", q0)[1]
        return float(y0 - (m.pivot_height - m.arm_short - m.cw_hinge_to_com))
