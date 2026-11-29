"""Symbolic Lagrangian builder for planar multibody systems.

Each model describes its bodies by *kinematics only* (CoM position and absolute
orientation as SymPy expressions of the generalised coordinates q). This module
derives everything else from first principles:

    T(q, qd) = sum_i 1/2 m_i |v_i|^2 + 1/2 I_i w_i^2      (Koenig decomposition)
    V(q)     = sum_i m_i g y_i
    M(q)     = d^2 T / d qd^2                              (mass matrix)
    c(q, qd) = (dM/dt) qd - dT/dq                          (Coriolis / centripetal)
    G(q)     = dV/dq                                       (gravity)

so that the Euler-Lagrange equations read

    M(q) qdd = Q(q, qd) - c(q, qd) - G(q)

with Q the non-conservative generalised forces (friction etc., supplied
numerically by the model). Derived expressions are converted to NumPy
callables with common-subexpression elimination. See
docs/mathematical_specification.md section 3.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import sympy as sp


@dataclass
class SymBody:
    """A planar rigid body (or point mass when ``inertia`` is 0)."""

    name: str
    mass: sp.Expr
    inertia: sp.Expr  # about the body's own centre of mass
    x: sp.Expr
    y: sp.Expr
    angle: sp.Expr  # absolute orientation; only its rate matters


@dataclass
class SymPoint:
    """A named material point whose kinematics we want (e.g. sling tip)."""

    name: str
    x: sp.Expr
    y: sp.Expr


@dataclass
class CompiledSystem:
    """Numerical callables produced from a symbolic description.

    All callables take ``(q, qd, p)`` (or ``(q, p)``) with ``q``/``qd`` 1-D
    arrays and ``p`` the parameter vector in ``param_names`` order.
    """

    coord_names: list[str]
    param_names: list[str]
    mass_matrix: Callable
    bias: Callable  # c(q,qd) + G(q): M qdd = Q - bias
    kinetic: dict[str, Callable]  # per body, (q, qd, p)
    potential: dict[str, Callable]  # per body, (q, p)
    point_pos: dict[str, Callable]  # (q, p) -> (x, y)
    point_jac: dict[str, Callable]  # (q, p) -> 2 x n
    point_jdot_qd: dict[str, Callable]  # (q, qd, p) -> (2,)
    body_mass: dict[str, Callable] = field(default_factory=dict)  # (p) -> float
    body_inertia: dict[str, Callable] = field(default_factory=dict)  # (p) -> float, about CoM
    body_omega: dict[str, Callable] = field(default_factory=dict)  # (q, qd, p) -> float
    body_names: list[str] = field(default_factory=list)
    symbolic: dict = field(default_factory=dict)

    # --- convenience -----------------------------------------------------
    def point_vel(self, name, q, qd, p):
        return np.asarray(self.point_jac[name](q, p), dtype=float) @ qd

    def point_acc(self, name, q, qd, qdd, p):
        J = np.asarray(self.point_jac[name](q, p), dtype=float)
        return J @ qdd + np.asarray(self.point_jdot_qd[name](q, qd, p), dtype=float).ravel()

    def total_kinetic(self, q, qd, p):
        return float(sum(f(q, qd, p) for f in self.kinetic.values()))

    def total_potential(self, q, p):
        return float(sum(f(q, p) for f in self.potential.values()))


def _vec_args(q: Sequence[sp.Symbol], qd: Sequence[sp.Symbol], params: Sequence[sp.Symbol]):
    return [list(q), list(qd), list(params)]


def _lambdify(args, expr):
    return sp.lambdify(args, expr, modules="numpy", cse=True)


def build_system(
    q: Sequence[sp.Symbol],
    qd: Sequence[sp.Symbol],
    params: Sequence[sp.Symbol],
    g: sp.Symbol,
    bodies: Sequence[SymBody],
    points: Sequence[SymPoint] = (),
) -> CompiledSystem:
    """Derive and compile the equations of motion for ``bodies``."""
    q = list(q)
    qd = list(qd)
    qv = sp.Matrix(q)
    qdv = sp.Matrix(qd)
    n = len(q)

    T_parts: dict[str, sp.Expr] = {}
    V_parts: dict[str, sp.Expr] = {}
    omegas: dict[str, sp.Expr] = {}
    for b in bodies:
        r = sp.Matrix([b.x, b.y])
        Jr = r.jacobian(qv)
        v = Jr * qdv
        w = (sp.Matrix([b.angle]).jacobian(qv) * qdv)[0]
        omegas[b.name] = w
        T_parts[b.name] = sp.Rational(1, 2) * b.mass * (v.dot(v)) + sp.Rational(1, 2) * b.inertia * w**2
        V_parts[b.name] = b.mass * g * b.y

    T = sum(T_parts.values())
    V = sum(V_parts.values())

    M = sp.hessian(T, qd)
    # dM/dt qd - dT/dq
    Mdot = sp.zeros(n, n)
    for k in range(n):
        Mdot += M.diff(q[k]) * qd[k]
    dTdq = sp.Matrix([T.diff(qi) for qi in q])
    c = Mdot * qdv - dTdq
    G = sp.Matrix([V.diff(qi) for qi in q])
    bias = c + G

    args3 = _vec_args(q, qd, params)
    args2 = [list(q), list(params)]

    point_pos, point_jac, point_jdot = {}, {}, {}
    all_points = [SymPoint(b.name, b.x, b.y) for b in bodies] + list(points)
    for pt in all_points:
        r = sp.Matrix([pt.x, pt.y])
        J = r.jacobian(qv)
        Jqd = J * qdv
        Jdot_qd = sp.zeros(2, 1)
        for k in range(n):
            Jdot_qd += Jqd.diff(q[k]) * qd[k]
        point_pos[pt.name] = _lambdify(args2, [pt.x, pt.y])
        point_jac[pt.name] = _lambdify(args2, J)
        point_jdot[pt.name] = _lambdify(args3, Jdot_qd)

    return CompiledSystem(
        coord_names=[str(s) for s in q],
        param_names=[str(s) for s in params],
        mass_matrix=_lambdify(args2, M),
        bias=_lambdify(args3, bias),
        kinetic={k: _lambdify(args3, v) for k, v in T_parts.items()},
        potential={k: _lambdify(args2, v) for k, v in V_parts.items()},
        point_pos=point_pos,
        point_jac=point_jac,
        point_jdot_qd=point_jdot,
        body_mass={b.name: _lambdify([list(params)], b.mass) for b in bodies},
        body_inertia={b.name: _lambdify([list(params)], b.inertia) for b in bodies},
        body_omega={k: _lambdify(args3, v) for k, v in omegas.items()},
        body_names=[b.name for b in bodies],
        symbolic={"T": T, "V": V, "M": M, "bias": bias},
    )
