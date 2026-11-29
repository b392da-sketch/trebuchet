"""Phase-based simulation of a counterweight trebuchet throw.

Phases (docs/mathematical_specification.md section 5):

1. ``ground``  - pouch slides on the trough: holonomic constraint
                 y_p(q) = trough_height, enforced with a Lagrange multiplier
                 (the trough normal force). Ends when the normal force reaches
                 zero (lift-off event).
2. ``swing``   - projectile swings freely on the sling. Ends at the release
                 event (or failure: ground strike / timeout).
3. ``flight``  - point-mass ballistics (vacuum or quadratic drag). Ends when the
                 projectile reaches the landing height.

Every phase integrates the dissipated energy W as an extra state, so the
energy balance  T + V + W = E0  can be checked at every output sample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp

from .ballistics import BallisticResult, simulate_flight
from .config import SimulationConfig
from .models import TrebuchetModel, make_model


@dataclass
class PhaseResult:
    name: str
    t: np.ndarray
    q: np.ndarray  # (n, k)
    qd: np.ndarray  # (n, k)
    W: np.ndarray  # dissipated energy (J)
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    nfev: int = 0
    status: str = ""


@dataclass
class SimulationResult:
    config: dict[str, Any]
    model_name: str
    coords: tuple[str, ...]
    phases: list[PhaseResult]
    outcome: str  # "released", "ground_strike", "timeout", ...
    events: dict[str, float]
    release: dict[str, float] | None
    flight: BallisticResult | None
    metrics: dict[str, float]
    energy: dict[str, float]
    diagnostics: dict[str, Any]
    warnings: list[str]
    assumptions: list[str]

    # -- timeline helpers --------------------------------------------------
    def machine_timeline(self) -> dict[str, np.ndarray]:
        """Concatenate the machine phases into one timeline (dict of arrays)."""
        out: dict[str, list] = {}
        for ph in self.phases:
            cols = {"t": ph.t, "W_dissipated": ph.W}
            for i, c in enumerate(self.coords):
                cols[c] = ph.q[i]
                cols[c + "_dot"] = ph.qd[i]
            cols.update(ph.extras)
            cols["phase"] = np.array([ph.name] * len(ph.t))
            for k, v in cols.items():
                out.setdefault(k, []).append(np.asarray(v))
        return {k: np.concatenate(v) for k, v in out.items()}

    def to_csv(self, path: str) -> None:
        tl = self.machine_timeline()
        keys = list(tl)
        with open(path, "w") as fh:
            fh.write(",".join(keys) + "\n")
            for i in range(len(tl["t"])):
                fh.write(",".join(str(tl[k][i]) for k in keys) + "\n")


class Simulator:
    """Run one deterministic throw for a configuration."""

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.model: TrebuchetModel = make_model(cfg)
        self.n = self.model.n
        self.g = cfg.environment.gravity
        self.nfev = 0
        self.warnings: list[str] = []

    # ------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------
    def _split(self, y):
        n = self.n
        return y[:n], y[n:2 * n], y[2 * n]

    def _free_accel(self, q, qd):
        M = self.model.mass_matrix(q)
        Q = self.model.dissipative_forces(q, qd)
        rhs = Q - self.model.bias(q, qd)
        return np.linalg.solve(M, rhs), Q

    def rhs_free(self, t, y):
        self.nfev += 1
        q, qd, _ = self._split(y)
        qdd, Q = self._free_accel(q, qd)
        return np.concatenate([qd, qdd, [-(Q @ qd)]])

    def _ground_solve(self, q, qd):
        """Solve the constrained (trough) dynamics.

        Returns qdd, lam (normal force, N), Q, friction power (W >= 0).
        """
        m = self.model
        mc = self.cfg.machine
        M = m.mass_matrix(q)
        Q = m.dissipative_forces(q, qd)
        Jp = m.point_jac("projectile", q)  # 2 x n
        Jx, Jy = Jp[0], Jp[1]
        jdqd = m.system.point_jdot_qd["projectile"](q, qd, m.p)
        jdqd_y = float(np.asarray(jdqd, dtype=float).ravel()[1])
        vx = float(Jx @ qd)
        s = math.tanh(vx / mc.coulomb_regularisation) if mc.trough_friction_coeff else 0.0
        B = Jy - mc.trough_friction_coeff * s * Jx  # generalised direction of the contact force
        n = self.n
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = M
        A[:n, n] = -B
        A[n, :n] = Jy
        b = np.empty(n + 1)
        b[:n] = Q - m.bias(q, qd)
        # Baumgarte stabilisation (critically damped), alpha = 0 disables it
        a = self.cfg.solver.baumgarte_alpha
        c = m.point("projectile", q)[1] - mc.trough_height
        cdot = float(Jy @ qd)
        b[n] = -jdqd_y - 2 * a * cdot - a * a * c
        sol = np.linalg.solve(A, b)
        qdd, lam = sol[:n], float(sol[n])
        p_fric = mc.trough_friction_coeff * lam * s * vx  # >= 0 when lam >= 0
        return qdd, lam, Q, p_fric

    def rhs_ground(self, t, y):
        self.nfev += 1
        q, qd, _ = self._split(y)
        qdd, lam, Q, p_fric = self._ground_solve(q, qd)
        return np.concatenate([qd, qdd, [-(Q @ qd) + p_fric]])

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def _ev_liftoff(self):
        def ev(t, y):
            q, qd, _ = self._split(y)
            return self._ground_solve(q, qd)[1]

        ev.terminal = True
        ev.direction = -1
        return ev

    def _ev_ground_strike(self):
        h = self.cfg.machine.trough_height

        def ev(t, y):
            q, _, _ = self._split(y)
            return self.model.point("projectile", q)[1] - h

        ev.terminal = True
        ev.direction = -1
        return ev

    def _ev_release(self):
        mc = self.cfg.machine
        target = math.radians(mc.release_angle_deg)
        if mc.release_mode == "velocity_angle":
            def ev(t, y):
                q, qd, _ = self._split(y)
                vx, vy = self.model.point_vel("projectile", q, qd)
                beta = math.atan2(vy, vx)
                if beta < -math.pi / 2:  # moving backward-down: treat as "behind"
                    beta = math.pi
                return beta - target

            ev.direction = -1
        elif mc.release_mode == "sling_arm_angle":
            def ev(t, y):
                q, _, _ = self._split(y)
                return self.model.sling_arm_angle(q) - target

            ev.direction = 0
        else:
            raise ValueError(f"unknown release_mode {mc.release_mode!r}")
        ev.terminal = True
        return ev

    # ------------------------------------------------------------------
    def _integrate(self, fun, t0, y0, t_end, events):
        s = self.cfg.solver
        return solve_ivp(fun, (t0, t_end), y0, method=s.method, rtol=s.rtol, atol=s.atol,
                         max_step=s.max_step, events=events, dense_output=True)

    def _sample(self, sol, t0, t1):
        dt = self.cfg.solver.output_dt
        if t1 <= t0:
            ts = np.array([t0])
        else:
            k = max(int(math.floor((t1 - t0) / dt)), 1)
            ts = np.linspace(t0, t0 + k * dt, k + 1)
            ts = ts[ts < t1 - 1e-12]
            ts = np.append(ts, t1)
        return ts, sol.sol(ts)

    def _phase_result(self, name, ts, Y, constrained: bool, nfev, status):
        n = self.n
        q, qd, W = Y[:n], Y[n:2 * n], Y[2 * n]
        m = self.model
        k = len(ts)
        ex = {key: np.empty(k) for key in (
            "T", "V", "E_mech", "energy_residual", "normal_force", "constraint_violation",
            "sling_tension", "pivot_Rx", "pivot_Ry", "proj_x", "proj_y", "proj_vx", "proj_vy",
            "cw_x", "cw_y", "tip_x", "tip_y")}
        for i, c in enumerate(self.model.coords):
            ex[c + "_ddot"] = np.empty(k)
        parts = {f"{kind}_{b}": np.empty(k) for b in m.system.body_names for kind in "TV"}
        masses = self._masses()
        gvec = np.array([0.0, -self.g])
        for j in range(k):
            qj, qdj = q[:, j], qd[:, j]
            if constrained:
                qdd, lam, _, _ = self._ground_solve(qj, qdj)
            else:
                qdd, _ = self._free_accel(qj, qdj)
                lam = 0.0
            for i, c in enumerate(self.model.coords):
                ex[c + "_ddot"][j] = qdd[i]
            ep = m.energy_parts(qj, qdj)
            for key, v in ep.items():
                parts[key][j] = v
            T = sum(v for kk, v in ep.items() if kk.startswith("T_"))
            V = sum(v for kk, v in ep.items() if kk.startswith("V_"))
            ex["T"][j], ex["V"][j], ex["E_mech"][j] = T, V, T + V
            pp = m.point("projectile", qj)
            pv = m.point_vel("projectile", qj, qdj)
            pa = m.point_acc("projectile", qj, qdj, qdd)
            tip = m.point("tip", qj)
            cw = m.point("counterweight", qj)
            ex["proj_x"][j], ex["proj_y"][j] = pp
            ex["proj_vx"][j], ex["proj_vy"][j] = pv
            ex["tip_x"][j], ex["tip_y"][j] = tip
            ex["cw_x"][j], ex["cw_y"][j] = cw
            ex["normal_force"][j] = lam
            ex["constraint_violation"][j] = (pp[1] - self.cfg.machine.trough_height) if constrained else np.nan
            # sling tension from Newton's law on the projectile
            f_contact = np.zeros(2)
            if constrained:
                mu = self.cfg.machine.trough_friction_coeff
                s = math.tanh(pv[0] / self.cfg.machine.coulomb_regularisation) if mu else 0.0
                f_contact = np.array([-mu * s * lam, lam])
            f_sling = masses["projectile"] * (pa - gvec) - f_contact
            u = (tip - pp) / self.cfg.machine.sling_length
            ex["sling_tension"][j] = f_sling @ u
            # pivot reaction on the arm: R = sum m a - sum m g - F_contact
            tot = np.zeros(2)
            for b in m.system.body_names:
                tot += masses[b] * (m.point_acc(b, qj, qdj, qdd) - gvec)
            R = tot - f_contact
            ex["pivot_Rx"][j], ex["pivot_Ry"][j] = R
        ex.update(parts)
        return PhaseResult(name, ts, q, qd, W, ex, nfev=nfev, status=status)

    def integrate_free(self, q0, qd0, t_span, t_eval=None, events=None):
        """Integrate the unconstrained machine equations from an arbitrary state.

        Used by the validation suite (pendulum benchmarks); no trough, no release.
        """
        s = self.cfg.solver
        y0 = np.concatenate([np.asarray(q0, float), np.asarray(qd0, float), [0.0]])
        return solve_ivp(self.rhs_free, t_span, y0, method=s.method, rtol=s.rtol, atol=s.atol,
                         max_step=s.max_step, t_eval=t_eval, events=events, dense_output=True)

    def angular_momentum_about_pivot(self, q, qd) -> float:
        """Total angular momentum about the main pivot (z component)."""
        m = self.model
        H = self.cfg.machine.pivot_height
        masses = self._masses()
        inertias = {"arm": self.cfg.machine.arm_inertia_com,
                    "counterweight": self.cfg.machine.cw_inertia_com, "projectile": 0.0}
        rates = {"arm": qd[m.arm_index], "projectile": 0.0}
        rates["counterweight"] = qd[1] if m.n == 3 else qd[m.arm_index]
        Lz = 0.0
        for b in m.system.body_names:
            r = m.point(b, q) - np.array([0.0, H])
            v = m.point_vel(b, q, qd)
            Lz += masses[b] * (r[0] * v[1] - r[1] * v[0]) + inertias[b] * rates[b]
        return float(Lz)

    def _masses(self):
        mc = self.cfg.machine
        return {"arm": mc.arm_mass, "counterweight": mc.cw_mass, "projectile": self.cfg.projectile.mass}

    # ------------------------------------------------------------------
    def run(self) -> SimulationResult:
        cfg = self.cfg
        m = self.model
        s = cfg.solver
        q0, qd0 = m.initial_state()
        y = np.concatenate([q0, qd0, [0.0]])
        E0 = m.kinetic(q0, qd0) + m.potential(q0)
        t = 0.0
        phases: list[PhaseResult] = []
        events: dict[str, float] = {}
        outcome = "timeout"
        t_end = s.t_max_machine

        # ---- phase 1: ground / trough -------------------------------------------
        lam0 = self._ground_solve(q0, qd0)[1]
        if lam0 > 0:
            self.nfev = 0
            sol = self._integrate(self.rhs_ground, t, y, t_end, [self._ev_liftoff()])
            t1 = float(sol.t[-1])
            ts, Y = self._sample(sol, t, t1)
            phases.append(self._phase_result("ground", ts, Y, True, self.nfev, sol.message))
            if sol.status == 1 and len(sol.t_events[0]):
                events["liftoff"] = t1
                y = sol.y_events[0][0].copy()
                t = t1
            else:
                outcome = "no_liftoff"
                return self._finish(phases, outcome, events, None, E0)
        else:
            events["liftoff"] = 0.0

        # ---- phase 2: free swing ----------------------------------------------
        self.nfev = 0
        evs = [self._ev_release(), self._ev_ground_strike()]
        sol = self._integrate(self.rhs_free, t, y, t_end, evs)
        t2 = float(sol.t[-1])
        ts, Y = self._sample(sol, t, t2)
        phases.append(self._phase_result("swing", ts, Y, False, self.nfev, sol.message))
        release = None
        if sol.status == 1 and len(sol.t_events[0]):
            outcome = "released"
            events["release"] = t2
            yr = sol.y_events[0][0]
            q, qd, _ = self._split(yr)
            pos = m.point("projectile", q)
            vel = m.point_vel("projectile", q, qd)
            release = {
                "time": t2,
                "x": float(pos[0]), "y": float(pos[1]),
                "vx": float(vel[0]), "vy": float(vel[1]),
                "speed": float(np.hypot(*vel)),
                "angle_deg": math.degrees(math.atan2(vel[1], vel[0])),
                "sling_arm_angle_deg": math.degrees(m.sling_arm_angle(q)),
                "arm_angle_deg": math.degrees(q[m.arm_index]),
            }
            if vel[0] <= 0 or vel[1] <= 0:
                self.warnings.append("Release occurred with a non forward-upward velocity; "
                                     "release criterion is probably mis-set for this geometry.")
        elif sol.status == 1 and len(sol.t_events[1]):
            outcome = "ground_strike"
            events["ground_strike"] = t2
        return self._finish(phases, outcome, events, release, E0)

    # ------------------------------------------------------------------
    def _finish(self, phases, outcome, events, release, E0):
        cfg = self.cfg
        m = self.model
        flight = None
        if release is not None:
            flight = simulate_flight(
                release["x"], release["y"], release["vx"], release["vy"],
                cfg.projectile, cfg.environment, cfg.solver,
            )
            events["landing"] = release["time"] + flight.flight_time

        mp = cfg.projectile.mass
        Mcw = cfg.machine.cw_mass
        h_drop = m.counterweight_max_drop()
        E_avail = Mcw * self.g * h_drop
        # energy residuals
        all_res = []
        for ph in phases:
            res = ph.extras["E_mech"] + ph.W - E0
            ph.extras["energy_residual"] = res
            all_res.append(res)
        res = np.concatenate(all_res) if all_res else np.array([0.0])
        max_res = float(np.max(np.abs(res)))
        cv = [np.nanmax(np.abs(ph.extras["constraint_violation"])) for ph in phases if ph.name == "ground"]
        min_tension = min(float(np.min(ph.extras["sling_tension"])) for ph in phases)
        max_pivot = max(float(np.max(np.hypot(ph.extras["pivot_Rx"], ph.extras["pivot_Ry"]))) for ph in phases)

        warnings = list(self.warnings)
        rel_res = max_res / max(E_avail, 1e-300)
        if rel_res > 1e-6:
            warnings.append(f"Energy balance residual {rel_res:.2e} of available energy exceeds 1e-6: "
                            "tighten solver tolerances.")
        if min_tension < 0:
            warnings.append(f"Sling tension became negative ({min_tension:.3g} N): a real sling would go "
                            "slack; the rigid-sling model is not valid over that interval.")
        if outcome != "released":
            warnings.append(f"No release: outcome '{outcome}'.")

        metrics: dict[str, float] = {}
        energy: dict[str, float] = {"E0": E0, "counterweight_available": E_avail,
                                    "counterweight_max_drop_m": h_drop}
        if release is not None:
            last = phases[-1]
            ke_p = 0.5 * mp * release["speed"] ** 2
            # end-of-machine-phase energy split
            for key, arr in last.extras.items():
                if key[:2] in ("T_", "V_"):
                    energy[f"{key}_at_release"] = float(arr[-1])
            energy["dissipated_machine"] = float(last.W[-1])
            energy["projectile_KE_at_release"] = ke_p
            V_drop = E0 - (last.extras["V"][-1])
            metrics.update({
                "release_time": release["time"],
                "release_height": release["y"],
                "release_speed": release["speed"],
                "release_angle_deg": release["angle_deg"],
                "range_from_pivot": flight.x_land,
                "range_from_release": flight.x_land - release["x"],
                "max_height": max(flight.y_max, float(np.max(np.concatenate([p.extras["proj_y"] for p in phases])))),
                "flight_time": flight.flight_time,
                # efficiency definitions: docs/mathematical_specification.md section 6
                "efficiency_vs_available": ke_p / E_avail,
                "efficiency_vs_released": ke_p / V_drop if V_drop > 0 else float("nan"),
                "range_efficiency": flight.x_land / (2 * Mcw * h_drop / mp),
            })
            energy["dissipated_flight_drag"] = flight.W_drag
        diagnostics = {
            "max_energy_residual_J": max_res,
            "max_energy_residual_rel": rel_res,
            "max_constraint_violation_m": float(max(cv)) if cv else 0.0,
            "min_sling_tension_N": min_tension,
            "max_pivot_load_N": max_pivot,
            "nfev": {ph.name: ph.nfev for ph in phases},
            "solver": {"method": cfg.solver.method, "rtol": cfg.solver.rtol, "atol": cfg.solver.atol},
        }
        return SimulationResult(
            config=cfg.to_dict(), model_name=m.name, coords=m.coords, phases=phases,
            outcome=outcome, events=events, release=release, flight=flight, metrics=metrics,
            energy=energy, diagnostics=diagnostics, warnings=warnings, assumptions=ASSUMPTIONS,
        )


ASSUMPTIONS = [
    "Planar (2-D) motion; frame is rigid and fixed to the ground (no rocking, sliding or wheels).",
    "Arm and counterweight are rigid bodies; no structural deformation or vibration.",
    "Sling is massless and inextensible and is assumed to stay taut (checked: see min sling tension).",
    "Projectile is a point mass; no aerodynamic forces act during the machine phases.",
    "Trough is a flat horizontal surface; pouch contact is frictionless unless trough_friction_coeff > 0.",
    "Friction torques are viscous and/or constant-magnitude Coulomb (tanh-regularised), not load-dependent.",
    "Release is instantaneous when the release criterion is met; the release mechanism adds no impulse.",
    "Post-release motion of the machine is not simulated.",
    "Results are virtual-model predictions only and do not certify any real machine as safe.",
]


def simulate(cfg: SimulationConfig | None = None) -> SimulationResult:
    """Convenience wrapper: run one throw with ``cfg`` (defaults if None)."""
    return Simulator(cfg or SimulationConfig()).run()
