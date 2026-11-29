# Validation record (Phases 2-4)

Run: `pytest` (50 tests, about 7 s on one core). All tests are deterministic.
Status at trebsim 0.1.0: **50 / 50 pass.**

What this validates: that the engine solves the stated mathematical model
correctly (verification). What it does **not** yet validate: that the model
matches real trebuchets (validation against published dynamics research and
measured low-energy throws, still open; see the end of this file). Until then
reports state "high (numerical)" confidence at most.

## Acceptance criteria

| ID | Criterion | Threshold | Test |
|---|---|---|---|
| A1 | Analytical references correct (series, known values, ODE residuals) | rel 1e-7 to 1e-15 | `test_analytical.py` |
| V1 | Simple pendulum period, amplitudes 1-150 deg, vs elliptic-integral solution | rel 1e-9 | `test_simple_pendulum_period` |
| V2 | Physical pendulum period, 5-120 deg | rel 1e-9 | `test_physical_pendulum_period` |
| V3 | Hinged engine vs independent hand-derived compound double pendulum, large amplitude, 3 s | 1e-7 rad | `test_hinged_engine_matches_independent_double_pendulum` |
| V4 | Double-pendulum normal-mode periods | rel 1e-6 | `test_double_pendulum_normal_mode_frequencies` |
| V5 | SymPy mass matrix = textbook mass matrix (symbolic identity) | exact | `test_symbolic_mass_matrix_matches_hand_derivation` |
| V6 | Mass matrix symmetric positive definite (50 random states, both models) | - | `test_mass_matrix_symmetric_positive_definite` |
| C1 | Energy conserved in frictionless throws (both models) | rel 1e-8 | `test_energy_conserved_without_losses` |
| C2 | Energy balance T+V+W=E0 closes with all losses on; W non-decreasing | rel 1e-8 | `test_energy_balance_closes_with_losses` |
| C3 | Angular momentum about pivot conserved for g = 0 | rel 1e-9 | `test_angular_momentum_conserved_without_gravity` |
| C4 | Hinge friction is internal (conserves angular momentum, dissipates energy) | rel 1e-9 | `test_hinge_friction_is_internal` |
| C5 | Computed pivot load = finite-difference dP/dt (Newton's 2nd law, independent path) | 0.2 % of peak | `test_pivot_reaction_equals_rate_of_change_of_momentum` |
| C6 | Trough constraint drift; normal force positive until lift-off and zero at it | 1e-8 m | `test_trough_constraint_and_liftoff` |
| B1 | Vacuum flight vs closed form (4 release states incl. downward) | rel 1e-10 | `test_vacuum_matches_closed_form` |
| B2 | Quadratic-drag vertical fall vs tanh solution | rel 1e-9 | `test_quadratic_drag_vertical_fall` |
| B3 | Quadratic-drag horizontal motion vs closed form | rel 1e-10 | `test_quadratic_drag_horizontal_without_gravity` |
| B4 | Wind obeys Galilean invariance | 1e-10 | `test_wind_is_galilean` |
| N1 | Tolerance convergence of range (monotone; error < 1e-9 at rtol 1e-11) | see table | `test_tolerance_convergence` |
| N2 | Independent integrators agree (DOP853, RK45, Radau, LSODA) | rel 1e-6 | `test_solver_independence` |
| N3 | Bitwise determinism; JSON round trip reproduces results exactly | exact | `test_deterministic_bitwise`, `test_json_round_trip_reproduces_result` |
| S1 | Froude similarity: s = 3 scaling gives range x s, time and speed x sqrt(s) | rel 1e-8 | `test_geometric_similarity_scaling` |
| S2 | Uniform mass scaling leaves the throw unchanged | rel 1e-8 | `test_uniform_mass_scaling_invariance` |

Mutation checks done while writing the suite: halving the Coriolis term in
the symbolic derivation fails V3; reversing the sign of the hinge reaction
torque fails C4. (C1 and C2 alone would not have caught the second one, which
is why C4 exists.)

## Convergence of the default throw (hinged, frictionless, vacuum)

Reference: rtol 1e-13, range 27.415843209750 m.

| rtol | range (m) | rel. error | max energy residual (of available) | RHS evaluations |
|---|---|---|---|---|
| 1e-5 | 27.41583138 | 4.3e-7 | 2.0e-6 | 301 |
| 1e-7 | 27.41584443 | 4.5e-8 | 3.7e-7 | 403 |
| 1e-9 | 27.41584318 | 1.2e-9 | 5.2e-9 | 655 |
| 1e-11 | 27.41584321 | 4.3e-12 | 1.6e-11 | 1033 |

Numerical error is negligible next to modelling error at the default
tolerance (rtol 1e-10). The energy residual tracks the actual error and is a
usable live indicator; the engine warns above 1e-6.

## Open validation items

* **Published trebuchet dynamics research.** Reproduce reported results for
  hinged/fixed counterweight machines (e.g. the analyses listed in
  `bibliography.md`) with their exact parameters. Needs the papers' parameter
  tables; not done from memory to avoid fabricated agreement.
* **Measured low-energy throws.** A small tabletop machine with measured
  geometry, masses and high-speed video of release speed/angle would let us
  quantify modelling error (expected sources: sling stretch and mass, friction,
  release-pin dynamics, frame compliance).
* **Rigid-body benchmark beyond pendulums** (e.g. a published multibody
  benchmark) once the floating-arm / wheeled models introduce new constraints.
