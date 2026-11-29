# Validation record (Phases 2-4)

Run: `pytest` (71 tests, about 11 s on one core).
Status at trebsim 0.1.0: **71 / 71 pass** (local run, Python 3.13, SciPy 1.18.1, and in CI).

**Scope.** These tests are *verification*: they check that the engine solves
the stated model equations correctly, on the specific cases listed. They are
not *validation*, meaning evidence that the model matches real trebuchets.
No validation against published or measured data has been done yet (see the
end of this file). For that reason a report's physical confidence is always
"unvalidated". Its numerical confidence states only what was checked for that
run (see "Confidence labels" below).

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
| C5 | Computed support load = finite-difference dP/dt (Newton's 2nd law, independent path) | 0.2 % of peak | `test_pivot_reaction_equals_rate_of_change_of_momentum` |
| C6 | Trough constraint drift; normal force positive until lift-off and zero at it | 1e-8 m | `test_trough_constraint_and_liftoff` |
| B1 | Vacuum flight vs closed form (4 release states incl. downward) | rel 1e-10 | `test_vacuum_matches_closed_form` |
| B2 | Quadratic-drag vertical fall vs tanh solution | rel 1e-9 | `test_quadratic_drag_vertical_fall` |
| B3 | Quadratic-drag horizontal motion vs closed form | rel 1e-10 | `test_quadratic_drag_horizontal_without_gravity` |
| B4 | Wind obeys Galilean invariance | 1e-10 | `test_wind_is_galilean` |
| N1 | Range error within 100 x rtol for rtol 1e-4 ... 1e-11 (default machine only; no monotonicity claimed) | see table | `test_tolerance_convergence` |
| N1b | Per-run error estimate (`check_convergence=True`) within a factor of 2 of the true error, same sweep (default machine only) | factor 2 | `test_per_run_error_estimate_is_reliable` |
| N2 | Independent integrators agree (DOP853, RK45, Radau, LSODA) | rel 1e-6 | `test_solver_independence` |
| N3 | Bitwise determinism: every field of the result (phases, timestamps, extras, events, release, flight, diagnostics, convergence check) identical across runs, for a lossless hinged and a lossy fixed machine; JSON round trip reproduces the full result | exact | `test_deterministic_bitwise`, `test_json_round_trip_reproduces_result` |
| N3b | The identity check itself detects a 1e-15 timestamp change and an extra phase | - | `test_identity_check_detects_differences` |
| R1 | Confidence labels follow the evidence (no estimate without a convergence check; failed checks reported) | - | `test_confidence_reflects_evidence` |
| M1 | Engine depends only on the model contract: a mock model with renamed bodies and points, no counterweight and reversed coordinate order reproduces the fixed-counterweight throw (with and without losses) | rel 1e-9 | `test_engine_uses_only_the_contract` |
| M2 | Contract violations (missing projectile body, undefined tracked point) are rejected | - | `test_contract_violations_are_rejected` |
| S1 | Froude similarity: s = 3 scaling gives range x s, time and speed x sqrt(s) | rel 1e-8 | `test_geometric_similarity_scaling` |
| S2 | Uniform mass scaling leaves the throw unchanged | rel 1e-8 | `test_uniform_mass_scaling_invariance` |

Mutation checks done while writing the suite (run by hand, not part of CI): halving the Coriolis term in
the symbolic derivation fails V3; reversing the sign of the hinge reaction
torque fails C4. (C1 and C2 alone would not have caught the second one, which
is why C4 exists.)

## Convergence of the default throw (hinged, frictionless, vacuum)

Reference: rtol 1e-13, range 27.415843209750 m. "Estimate" is the per-run
estimate from re-running at 100x tighter tolerance.

| rtol | range (m) | true rel. error | estimate | max energy residual (of available) | RHS evaluations |
|---|---|---|---|---|---|
| 1e-4 | 27.4157192743 | 4.5e-6 | 4.6e-6 | 1.9e-5 | 259 |
| 1e-5 | 27.4158313818 | 4.3e-7 | 4.8e-7 | 2.0e-6 | 301 |
| 1e-6 | 27.4158447749 | 5.7e-8 | 9.1e-8 | 3.9e-7 | 358 |
| 1e-7 | 27.4158444306 | 4.5e-8 | 4.6e-8 | 3.7e-7 | 403 |
| 1e-8 | 27.4158422860 | 3.4e-8 | 3.4e-8 | 1.1e-7 | 502 |
| 1e-9 | 27.4158431763 | 1.2e-9 | 1.2e-9 | 5.2e-9 | 655 |
| 1e-10 | 27.4158432082 | 5.5e-11 | 5.5e-11 | 2.4e-10 | 790 |
| 1e-11 | 27.4158432096 | 4.3e-12 | 4.3e-12 | 1.6e-11 | 1033 |

What this shows, and what it does not:

* It covers **one configuration**. It does not show that the same accuracy
  holds for other geometries, losses or release settings.
* Convergence is **not monotone**: the error plateaus near 4e-8 between rtol
  1e-6 and 1e-8. Earlier wording that implied smooth convergence was based
  on a subset of these rows and has been withdrawn.
* In this case the energy residual was of the same order as the true error,
  or larger. That is an observation about this case, not a guarantee. The
  energy residual cannot detect errors that conserve energy, such as a timing
  or event-location error, so it is a necessary check but **not an error
  estimate**. An earlier version of this document called it a live indicator
  of actual error. That claim was not supported and has been withdrawn.
* The earlier statement that numerical error is negligible next to modelling
  error has also been withdrawn: modelling error has not been measured, so no
  comparison can be made.

## Confidence labels

`trebsim.report.confidence()` reports two independent axes:

| Axis | Values | Evidence required |
|---|---|---|
| numerical | `failed checks` | outcome other than release, energy residual > 1e-6 of available energy, constraint drift > 1e-6 m, or outcome changes at tighter tolerance |
| | `diagnostics passed, error not estimated` | the checks above pass; no per-run error estimate was made |
| | `error estimated` | the checks pass **and** the run was repeated at 100x tighter tolerance; the label reports the largest relative change in range, release speed, release time and apex height |
| physical | `unvalidated` | always, until a validation study exists |

Model-validity flags (currently: negative sling tension) are listed
separately, because they mean the model's own assumptions broke down. That
is a different issue from numerical accuracy.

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
