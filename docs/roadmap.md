# Roadmap

Phases follow spec section 17. Each phase ships with documented acceptance
criteria and tests before the next begins.

| Phase | Status |
|---|---|
| 1. Mathematical specification | Done for hinged and fixed counterweight (`mathematical_specification.md`) |
| 2. Analytical reference models | Done (`src/trebsim/analytical.py`) |
| 3. Core multibody engine | Done for hinged and fixed counterweight with sling, trough, release events, losses, diagnostics |
| 4. Numerical validation | Verification done (80 tests). Siano (2006) reproduced, with two cases unresolved. Validation against measured data still open |
| 5. Projectile aerodynamics | Next. Constant-Cd quadratic drag and wind already in place as baseline |
| 6-12 | Not started. GUI deliberately deferred until the engine is validated |

## Proposed next steps
1. Phase 4b: done for Siano (2006). Next, investigate the unexplained "+sliding" discrepancy and add a second source (e.g. Denny 2005).
2. Phase 5: Reynolds-dependent sphere drag, ISA atmosphere (temperature, pressure, altitude), drag during the swing phase, non-spherical projectiles with explicit uncertainty, and a deformable water-balloon model with rupture flagged as uncalibrated.
3. Engine extensions in parallel with 5: sling with mass and elasticity (slack detection becomes real dynamics), load-dependent bearing friction, then the next machine types (floating arm, wheeled base, traction) as separate models.
