# trebuchet

`trebsim` is a scientific trebuchet dynamics engine in Python (NumPy, SciPy,
SymPy). It is the engine for a virtual trebuchet laboratory, and the
interface will be built on top of it once it has been validated.

> Educational, low-energy virtual model. A simulated throw is a prediction of
> an idealised model. It does not certify that any real machine is safe, and
> nothing here is a construction recommendation.

## Status (0.1.0)
* Models: hinged-counterweight and fixed-counterweight trebuchets with a sling (trough, lift-off, swing, release, flight).
* Equations of motion derived symbolically with Lagrange's equations. Adaptive integrators with event detection and user-set tolerances. Energy-balance, constraint-drift and sling-tension diagnostics.
* 50 automated verification tests: pendulums, an independent double pendulum, conservation laws, closed-form ballistics, convergence, solver independence, determinism and similarity scaling.

## Quick start
```bash
pip install -e .[test]
pytest
python examples/demo_throw.py examples/default_config.json timeline.csv
```
```python
from trebsim import SimulationConfig, MachineConfig, simulate
from trebsim.report import text_report
r = simulate(SimulationConfig(machine=MachineConfig(cw_mass=2.5)))
print(r.metrics["range_from_pivot"]); print(text_report(r))
```

## Documentation
* [Mathematical specification](docs/mathematical_specification.md)
* [Validation record and acceptance criteria](docs/validation.md)
* [Bibliography](docs/bibliography.md)
* [Roadmap](docs/roadmap.md)
