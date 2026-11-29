"""Run the default low-energy tabletop machine and print the report.

    python examples/demo_throw.py [config.json] [out.csv]
"""
import sys

from trebsim import SimulationConfig, simulate
from trebsim.report import text_report

cfg = SimulationConfig.from_json(open(sys.argv[1]).read()) if len(sys.argv) > 1 else SimulationConfig()
res = simulate(cfg)
print(text_report(res))
if len(sys.argv) > 2:
    res.to_csv(sys.argv[2])
    print(f"timeline written to {sys.argv[2]}")
