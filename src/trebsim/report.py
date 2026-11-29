"""Plain-text performance report with confidence assessment (spec sections 7, 14)."""
from __future__ import annotations

from .engine import SimulationResult


def confidence(r: SimulationResult) -> dict[str, object]:
    """Evidence-based confidence statement, on two separate axes.

    * numerical: how well the equations of the model were solved for *this*
      run. Passing diagnostics (energy balance, constraint drift) are necessary
      but not sufficient: an energy-preserving error such as a timing error
      goes undetected. A numerical error *estimate* exists only when the run
      was repeated at tighter tolerance (``simulate(..., check_convergence=True)``).
    * physical: how well the model represents a real machine. Not validated
      yet for any configuration, so this never rises above "unvalidated".
    """
    d = r.diagnostics
    problems = []
    if r.outcome != "released":
        problems.append(f"throw did not complete ({r.outcome})")
    if d["max_energy_residual_rel"] > 1e-6:
        problems.append(f"energy balance residual {d['max_energy_residual_rel']:.1e} of available energy (> 1e-6)")
    if d.get("max_constraint_violation_m", 0.0) > 1e-6:
        problems.append("trough constraint drift above 1e-6 m")
    conv = d.get("convergence")
    if conv is not None and not conv["outcome_matches"]:
        problems.append("outcome changes at tighter tolerance")

    if problems:
        numerical = "failed checks"
        detail = "; ".join(problems)
    elif conv is None:
        numerical = "diagnostics passed, error not estimated"
        detail = ("energy balance and constraint checks passed; no per-run error estimate "
                  "(run with check_convergence=True to get one)")
    else:
        numerical = "error estimated"
        detail = (f"largest relative change in key results at {conv['factor']:g}x tighter tolerance: "
                  f"{conv['max_rel_diff']:.1e}")

    validity = []
    if d["min_sling_tension_N"] < 0:
        validity.append("rigid-sling assumption violated (negative tension) during the throw")
    physical_detail = ("model accuracy has not been validated against published or measured trebuchet "
                       "data for any configuration")
    return {"numerical": numerical, "numerical_detail": detail, "physical": "unvalidated",
            "physical_detail": physical_detail, "model_validity_flags": validity}


def text_report(r: SimulationResult) -> str:
    L = []
    w = L.append
    w(f"TREBSIM REPORT - {r.model_name}")
    w("Virtual model prediction only. Not a safety or construction certification.")
    w(f"Outcome: {r.outcome}")
    for k, v in r.events.items():
        w(f"  event {k:<14s} t = {v:.6f} s")
    if r.metrics:
        w("Performance (configured virtual machine):")
        units = {"release_time": "s", "release_height": "m", "release_speed": "m/s",
                 "release_angle_deg": "deg", "range_from_origin": "m", "range_from_release": "m",
                 "max_height": "m", "flight_time": "s"}
        for k, v in r.metrics.items():
            w(f"  {k:<26s} {float(v):12.6g} {units.get(k, '')}")
    w("Energy budget (J unless noted):")
    for k, v in r.energy.items():
        w(f"  {k:<34s} {v}" if isinstance(v, str) else f"  {k:<34s} {float(v):12.6g}")
    d = r.diagnostics
    w("Numerical diagnostics:")
    w(f"  solver {d['solver']}")
    w(f"  max energy-balance residual   {d['max_energy_residual_J']:.3e} J "
      f"({d['max_energy_residual_rel']:.2e} of available)")
    w(f"  max trough constraint drift   {d['max_constraint_violation_m']:.3e} m")
    w(f"  min sling tension             {d['min_sling_tension_N']:.4g} N")
    w(f"  max support load              {d['max_support_load_N']:.4g} N (machine phases)")
    c = confidence(r)
    w("Confidence:")
    w(f"  numerical: {c['numerical']} - {c['numerical_detail']}")
    w(f"  physical:  {c['physical']} - {c['physical_detail']}")
    for s in c["model_validity_flags"]:
        w(f"  ! {s}")
    if r.warnings:
        w("Warnings:")
        for s in r.warnings:
            w(f"  ! {s}")
    w("Model assumptions:")
    for s in r.assumptions:
        w(f"  - {s}")
    prov = r.config["machine"]["provenance"]
    n_def = sum(1 for v in prov.values() if v == "default")
    w(f"Input provenance: {n_def}/{len(prov)} machine parameters are arbitrary defaults.")
    return "\n".join(L)
