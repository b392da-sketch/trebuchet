"""Plain-text performance report with confidence assessment (spec sections 7, 14)."""
from __future__ import annotations

from .engine import SimulationResult

CLASS_TAGS = {
    "principle": "[established physical principle]",
    "simulation": "[simulation-derived observation]",
    "empirical": "[empirical engineering approximation]",
    "uncertain": "[uncertain or unvalidated assumption]",
}


def confidence(r: SimulationResult) -> tuple[str, list[str]]:
    """Numerical confidence only. Physical confidence is bounded by the model
    assumptions, which are always listed and are never upgraded here."""
    reasons = []
    level = "high (numerical)"
    if r.diagnostics["max_energy_residual_rel"] > 1e-6:
        level = "low"
        reasons.append("energy balance residual above 1e-6")
    if r.diagnostics["min_sling_tension_N"] < 0:
        level = "low"
        reasons.append("rigid-sling assumption violated (negative tension)")
    if r.outcome != "released":
        level = "none"
        reasons.append(f"throw did not complete ({r.outcome})")
    reasons.append("physical accuracy not yet validated against published or measured trebuchet data")
    return level, reasons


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
                 "release_angle_deg": "deg", "range_from_pivot": "m", "range_from_release": "m",
                 "max_height": "m", "flight_time": "s"}
        for k, v in r.metrics.items():
            w(f"  {k:<26s} {float(v):12.6g} {units.get(k, '')}")
    w("Energy budget (J):")
    for k, v in r.energy.items():
        w(f"  {k:<34s} {float(v):12.6g}")
    d = r.diagnostics
    w("Numerical diagnostics:")
    w(f"  solver {d['solver']}")
    w(f"  max energy-balance residual   {d['max_energy_residual_J']:.3e} J "
      f"({d['max_energy_residual_rel']:.2e} of available)")
    w(f"  max trough constraint drift   {d['max_constraint_violation_m']:.3e} m")
    w(f"  min sling tension             {d['min_sling_tension_N']:.4g} N")
    w(f"  max main-pivot load           {d['max_pivot_load_N']:.4g} N (machine phases)")
    level, reasons = confidence(r)
    w(f"Confidence: {level}")
    for s in reasons:
        w(f"  - {s}")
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
