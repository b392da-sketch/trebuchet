"""Geometry shared by the fixed-frame counterweight models (hinged and fixed).

These are machine-specific facts, kept here rather than in the engine: a
fixed main pivot at (0, H), a counterweight as the energy source, and the
arm/sling angles as generalised coordinates at model-defined indices.
"""
from __future__ import annotations

import numpy as np


class FixedPivotCounterweightMixin:
    tracked_points = ("tip", "hinge", "counterweight")
    #: indices of the arm and sling angles in q (model-specific)
    _arm_index = 0
    _sling_index = 1

    def sling_length(self):
        return self.cfg.machine.sling_length

    def trough_height(self):
        return self.cfg.machine.trough_height

    def sling_arm_angle(self, q):
        return float(q[self._sling_index] - q[self._arm_index])

    def support_point(self, q):
        return np.array([0.0, self.cfg.machine.pivot_height])

    def available_energy(self):
        h = self.counterweight_max_drop()
        M = self.body_masses["counterweight"]
        return M * self.cfg.environment.gravity * h, (
            "counterweight weight x largest possible fall of its centre of mass")

    def energy_reference(self):
        return {"counterweight_max_drop_m": self.counterweight_max_drop()}

    @property
    def assumptions(self):
        return [
            "Frame is rigid and fixed to the ground; main pivot does not move (no rocking, sliding or wheels).",
            "Arm and counterweight are rigid bodies; no structural deformation or vibration.",
        ]
