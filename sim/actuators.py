"""DARDO-1 — actuator models.

The servo is NOT instantaneous. Measured reference for a 3D-printed gimbal with
cheap servos: ~44.5 ms mean response (arXiv:2509.00061). The README budgets
40-60 ms effective until the test stand (F0) says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ServoModel:
    """Gimbal servo: first-order lag + rate saturation + limit."""

    tau: float = 0.045                    # s (44.5 ms measured; 40-60 ms range)
    rate_max: float = np.deg2rad(300.0)   # effective rad/s under load
    limit: float = np.deg2rad(5.0)        # gimbal mechanical limit
    state: float = 0.0                    # current angle [rad]

    def update(self, cmd: float, dt: float) -> float:
        target = float(np.clip(cmd, -self.limit, self.limit))
        error = target - self.state
        # first-order step, bounded by the rate AND by the error itself (no overshoot)
        step_ = float(np.clip(error * dt / self.tau, -self.rate_max * dt, self.rate_max * dt))
        self.state += float(np.clip(step_, -abs(error), abs(error)))
        return self.state


@dataclass
class ThrustModel:
    """Placeholder thrust curve until test-stand calibration (F0).

    T = Tmax · throttle · (V/Vnom)^1.5, clipped to [0, Tmax].
    When the real curve exists (thrust vs throttle vs voltage), replace
    ``__call__`` with an interpolation of the test-stand table.
    """

    t_max: float = 19.0     # N ≈ 1.94 kgf @ 6S nominal (to calibrate in F0)
    v_nom: float = 25.2     # V, 6S nominal

    def __call__(self, throttle: float, voltage: float | None = None) -> float:
        v = self.v_nom if voltage is None else max(voltage, 0.0)
        sag = (v / self.v_nom) ** 1.5
        return self.t_max * float(np.clip(throttle, 0.0, 1.0)) * sag

    def clip(self, thrust_cmd: float) -> float:
        return float(np.clip(thrust_cmd, 0.0, self.t_max))
