"""Control cascade: stabilizes with the actuator (lag+saturation) in the loop."""
import numpy as np

from sim.control import Controller
from sim.dynamics import State, VehicleParams, simulate


def test_attitude_recovery_from_tilt():
    """Attitude hover (no position hold): from 4° to <1° with τ_servo=45 ms."""
    p = VehicleParams()
    ctrl = Controller(p, p_ref=None, servo_tau=0.045)
    s0 = State.tilted(tilt_deg=4.0, azimuth_deg=45)
    hist = simulate(s0, ctrl.update, p, t_end=3.0, dt=5e-4)
    assert hist["tilt_deg"][-1] < 1.0
    assert hist["tilt_deg"].max() < 8.0


def test_position_hold_from_tilt():
    """Position hold with the control point at the CG (F1): contained."""
    p = VehicleParams()
    ctrl = Controller(p, p_ref=np.array([0.0, 0.0, 1.0]), servo_tau=0.045)
    s0 = State.tilted(tilt_deg=5.0, azimuth_deg=135)
    hist = simulate(s0, ctrl.update, p, t_end=4.0, dt=5e-4)
    drift = np.linalg.norm(hist["pos"][:, :2], axis=1)
    assert hist["tilt_deg"][-1] < 2.0
    assert drift[-1] < 0.20
    assert drift.max() < 0.80
