import numpy as np

from sim.actuators import ServoModel, ThrustModel


def test_servo_first_order_response():
    """Without rate saturation, after t=τ the servo has traveled ~63 % of the step."""
    servo = ServoModel(tau=0.045, rate_max=np.deg2rad(1e6), limit=np.deg2rad(10))
    dt, cmd = 1e-3, np.deg2rad(5)
    n = int(0.045 / dt)
    for _ in range(n):
        servo.update(cmd, dt)
    frac = servo.state / cmd
    assert 0.60 < frac < 0.66


def test_servo_rate_saturation():
    servo = ServoModel(tau=0.001, rate_max=np.deg2rad(100), limit=np.deg2rad(20))
    servo.update(np.deg2rad(20), 0.01)
    assert servo.state <= np.deg2rad(100) * 0.01 + 1e-12


def test_servo_respects_limit():
    servo = ServoModel(limit=np.deg2rad(5), rate_max=np.deg2rad(1e6))
    servo.update(np.deg2rad(60), 1.0)
    assert servo.state == np.deg2rad(5)


def test_thrust_voltage_sag():
    tm = ThrustModel(t_max=19.0)
    assert tm(1.0, voltage=21.0) < tm(1.0, voltage=25.2)
    assert 0 < tm(1.0, voltage=21.0) < 19.0
