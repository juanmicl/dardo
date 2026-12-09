"""Validation of the 6DOF dynamics — the project's 'physics doesn't lie'.

Run with: uv run pytest
"""
import numpy as np

from sim.dynamics import (
    ControlInput,
    State,
    VehicleParams,
    derivative,
    simulate,
    thrust_direction,
    total_energy,
    angular_momentum_world,
)


def ballistic_params() -> VehicleParams:
    return VehicleParams(mass=0.78, drag_cd_a=None)


def test_quaternion_norm_preserved():
    p = ballistic_params()
    s0 = State.tilted(tilt_deg=10, azimuth_deg=30)
    s0.omega = np.array([0.8, -1.5, 3.0])
    hist = simulate(s0, lambda s, dt: ControlInput(), p, t_end=3.0, dt=1e-3)
    assert np.allclose(np.linalg.norm(hist["q"], axis=1), 1.0, atol=1e-9)


def test_energy_conserved_ballistic():
    p = ballistic_params()
    s0 = State.tilted(tilt_deg=5, azimuth_deg=90)
    s0.vel = np.array([5.0, -2.0, 12.0])
    s0.omega = np.array([0.5, -1.2, 4.0])
    hist = simulate(s0, lambda s, dt: ControlInput(), p, t_end=2.0, dt=1e-3)
    e0 = total_energy(s0, p)
    ef = total_energy(hist["final"], p)
    assert abs(ef - e0) / e0 < 1e-8


def test_angular_momentum_world_conserved():
    """With no external torques (zero thrust, no aero), world L is constant."""
    p = ballistic_params()
    s0 = State.tilted(tilt_deg=20, azimuth_deg=0)
    s0.vel = np.array([3.0, 4.0, 5.0])
    s0.omega = np.array([1.0, 2.0, -3.0])
    hist = simulate(s0, lambda s, dt: ControlInput(), p, t_end=2.0, dt=1e-3)
    L0 = angular_momentum_world(s0, p)
    Lf = angular_momentum_world(hist["final"], p)
    assert np.linalg.norm(Lf - L0) / np.linalg.norm(L0) < 1e-8


def test_thrust_through_cg_pure_translation():
    """With arm=0 and neutral gimbal, thrust generates no torque: exact hover is preserved."""
    p = VehicleParams(mass=0.78, thrust_arm=0.0)
    s0 = State.hover(altitude=1.0)
    hover_input = lambda s, dt: ControlInput(thrust=0.78 * 9.81)
    hist = simulate(s0, hover_input, p, t_end=2.0, dt=1e-3)
    assert np.linalg.norm(hist["final"].omega) < 1e-9
    assert abs(hist["final"].pos[2] - 1.0) < 1e-6
    assert np.linalg.norm(hist["final"].pos[:2]) < 1e-9


def test_gimbal_moment_sign():
    """δp>0 → +x body thrust and negative torque about e_y;
    δy>0 → −y body thrust and negative torque about e_x (t̂_y = −cp·sin δy)."""
    p = VehicleParams()
    s = State.hover()
    t1 = thrust_direction(0.05, 0.0)
    _, _, _, w1 = derivative(s, ControlInput(thrust=10.0, delta_pitch=0.05), p)
    assert t1[0] > 0 and w1[1] < 0
    t2 = thrust_direction(0.0, 0.05)
    _, _, _, w2 = derivative(s, ControlInput(thrust=10.0, delta_yaw=0.05), p)
    assert t2[1] < 0 and w2[0] < 0


def test_divergence_timescale_matches_readme():
    """Inverted pendulum while holding position (vertical thrust in world):
    tau_div = sqrt(I_t/(m·g·arm)) ∈ [~140, ~275] ms across the BOM range."""
    p = VehicleParams()
    I_t = p.inertia_diag[0]
    for arm in (0.04, 0.08, 0.15):
        tau_div = np.sqrt(I_t / (p.mass * 9.81 * arm))
        assert 0.10 < tau_div < 0.30
