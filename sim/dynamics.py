"""DARDO-1 — 6DOF rigid-body dynamics, motor down.

Conventions
------------
- World: ENU, z up; gravity ``-G0 * e_z``.
- Body: origin at the CG; body ``e_z`` = longitudinal axis (toward the nose).
  Thrust is applied in the gimbal plane, at ``-thrust_arm`` along body e_z
  (motor BELOW the CG — rocket/missile-style architecture, "one dynamic truth").
- Quaternion ``q`` scalar-first, body→world: ``v_world = R(q) @ v_body``.
- 2-axis gimbal at the mount (near neutral): ``delta_pitch`` rotates the thrust
  about body e_y → +x component; ``delta_yaw`` about e_x → +y::

      t_hat = Rx(delta_yaw) @ Ry(delta_pitch) @ e_z

Key physics
------------
- Free-flight attitude = double integrator (no gravity torque on the CG);
  the real challenge appears when holding POSITION while keeping thrust ~vertical
  in world: then the vehicle is an inverted pendulum with a divergent mode::

      tau_div = sqrt(I_t / (m * g * thrust_arm))   (~140-275 ms across the BOM range)

  See ``test_divergence_timescale_matches_readme``.
- No aero by default (hover). Optional drag via ``drag_cd_a`` (Cd·A).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G0 = 9.81
RHO0 = 1.225
EZ = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- quaternions
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, scalar-first."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def quat_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# ------------------------------------------------------------------- states
@dataclass
class VehicleParams:
    """Vehicle parameters (BOM v1.1 defaults)."""

    mass: float = 0.78                       # kg
    inertia_diag: tuple[float, float, float] = (0.023, 0.023, 0.0012)  # Ix, Iy, Iz (axisymmetric)
    thrust_arm: float = 0.06                 # m, CG → gimbal plane (the Monte Carlo varies it from 40 to 120 mm)
    drag_cd_a: float | None = None           # Cd·A [m²]; None = no aero (hover)


@dataclass
class ControlInput:
    """Instantaneous control input."""

    thrust: float = 0.0        # N, magnitude
    delta_pitch: float = 0.0   # rad, servo 1
    delta_yaw: float = 0.0     # rad, servo 2


@dataclass
class State:
    pos: np.ndarray
    vel: np.ndarray
    q: np.ndarray      # body→world, normalized
    omega: np.ndarray  # rad/s, in body

    @staticmethod
    def hover(altitude: float = 1.0) -> "State":
        return State(
            pos=np.array([0.0, 0.0, altitude]),
            vel=np.zeros(3),
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.zeros(3),
        )

    @staticmethod
    def tilted(tilt_deg: float, azimuth_deg: float, altitude: float = 1.0) -> "State":
        """Hover with the vehicle axis tilted ``tilt_deg`` (random azimuth)."""
        q = quat_mul(
            quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), np.deg2rad(azimuth_deg)),
            quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), np.deg2rad(tilt_deg)),
        )
        return State(
            pos=np.array([0.0, 0.0, altitude]),
            vel=np.zeros(3),
            q=quat_normalize(q),
            omega=np.zeros(3),
        )


# ------------------------------------------------------------------ dynamics
def thrust_direction(delta_pitch: float, delta_yaw: float) -> np.ndarray:
    """Thrust direction in the body frame (unit)."""
    sp, cp = np.sin(delta_pitch), np.cos(delta_pitch)
    sy, cy = np.sin(delta_yaw), np.cos(delta_yaw)
    return np.array([sp, -cp * sy, cp * cy])


def derivative(
    s: State, u: ControlInput, p: VehicleParams, wind: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derivatives (pos, vel, q, omega)."""
    f_body = u.thrust * thrust_direction(u.delta_pitch, u.delta_yaw)
    # Thrust torque: r = (0,0,-arm) in body → M = (arm·Fy, -arm·Fx, 0)
    m_body = np.array([p.thrust_arm * f_body[1], -p.thrust_arm * f_body[0], 0.0])

    R = quat_to_R(s.q)
    f_world = R @ f_body
    if p.drag_cd_a is not None:
        v_rel = s.vel - (np.zeros(3) if wind is None else wind)
        f_world = f_world - 0.5 * RHO0 * p.drag_cd_a * np.linalg.norm(v_rel) * v_rel

    acc = f_world / p.mass + np.array([0.0, 0.0, -G0])
    qdot = 0.5 * quat_mul(s.q, np.concatenate(([0.0], s.omega)))

    I = p.inertia_diag
    gyro = np.cross(s.omega, np.multiply(I, s.omega))
    omegadot = np.multiply(m_body - gyro, 1.0 / np.asarray(I))

    return s.vel, acc, qdot, omegadot


def _offset(s: State, k, h: float) -> State:
    return State(s.pos + k[0] * h, s.vel + k[1] * h, s.q + k[2] * h, s.omega + k[3] * h)


def step(
    s: State, u: ControlInput, p: VehicleParams, dt: float, wind: np.ndarray | None = None
) -> State:
    """One RK4 step with the input frozen; renormalizes the quaternion."""
    k1 = derivative(s, u, p, wind)
    k2 = derivative(_offset(s, k1, dt / 2), u, p, wind)
    k3 = derivative(_offset(s, k2, dt / 2), u, p, wind)
    k4 = derivative(_offset(s, k3, dt), u, p, wind)

    def combine(i: int) -> np.ndarray:
        return (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0

    return State(
        pos=s.pos + dt * combine(0),
        vel=s.vel + dt * combine(1),
        q=quat_normalize(s.q + dt * combine(2)),
        omega=s.omega + dt * combine(3),
    )


def simulate(
    s0: State,
    control_fn,
    p: VehicleParams,
    t_end: float,
    dt: float = 5e-4,
    wind: np.ndarray | None = None,
) -> dict:
    """Integrates ``t_end`` seconds calling ``control_fn(state, dt) -> ControlInput``
    once per step. Returns histories {t, pos, vel, q, omega, input}.
    """
    n = int(round(t_end / dt))
    s = s0
    hist = {
        "t": np.empty(n + 1),
        "pos": np.empty((n + 1, 3)),
        "vel": np.empty((n + 1, 3)),
        "q": np.empty((n + 1, 4)),
        "omega": np.empty((n + 1, 3)),
        "tilt_deg": np.empty(n + 1),
    }

    def log(i: int, t: float, st: State) -> None:
        hist["t"][i] = t
        hist["pos"][i] = st.pos
        hist["vel"][i] = st.vel
        hist["q"][i] = st.q
        hist["omega"][i] = st.omega
        hist["tilt_deg"][i] = np.rad2deg(np.arccos(np.clip(quat_to_R(st.q)[2, 2], -1.0, 1.0)))

    log(0, 0.0, s)
    for i in range(1, n + 1):
        u = control_fn(s, dt)
        s = step(s, u, p, dt, wind)
        log(i, i * dt, s)
    hist["final"] = s
    return hist


def total_energy(s: State, p: VehicleParams) -> float:
    return (
        0.5 * p.mass * float(s.vel @ s.vel)
        + p.mass * G0 * s.pos[2]
        + 0.5 * float(s.omega @ np.multiply(p.inertia_diag, s.omega))
    )


def angular_momentum_world(s: State, p: VehicleParams) -> np.ndarray:
    return quat_to_R(s.q) @ np.multiply(p.inertia_diag, s.omega)
