"""DARDO-1 — control cascade (the same one to port to firmware 1:1).

Design following the reference papers (QuadRocket, arXiv:2607.02474; low-cost
TVC architecture, arXiv:2303.16983):

- **S² reduced attitude** (QuadRocket, arXiv:2607.02474): the THRUST VECTOR
  (2 DOF) is controlled, not yaw — the vehicle is axisymmetric and yaw
  doesn't matter until F6. Estimation still uses quaternions.
- **Control point at the CG** (default): in free flight, regulating the CG is
  minimum-phase. Regulating a point below the CG adds a right-half-plane zero
  (inverted-pendulum mode) and diverges with a plain PD; the offset is kept in
  ``Gains.control_point_offset`` as an F1 experiment.
- **The actuator inside the loop**: gains are tuned HERE, with the servo
  lag+saturation active; never directly on hardware.

Structure (see the README):

    POSITION (20-50 Hz) → desired thrust direction (S²) + |T|
    S² ATTITUDE (200 Hz) → desired rates
    RATES (400-500 Hz)  → desired torque → gimbal deflections (mixer)

v0 (F1): all three loops run at the integrator's frequency; the firmware
will split them in its real scheduler.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .actuators import ServoModel, ThrustModel
from .dynamics import EZ, G0, ControlInput, State, VehicleParams, quat_to_R


@dataclass
class Gains:
    # S² attitude loop (error → desired rates) and rates loop (implicit PD)
    # default tuning: convergence in sim with τ_servo=45 ms (see tests);
    # attitude ω_n ≈ sqrt(k_rate·k_att) ≈ 9 rad/s vs position loop ω_n ≈ 1 rad/s
    k_att: float = 4.0      # 1/s
    k_rate: float = 20.0    # 1/s
    # position loop: PD on the controlled point (see Gains.control_point_offset)
    kp_pos: float = 1.0     # 1/s²
    kd_pos: float = 1.4     # 1/s
    # tilt limit demanded by the position loop [deg]: without it, a large
    # error requests 70° of tilt and saturates the gimbal → divergent oscillation
    max_tilt_des_deg: float = 12.0
    # offset of the controlled point along the body axis:
    #   0.0 → CG (default; clean dynamics, quadcopter-style)
    #   >0  → point BELOW the CG (thrust plane): introduces the right-half-plane
    #         zero (inverted pendulum mode, arXiv:2607.02474). With plain PD
    #         it diverges; stabilizing it requires the control-point
    #         transformation — an F1 experiment, not the default.
    control_point_offset: float = 0.0


@dataclass
class Controller:
    """Full cascade with gimbal servos and thrust model in the loop."""

    vehicle: VehicleParams
    gains: Gains = field(default_factory=Gains)
    thrust_model: ThrustModel = field(default_factory=ThrustModel)
    servo_tau: float | None = None          # for Monte Carlo dispersion
    p_ref: np.ndarray | None = None         # None → attitude only (drifting hover)
    v_ref: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        tau = 0.045 if self.servo_tau is None else self.servo_tau
        self.servo_pitch = ServoModel(tau=tau)
        self.servo_yaw = ServoModel(tau=tau)

    # -- position loop: CONTROL POINT error → desired S² direction --
    def desired_thrust_direction(self, state: State) -> tuple[np.ndarray, float]:
        if self.p_ref is None:
            return EZ.copy(), self.vehicle.mass * G0
        R = quat_to_R(state.q)
        z_w = R[:, 2]
        d_cp = self.gains.control_point_offset
        p_cp = state.pos - d_cp * z_w
        a = (
            self.gains.kp_pos * (self.p_ref - p_cp)
            + self.gains.kd_pos * (self.v_ref - state.vel)
            + np.array([0.0, 0.0, G0])
        )
        # demanded tilt limit: protects the inner loop from saturation
        a_h = float(np.linalg.norm(a[:2]))
        a_max = G0 * float(np.tan(np.deg2rad(self.gains.max_tilt_des_deg)))
        if a_h > a_max:
            a[:2] *= a_max / a_h
        return a / np.linalg.norm(a), self.vehicle.mass * float(np.linalg.norm(a))

    # -- S² attitude loop: thrust vector error → desired rates --
    def attitude_rates(self, q: np.ndarray, z_des: np.ndarray) -> np.ndarray:
        z_des_body = quat_to_R(q).T @ z_des
        err = np.cross(EZ, z_des_body)          # axis·sin(θ), in body, no z component
        return self.gains.k_att * err

    # -- rates loop + mixer: desired torque → gimbal deflections --
    def update(self, state: State, dt: float) -> ControlInput:
        z_des, thrust_cmd = self.desired_thrust_direction(state)
        thrust = self.thrust_model.clip(thrust_cmd)

        omega_des = self.attitude_rates(state.q, z_des)
        omega_des[2] = 0.0                                   # yaw free (axisymmetry)
        I_t = self.vehicle.inertia_diag[0]
        moment = I_t * self.gains.k_rate * (omega_des - state.omega)
        moment[2] = 0.0

        # M_x = -arm·T·δ_yaw ;  M_y = -arm·T·δ_pitch   (see dynamics.thrust_direction)
        lt = max(self.vehicle.thrust_arm * thrust, 1e-6)
        cmd_pitch = float(np.clip(-moment[1] / lt, -self.servo_pitch.limit, self.servo_pitch.limit))
        cmd_yaw = float(np.clip(-moment[0] / lt, -self.servo_yaw.limit, self.servo_yaw.limit))

        delta_pitch = self.servo_pitch.update(cmd_pitch, dt)
        delta_yaw = self.servo_yaw.update(cmd_yaw, dt)
        return ControlInput(thrust=thrust, delta_pitch=delta_pitch, delta_yaw=delta_yaw)
