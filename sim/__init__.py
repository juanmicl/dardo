"""DARDO-1 — simulation package (F1).

Modules:
- dynamics: 6DOF quaternions + RK4, motor down, parametric CG
- actuators: servo lag+saturation, thrust curve (placeholder until F0)
- control: position → S² attitude → rates → gimbal cascade
- monte_carlo: gain certification harness
"""

__version__ = "0.1.0"
