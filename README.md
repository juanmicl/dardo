<div align="center">

# Dardo

**A rocket that hovers.**

Open-source 6-DOF flight simulator and cascaded controller
for a single-motor, thrust-vectored VTOL vehicle.

[![tests](https://github.com/juanmicl/dardo/actions/workflows/tests.yml/badge.svg)](https://github.com/juanmicl/dardo/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0a9f6e.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776ab.svg)](pyproject.toml)
[![Stars](https://img.shields.io/github/stars/juanmicl/dardo?style=social)](https://github.com/juanmicl/dardo/stargazers)

<img src="docs/media/hover_recovery.gif" alt="Dardo righting itself from a 5° tilt" width="720">

So far it has flown 60 times, all of them in simulation. Nothing but the controller keeps it upright.

</div>

## What is this?

*Dardo* is Spanish for *dart*. DARDO-1 is a small electric vehicle designed to take off, hover and land on one motor mounted below the centre of gravity, steering its thrust with a two-axis gimbal. Left alone, it falls over. There is no second motor to catch it and no airflow over a fin to help, so the controller has to do all the work, and a small tilt grows with a time constant of about 220 ms.

This repository is the simulator the vehicle is designed and tuned on. The same code will be ported to the flight computer. The core is about 500 lines of Python:

- a 6-DOF rigid body with quaternions and RK4, parameterised by the distance from the CG to the gimbal plane;
- the cascade from position to reduced attitude to rates to gimbal mixer, with servo lag and rate limits inside the loop;
- a Monte Carlo harness that flies the vehicle dozens of times with dispersed mass, thrust arm, servo speed and thrust, and reports the probability of a stable hover.

Status: the simulation is validated, the hardware design is private for now, and the first flight is still pending. See the [roadmap](#roadmap).

## How it differs from other TVC sims

Most open-source TVC work targets a rocket ascending under a solid motor: one burn of a few seconds, kept straight with fins or with the gimbal. Dardo targets the other end of the speed range, where the vehicle is hovering and fins have no effect. At zero airspeed the gimbal is the only way to apply torque.

| | Typical open-source TVC sims | Dardo |
| --- | --- | --- |
| Mission | powered ascent, single burn | hover and position hold, over many flights |
| Dynamics | often 3-DOF | 6-DOF, quaternions, RK4 |
| Physics checks | rarely published | energy, angular momentum, quaternion norm and torque signs are tested |
| Attitude control | full-quaternion PID | reduced attitude on S²: the thrust vector, 2 DOF, yaw left free |
| Actuators | often instantaneous | first-order lag and rate saturation, inside the loop |
| Gain tuning | by hand | Monte Carlo under dispersion, reproducible from a seed |
| Running it | MATLAB, Simulink or scripts with many dependencies | Python 3.13 and `uv`, one command |

## Quickstart

```bash
git clone https://github.com/juanmicl/dardo.git
cd dardo
uv sync                      # or: pip install numpy scipy pandas pyarrow matplotlib
uv run pytest -q             # 12 tests
```

| Command | Produces |
| --- | --- |
| `uv run python -m sim.demo mc -n 60` | Monte Carlo fan, `docs/media/monte_carlo.png` |
| `uv run python -m sim.demo poster` | 2×2 summary figure, `docs/media/demo_poster.png` |
| `uv run python -m sim.demo gif` | Hover recovery animation, `docs/media/hover_recovery.gif` |
| `uv run python -m sim.demo mp4` | The same as video (needs ffmpeg) |
| `uv run python -m sim.demo card` | Social preview card, `docs/media/social_card.png` |

Or in five lines:

```python
import numpy as np
from sim.control import Controller
from sim.dynamics import State, VehicleParams, simulate

vehicle = VehicleParams()                                   # 0.78 kg, 19 N, 60 mm thrust arm
ctrl = Controller(vehicle, p_ref=np.array([0.0, 0.0, 1.0]))  # hold position at 1 m
hist = simulate(State.tilted(5, 0), ctrl.update, vehicle, t_end=4.0)
print(f"final tilt: {hist['tilt_deg'][-1]:.2f}°")           # → 0.14°, from 5°
```

## Monte Carlo certification

![Monte Carlo](docs/media/monte_carlo.png)

Each flight starts from a random 2-8° tilt and disperses what you cannot control: mass (±5 %), thrust arm (40-120 mm), servo time constant (30-70 ms) and maximum thrust (±12 %). Success means ending within 3° of vertical and 30 cm of the reference, without ever leaving a 1 m radius.

With the default gains, **P(success) = 0.98 over 60 flights**. The red run fails for a reason: a 59 ms servo together with a short thrust arm leaves too little authority.

## Inside the controller

```
position error ──► desired thrust direction (S²) and magnitude     20-50 Hz on target
        │
attitude error ──► desired body rates                                200 Hz
        │
rate error ──► gimbal deflection (pitch, yaw)                      400-500 Hz
        │
servo: τ = 45 ms · ±300 °/s · ±5°
```

| Module | Role |
| --- | --- |
| `sim/dynamics.py` | 6-DOF rigid body, quaternions, RK4, parametric thrust arm, optional drag |
| `sim/actuators.py` | Servo model (lag, rate saturation, travel limit) and thrust model |
| `sim/control.py` | The cascade, with the mixer and the servo models in the loop |
| `sim/monte_carlo.py` | Dispersion, success criteria, campaign summary |
| `sim/demo.py` | Figures and animations |
| `tests/` | Physics invariants and closed-loop behaviour |

### Two design decisions

The attitude loop controls the thrust vector, a point on a sphere with two degrees of freedom, and leaves yaw alone. The vehicle is axisymmetric, so yaw does not matter until it flies sideways, and this way no authority is spent rotating about an axis nobody sees. The idea comes from QuadRocket (arXiv:2607.02474).

A plain PD loop holding a point below the CG diverges, because it turns the vehicle into an inverted pendulum with a right-half-plane zero. The loop here regulates the CG itself and clamps the commanded tilt to 12°. The below-CG point is still available as `Gains.control_point_offset` for anyone who wants to study it.

### What the tests check

`uv run pytest` checks that, in free flight, total energy and angular momentum are conserved to 1e-8 and quaternions stay unit norm. It also checks that thrust through the CG produces no rotation, that each gimbal axis produces the torque sign the mixer assumes (a sign error here is a crash on the test stand), and that the inverted-pendulum time constant lands between about 140 and 275 ms across the thrust arms the design considers.

## The vehicle

| Parameter | Value |
| --- | --- |
| Mass | 0.78 kg |
| Maximum thrust | 19 N (T/W ≈ 2.5) |
| Thrust arm, CG to gimbal plane | 60 mm (the Monte Carlo varies it from 40 to 120 mm) |
| Gimbal travel | ±5°, two digital servos, τ ≈ 45 ms |
| Inertia, transverse and axial | 0.023 and 0.0012 kg·m² |
| Instability time constant | ≈ 220 ms |

The airframe, gimbal CAD and assembly notes are kept private while the vehicle is being developed. The simulator needs only the table above.

## Roadmap

- [x] 6-DOF simulator with tested invariants
- [x] Cascaded controller with servo dynamics in the loop
- [x] Monte Carlo certification harness
- [x] Reproducible figures and animations
- [ ] Thrust stand and servo characterisation, to replace the benchmark actuator numbers with measured ones
- [ ] Flight controller port (RP2040, C++)
- [ ] Hover on a 2-DOF test stand
- [ ] Free hover and landing

## Related projects

Dardo sits in a small and active niche. For ascent-focused TVC, flight code and real builds, see:

- [mathworks/Modeling-TVCd-Rocket-in-Simulink](https://github.com/mathworks/Modeling-TVCd-Rocket-in-Simulink): the BPS.space TVC model
- [GuidodiPasquo/AeroVECTOR](https://github.com/GuidodiPasquo/AeroVECTOR): model rocket simulator with active-control tuning and SITL
- [fdiwth/tvc-drone](https://github.com/fdiwth/tvc-drone): coaxial TVC drone with documentation, hardware and firmware
- [tomkuttler/TVC-Rocket-Flight-Code](https://github.com/tomkuttler/TVC-Rocket-Flight-Code): closed-loop TVC flight software
- [AxelBoularot/6DDL_TVC](https://github.com/AxelBoularot/6DDL_TVC): 6-DOF TVC ascent simulator checked against flight logs

## References and citation

The design follows QuadRocket, an aerial testbed for adaptive TVC of rocket-like vehicles (arXiv:2607.02474); TVC and state estimation for low-cost launchers (arXiv:2303.16983); the characterisation of a low-cost servo gimbal (arXiv:2509.00061); and analytic control allocation for thrust-vectored bodies (arXiv:2510.08119).

If you use Dardo in academic work, please cite it. GitHub shows the record under "Cite this repository" in the sidebar, or you can use:

```bibtex
@software{dardo,
  author  = {Contreras, Juan Miguel},
  title   = {Dardo: open-source flight simulator and controller for a thrust-vectored VTOL vehicle},
  year    = {2026},
  url     = {https://github.com/juanmicl/dardo},
  license = {MIT}
}
```

## Contributing

Bug reports, physics checks and controller ideas are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). A change to the controller is only merged if it passes the Monte Carlo campaign.

## License

[MIT](LICENSE), for code and documentation. Hardware designs are not included.

---

More from this author: [tacet](https://github.com/juanmicl/tacet), low-cost drone detection by RF and acoustic signatures, and [flrnode](https://github.com/juanmicl/flrnode), a point-to-point 2.4 GHz radio link with guaranteed delivery.
