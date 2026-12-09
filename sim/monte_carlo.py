"""DARDO-1 — gain certification Monte Carlo (F1 harness).

Disperses mass, CG→thrust arm, servo τ, thrust scale and initial condition,
stabilizes a position hover and measures containment.

NOTE — v0 smoke scenario. Still missing (coming in F1): sensor delay,
IMU quantization and noise, turbulent wind, firmware discretization and the
real 500/200/50 Hz loop schedule. It is not certification until all of
that lives here.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from .actuators import ThrustModel
from .control import Controller, Gains
from .dynamics import State, VehicleParams, simulate


@dataclass
class CaseResult:
    mass: float
    thrust_arm: float
    servo_tau_ms: float
    t_max: float
    tilt0_deg: float
    success: bool
    max_tilt_deg: float
    final_tilt_deg: float
    max_xy_drift_m: float
    final_xy_drift_m: float


def sample_case(rng: np.random.Generator) -> tuple[VehicleParams, dict]:
    params = VehicleParams(
        mass=float(np.clip(rng.normal(0.78, 0.05), 0.60, 1.00)),
        thrust_arm=float(rng.uniform(0.04, 0.12)),   # 40-120 mm: a short arm leaves less gimbal torque per degree
    )
    sampled = {
        "servo_tau": float(rng.uniform(0.030, 0.070)),
        "t_max": float(np.clip(rng.normal(19.0, 2.3), 12.0, 24.0)),
        "tilt0_deg": float(rng.uniform(2.0, 8.0)),
        "azimuth_deg": float(rng.uniform(0.0, 360.0)),
    }
    return params, sampled


def run_case(
    params: VehicleParams,
    sampled: dict,
    gains: Gains | None = None,
    t_end: float = 4.0,
    dt: float = 5e-4,
    return_hist: bool = False,
) -> CaseResult | tuple[CaseResult, dict]:
    ctrl = Controller(
        params,
        gains=gains if gains is not None else Gains(),
        thrust_model=ThrustModel(t_max=sampled["t_max"]),
        servo_tau=sampled["servo_tau"],
        p_ref=np.array([0.0, 0.0, 1.0]),
    )
    s0 = State.tilted(sampled["tilt0_deg"], sampled["azimuth_deg"])
    hist = simulate(s0, ctrl.update, params, t_end, dt)

    xy = hist["pos"][:, :2]
    drift = np.linalg.norm(xy, axis=1)
    result = CaseResult(
        mass=params.mass,
        thrust_arm=params.thrust_arm,
        servo_tau_ms=1e3 * sampled["servo_tau"],
        t_max=sampled["t_max"],
        tilt0_deg=sampled["tilt0_deg"],
        success=bool(hist["tilt_deg"][-1] < 3.0 and drift[-1] < 0.30 and drift.max() < 1.0),
        max_tilt_deg=float(hist["tilt_deg"].max()),
        final_tilt_deg=float(hist["tilt_deg"][-1]),
        max_xy_drift_m=float(drift.max()),
        final_xy_drift_m=float(drift[-1]),
    )
    return (result, hist) if return_hist else result


def campaign(n: int = 60, seed: int = 0, gains: Gains | None = None) -> list[CaseResult]:
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n):
        params, sampled = sample_case(rng)
        results.append(run_case(params, sampled, gains=gains))
    return results


def summarize(results: list[CaseResult]) -> str:
    ok = [r for r in results if r.success]
    ko = [r for r in results if not r.success]
    lines = [
        f"flights: {len(results)}   P(success) = {len(ok) / len(results):.2f}",
        f"  final tilt    (ok): p50={np.median([r.final_tilt_deg for r in ok or results]):.2f}°" if ok else "  no successes",
        f"  max xy drift (ok): p50={np.median([r.max_xy_drift_m for r in ok or results]):.2f} m" if ok else "",
    ]
    if ko:
        arms = np.array([r.thrust_arm for r in ko])
        taus = np.array([r.servo_tau_ms for r in ko])
        lines.append(
            f"  failures: {len(ko)}   mean arm {arms.mean():.3f} m (range {arms.min():.3f}-{arms.max():.3f}),"
            f" mean servo τ {taus.mean():.0f} ms"
        )
    return "\n".join(x for x in lines if x)


def main() -> None:
    ap = argparse.ArgumentParser(description="DARDO-1 Monte Carlo smoke test (F1)")
    ap.add_argument("-n", type=int, default=60, help="number of flights")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    results = campaign(args.n, args.seed)
    print(summarize(results))


if __name__ == "__main__":
    main()
