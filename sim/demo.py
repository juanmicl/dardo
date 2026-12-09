"""DARDO-1 — simulator demo material: figures and animations.

    uv run python -m sim.demo mc -n 60   # docs/media/monte_carlo.png   fan of flights
    uv run python -m sim.demo poster     # docs/media/demo_poster.png   2x2 with summary
    uv run python -m sim.demo gif        # docs/media/hover_recovery.gif recovery from 5°
    uv run python -m sim.demo mp4        # docs/media/hover_recovery.mp4 (requires ffmpeg)
    uv run python -m sim.demo card       # docs/media/social_card.png   1280×640 social card
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from . import monte_carlo as mc
from .control import Controller, Gains
from .dynamics import G0, State, VehicleParams, quat_to_R, step

OUT = Path(__file__).resolve().parent.parent / "docs" / "media"
GREEN, RED, BLUE = "#2e7d32", "#c62828", "#1565c0"


def single_run(tilt0: float = 5.0, t_end: float = 4.0, dt: float = 5e-4, every: int = 10) -> dict:
    """A nominal flight with position hold, also logging the gimbal deflection."""
    p = VehicleParams()
    ctrl = Controller(p, gains=Gains(), servo_tau=0.045, p_ref=np.array([0.0, 0.0, 1.0]))
    s = State.tilted(tilt0, 0.0)
    rows = []
    for i in range(int(t_end / dt) + 1):
        if i % every == 0:
            R = quat_to_R(s.q)
            rows.append((i * dt, s.pos.copy(), R[:, 2].copy(), ctrl.servo_pitch.state))
        u = ctrl.update(s, dt)
        s = step(s, u, p, dt)
    t = np.array([r[0] for r in rows])
    pos = np.array([r[1] for r in rows])
    zw = np.array([r[2] for r in rows])
    dp = np.array([r[3] for r in rows])
    return dict(t=t, pos=pos, zw=zw, tilt=np.rad2deg(np.arccos(np.clip(zw[:, 2], -1, 1))), dp=dp)


def mc_fans(ax_t, ax_d, n: int = 24, seed: int = 0) -> list[mc.CaseResult]:
    """Fan of n dispersed flights: green = success, red = failure."""
    rng = np.random.default_rng(seed)
    results, t_end = [], 0.0
    for _ in range(n):
        params, sampled = mc.sample_case(rng)
        res, hist = mc.run_case(params, sampled, return_hist=True)
        results.append(res)
        c = GREEN if res.success else RED
        ax_t.plot(hist["t"], hist["tilt_deg"], color=c, lw=0.8, alpha=0.7)
        ax_d.plot(hist["t"], np.linalg.norm(hist["pos"][:, :2], axis=1), color=c, lw=0.8, alpha=0.7)
        t_end = hist["t"][-1]
    ax_t.set_title("Tilt · Monte Carlo")
    ax_t.set_ylabel("tilt (°)")
    ax_d.set_title("Horizontal drift · Monte Carlo")
    ax_d.set_ylabel("xy drift (m)")
    for ax in (ax_t, ax_d):
        ax.set_xlabel("t (s)")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, t_end)
    return results


def summary_text(results: list[mc.CaseResult]) -> str:
    p = VehicleParams()
    tau_div = np.sqrt(p.inertia_diag[0] / (p.mass * G0 * p.thrust_arm)) * 1e3
    ok = sum(r.success for r in results)
    return (
        "DARDO-1 · 6DOF simulator (Dec 2026)\n\n"
        f"Vehicle: {p.mass:.2f} kg · T/W ≈ 2.5 · gimbal ±5° · servo τ = 45 ms\n"
        f"Divergence (inverted pendulum): τ ≈ {tau_div:.0f} ms\n"
        "Control: S² reduced attitude + position hold (CG)\n\n"
        f"Monte Carlo (n = {len(results)}):  P(success) = {ok / len(results):.2f}\n"
        "Dispersion: mass, CG→thrust arm 4-12 cm,\n"
        "servo τ 30-70 ms, thrust ±12 %, initial tilt 2-8°"
    )


def poster(n: int = 24, seed: int = 0) -> Path:
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    results = mc_fans(axs[0, 0], axs[0, 1], n, seed)
    r = single_run()
    ax = axs[1, 0]
    ax.plot(r["t"], r["tilt"], color=BLUE, label="tilt (°)")
    ax.plot(r["t"], np.rad2deg(r["dp"]), color="tab:orange", label="pitch servo deflection (°)")
    ax.set_title("A nominal flight: tilt and gimbal")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("degrees")
    ax.grid(alpha=0.3)
    ax.legend()
    axs[1, 1].axis("off")
    axs[1, 1].text(0, 1, summary_text(results), va="top", family="monospace", fontsize=10)
    fig.suptitle("DARDO-1 — hover with position hold from 5° tilt", fontsize=13)
    fig.tight_layout()
    path = OUT / "demo_poster.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def animate(fmt: str = "gif", tilt0: float = 5.0, t_end: float = 4.0, fps: int = 20, every: int = 80, gimbal_scale: int = 3) -> Path:
    """Side view of the vehicle righting itself; gimbal deflection exaggerated ×gimbal_scale.

    fmt="gif" needs no ffmpeg; fmt="mp4" does.
    """
    r = single_run(tilt0, t_end, every=every)
    length = 0.6
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [1, 1.3]})

    def draw(k: int) -> None:
        t, pos, zw, tilt, dp = r["t"][k], r["pos"][k], r["zw"][k], r["tilt"][k], r["dp"][k]
        a1.clear()
        a2.clear()
        bot = pos - length / 2 * zw
        top = pos + length / 2 * zw
        ext = bot - 0.3 * zw
        a1.plot([ext[0], bot[0]], [ext[2], bot[2]], "--", color="gray", lw=1)
        a1.plot([bot[0], top[0]], [bot[2], top[2]], color="k", lw=9, solid_capstyle="round", zorder=3)
        a1.plot(top[0], top[2], "o", color=RED, ms=10, zorder=4)
        th = np.arctan2(zw[0], zw[2]) + gimbal_scale * dp  # plano x-z (azimuth 0)
        thrust_dir = np.array([np.sin(th), np.cos(th)])
        tail = bot[[0, 2]] - 0.34 * thrust_dir  # thrust pushes from below: tail outside the body
        head = bot[[0, 2]] - 0.05 * thrust_dir
        a1.annotate(
            "",
            xy=(head[0], head[1]),
            xytext=(tail[0], tail[1]),
            arrowprops=dict(arrowstyle="->", lw=3, color=RED),
        )
        a1.plot(0, 1.0, "x", color=BLUE, ms=12, mew=3)
        a1.axhline(0, color="saddlebrown", lw=2)
        a1.set_xlim(-0.8, 0.8)
        a1.set_ylim(-0.02, 1.75)
        a1.set_aspect("equal")
        a1.set_xlabel("x (m)")
        a1.set_ylabel("z (m)")
        a1.set_title(f"t={t:.2f} s · tilt {tilt:4.1f}° · gimbal {np.rad2deg(dp):+4.1f}° (×{gimbal_scale})", fontsize=10)
        a2.plot(r["t"][: k + 1], r["tilt"][: k + 1], color=BLUE, lw=2)
        a2.set_xlim(0, r["t"][-1])
        a2.set_ylim(0, 6)
        a2.grid(alpha=0.3)
        a2.set_xlabel("t (s)")
        a2.set_ylabel("tilt (°)")
        a2.set_title(f"Recovery from {tilt0:.0f}° with servo τ = 45 ms")

    ani = FuncAnimation(fig, draw, frames=len(r["t"]), interval=1000 / fps)
    path = OUT / f"hover_recovery.{fmt}"
    if fmt == "gif":
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, extra_args=["-movflags", "+faststart", "-pix_fmt", "yuv420p", "-crf", "18"])
    ani.save(path, writer=writer)
    plt.close(fig)
    return path


def card(n: int = 14, seed: int = 3) -> Path:
    """1280×640 social card for the repository preview (GitHub → Settings → Social preview)."""
    bg = "#0f1419"
    grey = "#90a4ae"
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=bg)
    fig.text(0.05, 0.82, "DARDO", color="white", fontsize=66, fontweight="bold", va="center")
    fig.text(0.05, 0.68, "A rocket that hovers.", color="#ff5252", fontsize=30, va="center")
    fig.text(
        0.05,
        0.53,
        "Open-source 6-DOF flight simulator\nand cascaded controller for a single-motor,\nthrust-vectored VTOL vehicle.",
        color="#cfd8dc",
        fontsize=17,
        va="top",
        linespacing=1.5,
    )
    fig.text(
        0.05,
        0.10,
        "Tested physics  ·  servo dynamics in the loop  ·  Monte Carlo harness",
        color=grey,
        fontsize=14,
        va="center",
    )
    ax = fig.add_axes([0.55, 0.18, 0.41, 0.56], facecolor=bg)
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(n):
        params, sampled = mc.sample_case(rng)
        res, hist = mc.run_case(params, sampled, return_hist=True)
        ok += res.success
        ax.plot(hist["t"], hist["tilt_deg"], color="#66bb6a" if res.success else "#ff5252", lw=1.0, alpha=0.85)
    ax.set_facecolor(bg)
    ax.tick_params(colors=grey, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#37474f")
    ax.grid(alpha=0.15)
    ax.set_xlim(0, hist["t"][-1])
    ax.set_ylim(0, 22)
    ax.set_xlabel("t (s)", color=grey, fontsize=10)
    ax.set_ylabel("tilt (°)", color=grey, fontsize=10)
    ax.set_title(f"{n} flights with dispersed parameters: {ok}/{n} hold a stable hover", color="white", fontsize=11)
    path = OUT / "social_card.png"
    fig.savefig(path, dpi=100, facecolor=bg)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["mc", "poster", "gif", "mp4", "card"])
    ap.add_argument("-n", type=int, default=24, help="Monte Carlo flights")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "mc":
        fig, (ax_t, ax_d) = plt.subplots(1, 2, figsize=(12, 4.5))
        results = mc_fans(ax_t, ax_d, a.n, a.seed)
        fig.suptitle(
            f"Monte Carlo certification · n = {a.n} · "
            f"P(success) = {sum(r.success for r in results) / a.n:.2f}   (green success, red failure)"
        )
        fig.tight_layout()
        path = OUT / "monte_carlo.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(mc.summarize(results))
        print(path)
    elif a.cmd == "poster":
        print(poster(a.n, a.seed))
    elif a.cmd == "card":
        print(card(a.n, a.seed))
    else:
        print(animate(a.cmd))


if __name__ == "__main__":
    main()
