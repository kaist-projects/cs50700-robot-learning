#!/usr/bin/env python3
"""Generate 4-panel visual explanation of HAF cantilevered roll & Stage-3 revisions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


RUNS = Path("/home/ubuntu/cs577/smolvla-camera/runs_a100")
OUT_PNG = Path("/home/ubuntu/cs577/smolvla-camera/figures/haf_roll_tilt_explanation.png")


def load_test80(prefix: str) -> list[dict]:
    rows = []
    for seed in (17, 18, 19):
        p = RUNS / f"evaluation/test80/{prefix}_s{seed}_step10000.jsonl"
        rows.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    return rows


def load_test40(name: str) -> list[dict]:
    p = RUNS / f"evaluation/test40/{name}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def trace_curve(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    traces = [
        [abs(step_row[3]) for step_row in r["contact_trace"]]
        for r in rows
        if len(r.get("contact_trace", [])) == 20
    ]
    arr = np.asarray(traces, dtype=np.float64)
    mean = arr.mean(axis=0)
    sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
    t = np.linspace(-0.95, 0.0, 20)
    return t, mean, sem


def draw_panel_a(ax: plt.Axes) -> None:
    ax.set_title("A. Physical Mechanics: 9 cm Cantilevered Camera Grasp (Lens-Axis View)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlim(-8.8, 10.8)
    ax.set_ylim(-5.6, 6.8)
    ax.set_aspect("equal")
    ax.axis("off")

    # Camera body centered around (-0.5, 0) with slight positive roll (+6.4 deg) to illustrate tilt
    angle_deg = -7.5  # visual clockwise tilt = positive +roll in world frame
    angle_rad = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]])

    def xf(pts):
        return (pts @ rot.T) + np.array([0.8, 0.0])

    body = np.array([[-5.8, -2.1], [5.8, -2.1], [5.8, 2.1], [-5.8, 2.1]])
    ax.add_patch(patches.Polygon(xf(body), closed=True, facecolor="#dce6f1", edgecolor="#2b4c7e", lw=2.0, zorder=2))

    # Lens barrel
    lens_c = xf(np.array([[0.0, 0.0]]))[0]
    ax.add_patch(patches.Circle(lens_c, 1.35, facecolor="#5b7aa8", edgecolor="#1e3557", lw=2.0, zorder=3))
    ax.add_patch(patches.Circle(lens_c, 0.70, facecolor="#1f2d3d", edgecolor="#a6c8ff", lw=1.2, zorder=4))

    # Left gripper pinch (at x = -4.5 cm rotated, offset from center +5.3 cm)
    pinch = xf(np.array([[-4.5, 0.0]]))[0]
    jaw_top = patches.FancyBboxPatch((pinch[0] - 0.65, pinch[1] + 2.15), 1.3, 1.5, boxstyle="round,pad=0.05", facecolor="#4a5568", edgecolor="#1a202c", lw=1.4, zorder=5)
    jaw_bot = patches.FancyBboxPatch((pinch[0] - 0.65, pinch[1] - 3.65), 1.3, 1.4, boxstyle="round,pad=0.05", facecolor="#4a5568", edgecolor="#1a202c", lw=1.4, zorder=5)
    ax.add_patch(jaw_top)
    ax.add_patch(jaw_bot)
    ax.plot([pinch[0], pinch[0]], [pinch[1] - 2.25, pinch[1] + 2.15], color="#2d3748", lw=1.2, ls=":")
    ax.scatter([pinch[0]], [pinch[1]], color="#e53e3e", s=55, zorder=6)
    ax.text(pinch[0] - 0.3, pinch[1] - 4.45, "Left 2-Finger Pinch\n(Pivot: 2D Gripper in Stage 3)", ha="center", va="top", fontsize=8.5, color="#1a202c", fontweight="bold")

    # Shutter button on right (+4.5 cm from center -> 9.0 cm from pinch)
    btn_base = xf(np.array([[4.5, 2.1]]))[0]
    btn_top = xf(np.array([[4.5, 2.75]]))[0]
    ax.plot([btn_base[0], btn_top[0]], [btn_base[1], btn_top[1]], color="#dd6b20", lw=6.0, solid_capstyle="butt", zorder=4)

    # Lever arm bracket (~9 cm)
    ax.annotate("", xy=(btn_top[0], -3.05), xytext=(pinch[0], -3.05), arrowprops=dict(arrowstyle="<->", color="#2b6cb0", lw=1.8))
    ax.text(0.5 * (pinch[0] + btn_top[0]), -3.28, "9.0 cm Cantilever Lever Arm (r)", ha="center", va="top", fontsize=9.0, color="#2b6cb0", fontweight="bold")

    # Right press force F_press & gravity mg
    ax.annotate("", xy=(btn_top[0], btn_top[1] + 0.05), xytext=(btn_top[0], btn_top[1] + 2.1), arrowprops=dict(arrowstyle="-|>", color="#c53030", lw=2.5, mutation_scale=15))
    ax.text(btn_top[0] - 0.2, btn_top[1] + 2.2, "Right Press Force $F_{\\mathrm{press}}$\n(>3 mm shutter travel)", ha="center", va="bottom", fontsize=8.5, color="#c53030", fontweight="bold")

    ax.annotate("", xy=(lens_c[0], lens_c[1] - 1.9), xytext=(lens_c[0], lens_c[1] - 0.2), arrowprops=dict(arrowstyle="-|>", color="#718096", lw=1.8, mutation_scale=12))
    ax.text(lens_c[0] + 0.15, lens_c[1] - 1.85, "mg", ha="left", va="center", fontsize=8.5, color="#4a5568", fontweight="bold")

    # Torque arrow & threshold badge
    arc = patches.FancyArrowPatch((btn_top[0] + 1.1, 1.3), (btn_top[0] + 0.7, -1.6), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", color="#9b2c2c", lw=2.3, mutation_scale=15)
    ax.add_patch(arc)
    ax.text(btn_top[0] + 1.55, 0.0, "$\\tau = r \\times F_{\\mathrm{press}}$\n96.4% +roll\n(Eval Limit: $|\\mathrm{roll}| \\leq 15^\\circ$\nStrict Limit: $10^\\circ$)", ha="left", va="center", fontsize=8.3, color="#9b2c2c", fontweight="bold")

    # Stage 3 callout box (placed cleanly above the left gripper jaw)
    ax.text(
        -8.5, 6.55,
        "HAF Stages 1 -> 2 -> 3:\n"
        "• Stage 1 (6D): Left/Right XYZ  |  Stage 2 (18D): + Orientation (via frozen S1 KV)\n"
        "• Stage 3 (20D): +2D Grippers only, YET outputs full 20D flow (pos_s2_s3=4.40 mm, rot=0.0126)",
        ha="left", va="top", fontsize=7.9, zorder=10,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fffaf0", edgecolor="#dd6b20", lw=1.2),
    )


def draw_panel_b(ax: plt.Axes, s_press: list[dict], h_press: list[dict]) -> None:
    ax.set_title("B. test-80 Press |Roll| Distribution (240 Paired Episodes/Method)", fontsize=11.5, fontweight="bold", pad=8)
    s_abs = np.array([abs(r["press_roll_deg"]) for r in s_press])
    h_abs = np.array([abs(r["press_roll_deg"]) for r in h_press])
    bins = np.arange(0, 24, 2)

    ax.axvspan(10.0, 15.0, color="#feebc8", alpha=0.45, label="Moderate sag 10°–15° (HAF: 26, Single: 15)")
    ax.axvspan(15.0, 23.0, color="#fed7d7", alpha=0.50, label="Severe tilt > 15° (HAF: 6, Single: 3)")
    ax.hist(s_abs, bins=bins, weights=np.ones_like(s_abs) / len(s_abs) * 100, histtype="step", lw=2.5, color="#2b6cb0", label=f"Single (160 presses): 148/240 ok at 15° (61.7%)")
    ax.hist(h_abs, bins=bins, weights=np.ones_like(h_abs) / len(h_abs) * 100, alpha=0.25, color="#c53030")
    ax.hist(h_abs, bins=bins, weights=np.ones_like(h_abs) / len(h_abs) * 100, histtype="step", lw=2.5, color="#c53030", label=f"HAF Locked (168 presses): 155/240 ok at 15° (64.6%)")

    ax.axvline(10.0, color="#b7791f", ls=":", lw=1.9)
    ax.axvline(15.0, color="#9b2c2c", ls="--", lw=2.2)
    ax.text(10.25, 19.3, "10° Strict\n(133v129)", color="#975a16", fontsize=8.0, fontweight="bold", va="top")
    ax.text(15.25, 19.3, "15° Cutoff\nHAF 155/240 (64.6%)\nSingle 148/240 (61.7%)", color="#9b2c2c", fontsize=8.2, fontweight="bold", va="top")

    ax.set_xlabel("Absolute Camera Roll at Shutter Press (°)", fontsize=10)
    ax.set_ylabel("Share of Shutter Presses (%)", fontsize=10)
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 28)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)


def draw_panel_c(ax: plt.Axes, s_press: list[dict], h_press: list[dict]) -> None:
    ax.set_title("C. Final 1.0s Pre-Press Roll Drift (20 Hz contact_trace, test-80)", fontsize=11.5, fontweight="bold", pad=8)
    h_tilt = [r for r in h_press if r["outcome"] == "tilted"]
    h_succ = [r for r in h_press if r["outcome"] == "success"]

    series = [
        (h_tilt, "#9b2c2c", "-", f"HAF |Roll|>10° Presses (n={len(h_tilt)}): 8.90° -> 13.32°"),
        (h_press, "#dd6b20", "-", f"HAF All Presses (n={len(h_press)}): 4.18° -> 6.38°"),
        (s_press, "#2b6cb0", "--", f"Single All Presses (n={len(s_press)}): 3.93° -> 5.33°"),
        (h_succ, "#2f855a", "-", f"HAF |Roll|<=10° Successes (n={len(h_succ)}): 2.85° -> 4.61°"),
    ]
    ax.axhspan(10.0, 15.0, color="#feebc8", alpha=0.35)
    ax.axhspan(15.0, 16.0, color="#fed7d7", alpha=0.45)
    ax.axhline(10.0, color="#b7791f", ls=":", lw=1.8)
    ax.axhline(15.0, color="#9b2c2c", ls="--", lw=2.0)
    ax.axvline(-0.20, color="#718096", ls=":", lw=1.4)
    ax.text(-0.18, 1.0, "Contact &\nPress Stroke", fontsize=8.2, color="#4a5568", va="bottom")

    for rows, color, ls, lbl in series:
        t, m, sem = trace_curve(rows)
        ax.plot(t, m, color=color, ls=ls, lw=2.3, label=lbl)
        ax.fill_between(t, m - sem, m + sem, color=color, alpha=0.16)

    ax.annotate(
        "10° Strict | 15° Eval Cutoff\n(KV-cached HAF tail drifts into 10–15°)",
        xy=(-0.48, 10.0),
        xytext=(-0.56, 7.5),
        color="#975a16",
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#b7791f", lw=1.5),
    )
    ax.set_xlabel("Time Relative to Shutter Press (s)", fontsize=10)
    ax.set_ylabel("Mean |Roll| ± 1 SEM (°)", fontsize=10)
    ax.set_xlim(-0.96, 0.02)
    ax.set_ylim(0.5, 15.8)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.985), fontsize=8.0, frameon=True)


def draw_panel_d(ax: plt.Axes) -> None:
    ax.set_title("D. Architectural Cause (test-40, Seed 17): KV Cache vs. Roll Control", fontsize=11.5, fontweight="bold", pad=8)
    specs = [
        ("Single\n(10 NFE)", "single_s17_step10000", "#2b6cb0"),
        ("HAF Full\n(No Mask)", "haf_full_s17_step10000", "#805ad5"),
        ("HAF Locked\n(+KV Cache)", "haf_locked_s17_step10000", "#c53030"),
        ("HAF No-Cache\n(Masks Only)", "haf_nocache_s17_step10000", "#2f855a"),
    ]
    pre_m, press_m, p95_m, tilts, succs, presses = [], [], [], [], [], []
    for _, fname, _ in specs:
        rows = load_test40(fname)
        pr = [r for r in rows if r["shutter_pressed"] and len(r.get("contact_trace", [])) == 20]
        abs_pr = np.array([abs(r["press_roll_deg"]) for r in pr])
        pre_m.append(float(np.mean([abs(r["contact_trace"][0][3]) for r in pr])))
        press_m.append(float(abs_pr.mean()))
        p95_m.append(float(np.percentile(abs_pr, 95)))
        tilts.append(sum(1 for r in rows if r["shutter_pressed"] and r["press_aim_error_deg"] <= 5.0 and abs(r["press_roll_deg"]) > 15.0))
        succs.append(sum(1 for r in rows if r["shutter_pressed"] and r["press_aim_error_deg"] <= 5.0 and abs(r["press_roll_deg"]) <= 15.0))
        presses.append(sum(1 for r in rows if r["shutter_pressed"]))

    x = np.arange(len(specs))
    w = 0.25
    b1 = ax.bar(x - w, pre_m, width=w, color="#a0aec0", edgecolor="#2d3748", label="Pre-press (t-0.95s) mean |roll|")
    b2 = ax.bar(x, press_m, width=w, color=[s[2] for s in specs], alpha=0.85, edgecolor="#1a202c", label="At-press mean |roll|")
    b3 = ax.bar(x + w, p95_m, width=w, color="none", hatch="///", edgecolor="#9b2c2c", lw=1.6, label="At-press p95 |roll|")

    ax.axhline(10.0, color="#b7791f", ls=":", lw=1.7, label="10.0° Strict Limit")
    ax.axhline(15.0, color="#9b2c2c", ls="--", lw=1.9, label="15.0° Eval Limit")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    labels = [
        f"{lbl}\n{su}/40 ok (15°), {ti} tilted"
        for (lbl, _, _), su, ti in zip(specs, succs, tilts)
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Absolute Camera Roll (°)", fontsize=10)
    ax.set_ylim(0, 20.5)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(loc="upper left", fontsize=7.9, ncol=2, frameon=True)


def main() -> None:
    s_press = [r for r in load_test80("single") if r["shutter_pressed"]]
    h_press = [r for r in load_test80("haf_locked") if r["shutter_pressed"]]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=200, constrained_layout=True)
    draw_panel_a(axes[0, 0])
    draw_panel_b(axes[0, 1], s_press, h_press)
    draw_panel_c(axes[1, 0], s_press, h_press)
    draw_panel_d(axes[1, 1])

    fig.suptitle(
        "HAF Improves Reach & 15° Success (64.6% vs 61.7%) While Exposing 10°–15° Cantilever Roll Drift",
        fontsize=13.5,
        fontweight="bold",
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
