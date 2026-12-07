#!/usr/bin/env python3
"""Generate publication-grade evaluation plots (PNG + editable SVG) directly from raw A100 JSONL logs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from aggregate_paired import rescore_trial  # noqa: E402

EVAL_DIR = ROOT / "runs_a100" / "evaluation"
LATENCY_PATH = ROOT / "runs_a100" / "latency_a100.json"
OUT_DIR = ROOT / "figures"

MAX_AIM_DEG = 5.0
MAX_ROLL_DEG = 15.0

# Cohesive academic palette matching plot_architectures.py and plot_roll_explanation.py
C_SINGLE = "#2563EB"       # Royal blue
C_SINGLE_LIGHT = "#93C5FD"
C_SINGLE30 = "#0284C7"     # Sky blue
C_HAF = "#DC2626"          # Crimson red
C_HAF_LIGHT = "#FCA5A5"
C_NOCACHE = "#0D9488"      # Teal green (best test-40)
C_FULL = "#7C3AED"         # Purple (no-mask ablation)
C_BUDGET = "#64748B"       # Slate gray (budget control)

C_VALID = "#16A34A"
C_TILTED = "#EA580C"
C_OFFAIM = "#EAB308"
C_TIMEOUT = "#94A3B8"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _configure_rc():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 1.0,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def load_rescored(path: Path, *, max_roll_deg: float = MAX_ROLL_DEG) -> list[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(rescore_trial(json.loads(line), max_aim_deg=MAX_AIM_DEG, max_roll_deg=max_roll_deg))
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    outcomes = {"success": 0, "off_aim": 0, "tilted": 0, "dropped": 0, "timeout": 0}
    aims = []
    rolls = []
    lifts = []
    for r in rows:
        outcomes[r["outcome"]] += 1
        lifts.append(float(r["max_lift_m"]) * 100.0)
        if r["press_aim_error_deg"] is not None:
            aims.append(float(r["press_aim_error_deg"]))
        if r["press_roll_deg"] is not None:
            rolls.append(abs(float(r["press_roll_deg"])))
    presses = outcomes["success"] + outcomes["off_aim"] + outcomes["tilted"]
    return {
        "n": n,
        "success": outcomes["success"],
        "success_pct": 100.0 * outcomes["success"] / n,
        "presses": presses,
        "press_pct": 100.0 * presses / n,
        "cond_acc_pct": 100.0 * outcomes["success"] / presses if presses else 0.0,
        "outcomes": outcomes,
        "mean_aim": float(np.mean(aims)) if aims else float("nan"),
        "p95_aim": float(np.percentile(aims, 95)) if aims else float("nan"),
        "mean_roll": float(np.mean(rolls)) if rolls else float("nan"),
        "p95_roll": float(np.percentile(rolls, 95)) if rolls else float("nan"),
        "mean_lift_cm": float(np.mean(lifts)),
    }


def plot_test80(t80_single: dict[int, dict], t80_haf: dict[int, dict], pooled_s: dict, pooled_h: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.22, wspace=0.26)

    fig.suptitle(
        "Main 3-Seed Evaluation on Unseen test-80 (240 Paired Rollouts / Method, |roll| <= 15 deg)",
        fontsize=15.0,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Seeds 17, 18, 19 across fresh starts 252001-252080  |  Success: shutter > 3.0 mm, aim <= 5.0 deg, |roll| <= 15.0 deg, <= 400 steps",
        ha="center",
        fontsize=9.8,
        color=C_MUTED,
    )

    # --- Panel A: Per-seed & Pooled Success + Press Rates ---
    groups = ["Seed 17\n(n=80)", "Seed 18\n(n=80)", "Seed 19\n(n=80)", "Pooled\n(n=240)"]
    x = np.arange(len(groups))
    w = 0.34

    s_succ = [t80_single[s]["success_pct"] for s in (17, 18, 19)] + [pooled_s["success_pct"]]
    h_succ = [t80_haf[s]["success_pct"] for s in (17, 18, 19)] + [pooled_h["success_pct"]]
    s_press = [t80_single[s]["press_pct"] for s in (17, 18, 19)] + [pooled_s["press_pct"]]
    h_press = [t80_haf[s]["press_pct"] for s in (17, 18, 19)] + [pooled_h["press_pct"]]

    s_sd = float(np.std([t80_single[s]["success_pct"] for s in (17, 18, 19)], ddof=1))
    h_sd = float(np.std([t80_haf[s]["success_pct"] for s in (17, 18, 19)], ddof=1))

    # Background press-rate bars (hatched lighter)
    ax1.bar(
        x - w / 2,
        s_press,
        width=w,
        color="#DBEAFE",
        edgecolor=C_SINGLE,
        linewidth=1.1,
        hatch="///",
        label="Single-Stage: Shutter Press Rate",
        zorder=2,
    )
    ax1.bar(
        x + w / 2,
        h_press,
        width=w,
        color="#FEE2E2",
        edgecolor=C_HAF,
        linewidth=1.1,
        hatch="///",
        label="HAF-SmolVLA: Shutter Press Rate",
        zorder=2,
    )

    # Foreground valid-photo success bars (solid)
    bars_s = ax1.bar(
        x - w / 2,
        s_succ,
        width=w,
        color=C_SINGLE,
        edgecolor="#1E3A8A",
        linewidth=1.1,
        label="Single-Stage: Valid Photo Rate (15 deg)",
        zorder=3,
    )
    bars_h = ax1.bar(
        x + w / 2,
        h_succ,
        width=w,
        color=C_HAF,
        edgecolor="#991B1B",
        linewidth=1.1,
        label="HAF-SmolVLA: Valid Photo Rate (15 deg)",
        zorder=3,
    )

    # Seed SD error bars on Pooled column only
    ax1.errorbar(
        [x[-1] - w / 2],
        [s_succ[-1]],
        yerr=[s_sd],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.6,
        capsize=4.5,
        zorder=5,
    )
    ax1.errorbar(
        [x[-1] + w / 2],
        [h_succ[-1]],
        yerr=[h_sd],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.6,
        capsize=4.5,
        zorder=5,
    )

    # Numeric labels: valid photo inside solid bar (pushed below error bar on Pooled), press rate above hatched top
    for i, (bs, bh) in enumerate(zip(bars_s, bars_h)):
        y_s_lbl = bs.get_height() - (6.8 if i == 3 else 3.6)
        y_h_lbl = bh.get_height() - (7.6 if i == 3 else 3.6)
        ax1.text(
            bs.get_x() + bs.get_width() / 2,
            y_s_lbl,
            f"{s_succ[i]:.1f}%",
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#FFFFFF",
            zorder=6,
        )
        ax1.text(
            bh.get_x() + bh.get_width() / 2,
            y_h_lbl,
            f"{h_succ[i]:.1f}%",
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#FFFFFF",
            zorder=6,
        )
        ax1.text(
            bs.get_x() + bs.get_width() / 2,
            s_press[i] + 1.2,
            f"{s_press[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1E40AF",
            fontweight="bold",
            zorder=6,
        )
        ax1.text(
            bh.get_x() + bh.get_width() / 2,
            h_press[i] + 1.2,
            f"{h_press[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#991B1B",
            fontweight="bold",
            zorder=6,
        )

    ax1.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=1.2, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.5, fontweight="bold", color=C_TEXT)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Percentage of Episodes (%)", fontsize=10.2, fontweight="bold", color=C_TEXT)
    ax1.set_title("A. Per-Seed & Pooled Valid Photo vs. Press Rate", fontsize=11.2, fontweight="bold", color=C_TEXT, pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Pooled delta callout badge
    ax1.text(
        3.0,
        85.5,
        "Pooled Delta (n=240)\nValid: +2.92 pp (p=0.494)\nPress: +3.33 pp (p=0.416)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#F87171", linewidth=1.0),
        zorder=7,
    )

    # --- Panel B: Pooled 240-Episode Outcome Breakdown ---
    methods = ["Single-Stage\nSmolVLA\n(n=240)", "HAF-SmolVLA\nLocked\n(n=240)"]
    y_pos = np.array([1.0, 0.0])
    bar_h = 0.44

    cats = [
        ("success", "Valid Photo (<=15 deg)", C_VALID),
        ("tilted", "Tilted (>15 deg)", C_TILTED),
        ("off_aim", "Off-Aim (>5 deg)", C_OFFAIM),
        ("timeout", "Timeout (400 steps)", C_TIMEOUT),
    ]
    data_list = [pooled_s, pooled_h]
    lefts = np.zeros(2)
    for key, label, color in cats:
        vals = np.array([100.0 * d["outcomes"][key] / d["n"] for d in data_list])
        counts = [d["outcomes"][key] for d in data_list]
        ax2.barh(y_pos, vals, left=lefts, height=bar_h, color=color, edgecolor="#FFFFFF", linewidth=1.2, label=label, zorder=3)
        for idx_m in range(2):
            if vals[idx_m] >= 12.0:
                ax2.text(
                    lefts[idx_m] + vals[idx_m] / 2,
                    y_pos[idx_m],
                    f"{counts[idx_m]}\n({vals[idx_m]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color="#FFFFFF" if key != "off_aim" else C_TEXT,
                    zorder=5,
                )
        lefts += vals

    # Annotate small tilted + off_aim segments cleanly above/below each bar
    ax2.annotate(
        "Tilted: 3 (1.2%) | Off-Aim: 9 (3.8%)",
        xy=(64.0, 1.22),
        xytext=(55.0, 1.48),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color="#9A3412",
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.0),
    )
    ax2.annotate(
        "Tilted: 6 (2.5%) | Off-Aim: 7 (2.9%)",
        xy=(67.3, -0.22),
        xytext=(57.0, -0.52),
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color="#9A3412",
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.0),
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(methods, fontsize=9.5, fontweight="bold", color=C_TEXT)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.95, 1.85)
    ax2.set_xlabel("Share of 240 Paired Episodes (%)", fontsize=10.2, fontweight="bold", color=C_TEXT)
    ax2.set_title("B. Pooled Outcome Breakdown (0 Drops)", fontsize=11.2, fontweight="bold", color=C_TEXT, pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Tail precision callout
    ax2.text(
        50.0,
        -0.83,
        f"Press Tail Aim (p95): HAF {pooled_h['p95_aim']:.2f} deg vs. Single {pooled_s['p95_aim']:.2f} deg   |   "
        f"Mean Lift: {pooled_h['mean_lift_cm']:.1f} vs. {pooled_s['mean_lift_cm']:.1f} cm",
        ha="center",
        va="center",
        fontsize=7.9,
        color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = OUT_DIR / f"eval_test80_3seed_results.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)


def plot_test40(t40: dict[str, dict], latency: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.7), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]}
    )
    fig.subplots_adjust(left=0.055, right=0.935, top=0.83, bottom=0.25, wspace=0.27)

    fig.suptitle(
        "Causal Mechanism Ablations & Compute Controls (test-40, Seed 17, n = 40, |roll| <= 15 deg)",
        fontsize=15.0,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Table 2A: Mask Ablation (HAF Locked vs. HAF Full)  |  Table 2B: Inference Compute (Single 10 vs. 30 NFE)  |  Table 2C: KV-Cache Ablation (HAF Locked vs. No-Cache)",
        ha="center",
        fontsize=9.4,
        color=C_MUTED,
    )

    # --- Panel A: Valid Photo & Shutter Press Rate across the 5 main ablation controls (no budget control) ---
    order = [
        ("haf_nocache", "HAF No-Cache\n(6->18->20D,\nNo KV, 30 NFE)", C_NOCACHE),
        ("haf_locked", "HAF Locked\n(6->18->20D,\n+KV, 32 NFE)", C_HAF),
        ("haf_full", "HAF Full\n(20->20->20D,\nNo Mask, 32 NFE)", C_FULL),
        ("single10", "Single-Stage\n(Baseline,\n10 NFE)", C_SINGLE),
        ("single30", "Single-Stage\n(3x Steps,\n30 NFE)", C_SINGLE30),
    ]
    x = np.arange(len(order))
    w = 0.36

    valid_vals = [t40[k]["success_pct"] for k, _, _ in order]
    press_vals = [t40[k]["press_pct"] for k, _, _ in order]
    colors = [c for _, _, c in order]

    bars_v = ax1.bar(
        x - w / 2,
        valid_vals,
        width=w,
        color=colors,
        edgecolor="#0F172A",
        linewidth=1.0,
        label="Valid Photo Rate (|roll| <= 15 deg)",
        zorder=3,
    )
    bars_p = ax1.bar(
        x + w / 2,
        press_vals,
        width=w,
        color="#FFFFFF",
        edgecolor=colors,
        linewidth=1.5,
        hatch="///",
        label="Shutter Press Rate (Any Press)",
        zorder=3,
    )

    for i, (bv, bp) in enumerate(zip(bars_v, bars_p)):
        k = order[i][0]
        ax1.text(
            bv.get_x() + bv.get_width() / 2,
            bv.get_height() + 1.3,
            f"{valid_vals[i]:.1f}%\n({t40[k]['success']}/40)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color=C_TEXT,
        )
        ax1.text(
            bp.get_x() + bp.get_width() / 2,
            bp.get_height() + 1.3,
            f"{press_vals[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=colors[i],
        )

    # Subtle divider between HAF ablations (left 3) and Single-Stage compute controls (right 2)
    ax1.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=1.2, zorder=1)

    # Bracket 1: Table 2C KV-Cache Ablation (HAF No-Cache highlight)
    ax1.annotate(
        "Table 2C · KV-Cache Ablation\nBest: 72.5% (100% valid, 0 tilted)",
        xy=(0 - w / 2, 82.0),
        xytext=(0.18, 99.5),
        ha="center",
        fontsize=7.7,
        fontweight="bold",
        color="#115E59",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0FDFA", edgecolor=C_NOCACHE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_NOCACHE, lw=1.2),
    )

    # Bracket 2: Table 2A Mask Ablation directly connecting HAF Locked (x=1) and HAF Full (x=2)
    bx0, bx1, by = 1.0, 2.0, 84.5
    ax1.plot([bx0, bx0, bx1, bx1], [82.0, by, by, 65.5], color=C_FULL, lw=1.5, zorder=5)
    ax1.text(
        1.72,
        by + 2.0,
        "Table 2A · Mask Ablation\n+15.0 pp valid / +20.0 pp press",
        ha="center",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F5F3FF", edgecolor=C_FULL, lw=1.0),
        zorder=6,
    )

    # Bracket 3: Table 2B Inference Compute Control connecting Single 10 (x=3) and Single 30 (x=4)
    cx0, cx1, cy = 3.0, 4.0, 81.5
    ax1.plot([cx0, cx0, cx1, cx1], [76.5, cy, cy, 74.5], color="#0369A1", lw=1.4, zorder=5)
    ax1.text(
        (cx0 + cx1) / 2,
        cy + 2.2,
        "Table 2B · 3x NFE Control\n-2.5 pp (no gain)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0F9FF", edgecolor="#38BDF8", lw=1.0),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8.5, fontweight="bold", color=C_TEXT)
    ax1.set_ylim(0, 109)
    ax1.set_ylabel("Percentage of test-40 Episodes (%)", fontsize=10.2, fontweight="bold", color=C_TEXT)
    ax1.set_title("A. Tables 2A-2C: Mask, Compute, & KV-Cache Ablations", fontsize=11.2, fontweight="bold", color=C_TEXT, pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # --- Panel B: Precision (p95 Aim & p95 |Roll|) vs. A100 Inference Latency ---
    lat_items = [
        ("single10", "Single\n(10 NFE)", "single_steps10", C_SINGLE),
        ("single30", "Single\n(30 NFE)", "single_steps30", C_SINGLE30),
        ("haf_locked", "HAF Locked\n(32 NFE)", "haf_steps10", C_HAF),
        ("haf_nocache", "HAF No-Cache\n(30 NFE)", "haf_nocache_steps10", C_NOCACHE),
    ]
    xb = np.arange(len(lat_items))
    wb = 0.28

    p95_aim = [t40[k]["p95_aim"] for k, _, _, _ in lat_items]
    p95_roll = [t40[k]["p95_roll"] for k, _, _, _ in lat_items]
    med_lat = [latency[lk]["worker_inference_seconds"]["median"] for _, _, lk, _ in lat_items]

    ax2.bar(xb - wb / 2, p95_aim, width=wb, color="#3B82F6", edgecolor="#1E3A8A", lw=0.9, label="p95 Press Aim Error (deg)", zorder=3)
    ax2.bar(xb + wb / 2, p95_roll, width=wb, color="#F97316", edgecolor="#9A3412", lw=0.9, label="p95 Press |Roll| (deg)", zorder=3)
    ax2.axhline(15.0, color="#DC2626", ls="--", lw=1.2, label="15 deg Roll Limit", zorder=2)
    ax2.axhline(5.0, color="#1D4ED8", ls=":", lw=1.1, label="5 deg Aim Limit", zorder=2)

    for i in range(len(lat_items)):
        ax2.text(xb[i] - wb / 2, p95_aim[i] - 0.55, f"{p95_aim[i]:.1f}°", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5)
        ax2.text(xb[i] + wb / 2, p95_roll[i] + 0.35, f"{p95_roll[i]:.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9A3412", zorder=5)

    ax2_r = ax2.twinx()
    ax2_r.plot(xb, med_lat, color="#0F172A", marker="D", markersize=6.5, linewidth=2.0, label="Idle A100 Latency (s)", zorder=6)
    ax2_r.axhline(0.80, color="#0F172A", ls="-.", lw=1.0, alpha=0.65, label="0.80 s Chunk Horizon", zorder=2)
    lat_offsets = [(0.0, 0.06), (0.0, 0.055), (-0.22, 0.055), (0.0, 0.055)]
    for i, lv in enumerate(med_lat):
        dx, dy = lat_offsets[i]
        ax2_r.text(xb[i] + dx, lv + dy, f"{lv:.2f}s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A", bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFFDD", ec="none"), zorder=7)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _, _ in lat_items], fontsize=8.6, fontweight="bold", color=C_TEXT)
    ax2.set_ylim(0, 21.5)
    ax2_r.set_ylim(0, 1.18)
    ax2.set_ylabel("Tail Press Error at Shutter (deg, lower = better)", fontsize=9.6, fontweight="bold", color=C_TEXT)
    ax2_r.set_ylabel("Idle A100 Chunk Latency (s)", fontsize=9.6, fontweight="bold", color=C_TEXT, labelpad=8)
    ax2.set_title("B. Tail Precision vs. Idle A100 Latency", fontsize=11.2, fontweight="bold", color=C_TEXT, pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = OUT_DIR / f"eval_test40_ablations.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)


def main() -> None:
    _configure_rc()
    t80_single = {}
    t80_haf = {}
    all_s = []
    all_h = []
    for seed in (17, 18, 19):
        rs = load_rescored(EVAL_DIR / "test80" / f"single_s{seed}_step10000.jsonl")
        rh = load_rescored(EVAL_DIR / "test80" / f"haf_locked_s{seed}_step10000.jsonl")
        t80_single[seed] = summarize(rs)
        t80_haf[seed] = summarize(rh)
        all_s.extend(rs)
        all_h.extend(rh)
    pooled_s = summarize(all_s)
    pooled_h = summarize(all_h)

    # Strict cross-check against EXPERIMENT_RESULTS.md
    assert pooled_s["success"] == 148 and pooled_s["presses"] == 160, pooled_s
    assert pooled_h["success"] == 155 and pooled_h["presses"] == 168, pooled_h

    t40_files = {
        "single10": "single_s17_step10000.jsonl",
        "single30": "single_s17_steps30.jsonl",
        "haf_locked": "haf_locked_s17_step10000.jsonl",
        "haf_full": "haf_full_s17_step10000.jsonl",
        "haf_nocache": "haf_nocache_s17_step10000.jsonl",
        "budget": "haf_locked_s17_budget_matched.jsonl",
    }
    t40 = {k: summarize(load_rescored(EVAL_DIR / "test40" / fn)) for k, fn in t40_files.items()}
    assert t40["haf_nocache"]["success"] == 29
    assert t40["haf_locked"]["success"] == 28
    assert t40["single10"]["success"] == 27
    assert t40["single30"]["success"] == 26
    assert t40["haf_full"]["success"] == 22
    assert t40["budget"]["success"] == 7

    latency = json.loads(LATENCY_PATH.read_text())

    plot_test80(t80_single, t80_haf, pooled_s, pooled_h)
    plot_test40(t40, latency)
    print("VERIFIED_AND_PLOTTED_OK")
    print("POOLED_SINGLE:", pooled_s)
    print("POOLED_HAF:", pooled_h)
    for k, v in t40.items():
        print(f"T40_{k}:", v)


if __name__ == "__main__":
    main()
