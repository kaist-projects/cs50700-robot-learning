#!/usr/bin/env python3
"""Generate matched high-DPI PNG and editable SVG architecture diagrams for Original SmolVLA and HAF-SmolVLA."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent / "cs50700-robot-learning"
POSTER_PATH = ROOT / "rollout_videos" / "success_01_seed252053_success_poster.jpg"
WORKCELL_PATH = REPO_ROOT / "docs" / "images" / "readme" / "franka-panda-workcell.png"
OUT_DIR = ROOT / "figures"

# Consistent high-contrast academic palette
C_BG = "#FFFFFF"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"

C_FROZEN_BG = "#EBF3FB"
C_FROZEN_BD = "#2B5B84"
C_FROZEN_BADGE = "#1E40AF"

C_TRAIN_BG = "#FEF3C7"
C_TRAIN_BD = "#B45309"

C_ODD_BG = "#EEF2FF"
C_ODD_BD = "#3730A3"

C_EVEN_BG = "#ECFDF5"
C_EVEN_BD = "#047857"

C_HAF_ATTN_BG = "#FFF7ED"
C_HAF_ATTN_BD = "#C2410C"

C_LOSS_BG = "#F8FAFC"
C_LOSS_BD = "#64748B"

# 20D Action subspace colors
C_XYZ = "#0D9488"    # Teal: Position XYZ (6D)
C_ROT = "#2563EB"    # Royal Blue: Orientation Rot6D (12D)
C_GRIP = "#DC2626"   # Crimson: Grippers (2D)
C_PAD = "#E2E8F0"    # Zeroed / inactive dims


def _configure_rc():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",  # keep editable text in SVG exports
            "axes.edgecolor": "none",
            "figure.facecolor": C_BG,
            "savefig.facecolor": C_BG,
        }
    )


def _load_images():
    assert POSTER_PATH.is_file(), f"Missing poster image: {POSTER_PATH}"
    assert WORKCELL_PATH.is_file(), f"Missing workcell image: {WORKCELL_PATH}"
    poster = Image.open(POSTER_PATH).convert("RGB")
    # Exact panel crops matching record_rollout_videos.py (HEADER_H=52, TITLE_H=26, PANEL_SIZE=448)
    cams = {
        "table_cam": np.asarray(poster.crop((0, 78, 448, 526))),
        "left_wrist_cam": np.asarray(poster.crop((0, 552, 448, 1000))),
        "right_wrist_cam": np.asarray(poster.crop((448, 552, 896, 1000))),
    }
    workcell = np.asarray(Image.open(WORKCELL_PATH).convert("RGB"))
    return cams, workcell


def _new_canvas():
    fig = plt.figure(figsize=(16, 9), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 9.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = C_BORDER,
    lw: float = 1.4,
    ls: str = "-",
    r: float = 0.10,
    z: float = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def _badge(ax, x: float, y: float, text: str, *, fc: str, tc: str = "#FFFFFF", fontsize: float = 7.0, w: float = 0.92, h: float = 0.24, z: float = 6):
    _box(ax, x, y, w, h, fc=fc, ec="none", lw=0.0, r=0.06, z=z)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=tc, zorder=z + 1)


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#334155",
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 11.0,
    z: float = 5,
):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=ms / 10.0,
        zorder=z,
    )
    ax.add_patch(arr)
    return arr


def _image_tile(ax, img: np.ndarray, x: float, y: float, w: float, h: float, label: str, *, fontsize: float = 7.5, ec: str = "#64748B", z: float = 4):
    _box(ax, x - 0.03, y - 0.03, w + 0.06, h + 0.06, fc="#FFFFFF", ec=ec, lw=1.0, r=0.05, z=z - 1)
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=z)
    if label:
        _box(ax, x + 0.03, y + 0.03, w - 0.06, 0.21, fc="#0F172ACC", ec="none", lw=0.0, r=0.03, z=z + 1)
        ax.text(x + w / 2, y + 0.135, label, ha="center", va="center", fontsize=fontsize, color="#FFFFFF", fontweight="bold", zorder=z + 2)


def _action_bar(ax, x: float, y: float, w: float, h: float, *, active_xyz: bool, active_rot: bool, active_grip: bool, label_dims: bool = True, z: float = 5):
    """Draw a proportional 20D physical action bar (6D XYZ | 12D Rot6D | 2D Grip) inside (x, y, w, h)."""
    fracs = [6 / 20, 12 / 20, 2 / 20]
    fills = [
        C_XYZ if active_xyz else C_PAD,
        C_ROT if active_rot else C_PAD,
        C_GRIP if active_grip else C_PAD,
    ]
    labels = ["6D XYZ", "12D Rot6D", "2D"]
    cur_x = x
    for frac, fill, lbl in zip(fracs, fills, labels):
        sw = w * frac
        rect = Rectangle((cur_x, y), sw, h, facecolor=fill, edgecolor="#FFFFFF", linewidth=1.0, zorder=z)
        ax.add_patch(rect)
        if label_dims and sw >= 0.30:
            tc = "#FFFFFF" if fill != C_PAD else "#64748B"
            ax.text(cur_x + sw / 2, y + h / 2, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc, zorder=z + 1)
        cur_x += sw
    _box(ax, x, y, w, h, fc="none", ec="#334155", lw=0.9, r=0.02, z=z + 2)


def _draw_legend(ax, *, include_cross_stage: bool):
    _box(ax, 0.25, 0.14, 15.50, 0.44, fc="#F8FAFC", ec=C_BORDER, lw=1.0, r=0.08, z=2)
    items = [
        (C_FROZEN_BG, C_FROZEN_BD, "Frozen Module (VLM / Encoders)"),
        (C_TRAIN_BG, C_TRAIN_BD, "Trainable Module (Expert / State Proj)"),
        (C_XYZ, C_XYZ, "Pos XYZ (6D: L[0:3], R[10:13])"),
        (C_ROT, C_ROT, "Orient Rot6D (12D: L[3:9], R[13:19])"),
        (C_GRIP, C_GRIP, "Grippers (2D: L[9], R[19])"),
    ]
    if include_cross_stage:
        items.append((C_HAF_ATTN_BG, C_HAF_ATTN_BD, "Causal Cross-Stage KV Attn (Even L)"))
    else:
        items.append((C_ODD_BG, C_ODD_BD, "VLM Cross-Attn (Odd Layers 1,3..15)"))

    xs = np.linspace(0.45, 12.95, len(items))
    for xi, (fc, ec, label) in zip(xs, items):
        _box(ax, xi, 0.27, 0.22, 0.18, fc=fc, ec=ec, lw=1.2, r=0.03, z=3)
        ax.text(xi + 0.30, 0.36, label, ha="left", va="center", fontsize=7.8, color=C_TEXT)


def build_original_smolvla(cams: dict[str, np.ndarray], workcell: np.ndarray) -> None:
    fig, ax = _new_canvas()

    # Header
    ax.text(
        0.25,
        8.66,
        "Original SmolVLA Architecture — Single-Stage Simultaneous Flow Matching (20D)",
        ha="left",
        va="center",
        fontsize=17.5,
        fontweight="bold",
        color=C_TEXT,
    )
    ax.text(
        0.25,
        8.30,
        "SmolVLM2-500M prefix cached once; a 16-layer flow-matching expert denoises all 20 physical action DOFs jointly in K = 10 Euler steps (0.30 s / chunk on A100).",
        ha="left",
        va="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    # Zone 1: Multimodal Observations (x = 0.25 .. 3.55)
    _box(ax, 0.25, 0.72, 3.30, 7.30, fc="#FAFCFF", ec=C_BORDER, lw=1.3, r=0.14, z=1)
    ax.text(1.90, 7.77, "1. Multimodal Observations", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEXT)

    # 3 RGB Views
    _box(ax, 0.42, 4.18, 2.96, 3.34, fc=C_FROZEN_BG, ec=C_FROZEN_BD, lw=1.2, r=0.10, z=2)
    ax.text(0.54, 7.31, "3 RGB Views (224x224)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_FROZEN_BD)
    _badge(ax, 2.52, 7.18, "FROZEN", fc=C_FROZEN_BADGE, fontsize=6.6, w=0.76, h=0.22)
    _image_tile(ax, cams["table_cam"], 0.56, 5.74, 1.24, 1.24, "table_cam", fontsize=7.0)
    _image_tile(ax, cams["left_wrist_cam"], 1.98, 5.74, 1.24, 1.24, "left_wrist", fontsize=7.0)
    _image_tile(ax, cams["right_wrist_cam"], 0.56, 4.34, 1.24, 1.24, "right_wrist", fontsize=7.0)
    _box(ax, 1.96, 4.44, 1.28, 1.04, fc="#FFFFFF", ec=C_FROZEN_BD, lw=1.0, r=0.07, z=3)
    ax.text(2.60, 5.13, "SigLIP Vision\nEncoder", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_TEXT, zorder=4)
    ax.text(2.60, 4.66, "Visual tokens", ha="center", va="center", fontsize=7.6, color=C_MUTED, zorder=4)

    # Task Instruction
    _box(ax, 0.42, 2.56, 2.96, 1.42, fc=C_FROZEN_BG, ec=C_FROZEN_BD, lw=1.2, r=0.10, z=2)
    ax.text(0.54, 3.77, "Language Instruction", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_FROZEN_BD)
    _badge(ax, 2.52, 3.64, "FROZEN", fc=C_FROZEN_BADGE, fontsize=6.6, w=0.76, h=0.22)
    _box(ax, 0.54, 2.66, 2.72, 0.90, fc="#FFFFFF", ec="#94A3B8", lw=0.9, r=0.06, z=3)
    ax.text(1.90, 3.28, '"Pick up the camera, aim at the', ha="center", va="center", fontsize=8.2, color=C_TEXT, style="italic", zorder=4)
    ax.text(1.90, 3.04, 'target, and press the shutter."', ha="center", va="center", fontsize=8.2, color=C_TEXT, style="italic", zorder=4)
    ax.text(1.90, 2.79, "SmolLM2 Tokenizer (max 48 tokens)", ha="center", va="center", fontsize=7.3, color=C_MUTED, zorder=4)

    # Robot State
    _box(ax, 0.42, 0.90, 2.96, 1.48, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=1.3, r=0.10, z=2)
    ax.text(0.54, 2.16, "Robot State (18D -> 32D)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_TRAIN_BD)
    _badge(ax, 2.38, 2.04, "TRAINABLE", fc=C_TRAIN_BD, fontsize=6.5, w=0.90, h=0.22)
    ax.text(1.90, 1.72, "L/R 7-DoF joints + 2 finger pos\n(z-scored, zero-padded 18..31)", ha="center", va="center", fontsize=7.8, color=C_TEXT, zorder=4)
    _box(ax, 0.62, 1.02, 2.56, 0.40, fc="#FFFFFF", ec=C_TRAIN_BD, lw=1.0, r=0.06, z=3)
    ax.text(1.90, 1.22, "state_proj: Linear(32 -> 960)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_TEXT, zorder=4)

    # Zone 2: Frozen VLM Backbone (x = 3.85 .. 6.65)
    _box(ax, 3.85, 1.50, 2.80, 6.52, fc=C_FROZEN_BG, ec=C_FROZEN_BD, lw=1.5, r=0.14, z=1)
    ax.text(5.25, 7.77, "2. Shared VLM Prefix", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEXT)
    _badge(ax, 4.49, 7.28, "FROZEN BACKBONE", fc=C_FROZEN_BADGE, fontsize=7.2, w=1.52, h=0.25)

    # Prefix Token Stack
    _box(ax, 4.08, 5.95, 2.34, 1.12, fc="#FFFFFF", ec=C_FROZEN_BD, lw=1.1, r=0.08, z=2)
    ax.text(5.25, 6.84, "Multimodal Prefix Tokens", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEXT)
    _box(ax, 4.20, 6.12, 0.68, 0.48, fc="#DBEAFE", ec=C_FROZEN_BD, lw=0.9, r=0.04, z=3)
    ax.text(4.54, 6.36, "Vision", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_FROZEN_BD, zorder=4)
    _box(ax, 4.94, 6.12, 0.64, 0.48, fc="#E0E7FF", ec="#3730A3", lw=0.9, r=0.04, z=3)
    ax.text(5.26, 6.36, "Text", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#3730A3", zorder=4)
    _box(ax, 5.64, 6.12, 0.66, 0.48, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=1.0, r=0.04, z=3)
    ax.text(5.97, 6.36, "State", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TRAIN_BD, zorder=4)

    # SmolVLM2 Transformer Box
    _box(ax, 4.08, 3.88, 2.34, 1.76, fc="#FFFFFF", ec=C_FROZEN_BD, lw=1.3, r=0.10, z=2)
    ax.text(5.25, 5.32, "SmolVLM2-500M", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_TEXT)
    ax.text(5.25, 4.96, "16 Transformer Layers\nhidden dim d = 960", ha="center", va="center", fontsize=8.4, color=C_MUTED)
    _box(ax, 4.28, 4.06, 1.94, 0.56, fc="#EFF6FF", ec="#93C5FD", lw=0.9, r=0.06, z=3)
    ax.text(5.25, 4.34, "Encoded Once per Chunk\n(Computed 1x, Reused 10x)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_FROZEN_BD, zorder=4)

    # KV Cache P_t Box
    _box(ax, 4.08, 1.80, 2.34, 1.74, fc="#E0E7FF", ec=C_ODD_BD, lw=1.4, r=0.10, z=2)
    ax.text(5.25, 3.24, "VLM Prefix KV Cache", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_ODD_BD)
    ax.text(5.25, 2.86, "P_t = {(K_l, V_l)}_{l=0..15}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEXT)
    ax.text(5.25, 2.24, "Attended via Cross-Attn\nat Odd Expert Layers\n(Layers 1, 3, ..., 15)", ha="center", va="center", fontsize=8.0, color=C_MUTED)

    # Arrows Zone 1 -> Zone 2
    _arrow(ax, 3.38, 6.00, 4.08, 6.45, color=C_FROZEN_BD, lw=1.5)
    _arrow(ax, 3.38, 3.20, 4.08, 6.26, color=C_FROZEN_BD, lw=1.5, rad=0.12)
    _arrow(ax, 3.38, 1.30, 4.08, 6.18, color=C_TRAIN_BD, lw=1.6, rad=0.16)
    _arrow(ax, 5.25, 5.95, 5.25, 5.64, color=C_FROZEN_BD, lw=1.5)
    _arrow(ax, 5.25, 3.88, 5.25, 3.54, color=C_ODD_BD, lw=1.6)

    # Zone 3: Single-Stage Action Expert (x = 6.95 .. 12.55)
    _box(ax, 6.95, 0.72, 5.60, 7.30, fc="#FFFDF7", ec=C_TRAIN_BD, lw=1.5, r=0.14, z=1)
    ax.text(9.75, 7.77, "3. Single-Stage Flow-Matching Action Expert", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEXT)
    _badge(ax, 9.05, 7.32, "TRAINABLE (~100M)", fc=C_TRAIN_BD, fontsize=7.0, w=1.40, h=0.23)

    # Top input row: Noise x_t + Timestep t -> action_in_proj + Time MLP
    _box(ax, 7.18, 6.32, 2.38, 0.86, fc="#FFFFFF", ec=C_TRAIN_BD, lw=1.1, r=0.08, z=2)
    ax.text(8.37, 6.90, "Noisy Action Chunk x_t", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_TEXT)
    ax.text(8.37, 6.56, "x_1 ~ N(0, I) in R^(16 x 32)\nFlow time t in [1 -> 0]", ha="center", va="center", fontsize=7.8, color=C_MUTED)

    _box(ax, 9.94, 6.32, 2.38, 0.86, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=1.1, r=0.08, z=2)
    ax.text(11.13, 6.90, "Suffix Embedding (d = 720)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TRAIN_BD)
    ax.text(11.13, 6.56, "action_in_proj(32->720)\n+ Sinusoidal Time MLP", ha="center", va="center", fontsize=7.8, color=C_TEXT)
    _arrow(ax, 9.56, 6.75, 9.94, 6.75, color=C_TRAIN_BD, lw=1.5)

    # 16-Layer Alternating Block Diagram
    _box(ax, 7.18, 3.22, 5.14, 2.86, fc="#FFFFFF", ec=C_TRAIN_BD, lw=1.3, r=0.10, z=2)
    ax.text(9.75, 5.84, "16 Alternating Expert Layers (d = 720 = 0.75 x 960)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEXT)

    # Even Layer block
    _box(ax, 7.36, 4.62, 4.78, 1.00, fc=C_EVEN_BG, ec=C_EVEN_BD, lw=1.2, r=0.08, z=3)
    ax.text(7.52, 5.38, "Even Layers (0, 2, ..., 14): Causal Self-Attention", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_EVEN_BD)
    ax.text(7.52, 4.94, "Causal 16 x 16 self-attention across chunk timesteps h = 0..15  +  SwiGLU FFN\nQueries, Keys, Values from current single-stage chunk only (no stage history)", ha="left", va="center", fontsize=7.8, color=C_TEXT)

    # Odd Layer block
    _box(ax, 7.36, 3.40, 4.78, 1.02, fc=C_ODD_BG, ec=C_ODD_BD, lw=1.2, r=0.08, z=3)
    ax.text(7.52, 4.18, "Odd Layers (1, 3, ..., 15): VLM Cross-Attention", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_ODD_BD)
    ax.text(7.52, 3.74, "Q = Action Suffix (720D)  <-  K, V = VLM Prefix Cache P_t (960D)  +  SwiGLU FFN\nConditions trajectory generation directly on vision, text, and robot state", ha="left", va="center", fontsize=7.8, color=C_TEXT)

    _arrow(ax, 11.13, 6.32, 10.60, 6.08, color=C_TRAIN_BD, lw=1.5)
    # Arrow from P_t to Odd Cross-Attention
    _arrow(ax, 6.42, 2.68, 7.36, 3.88, color=C_ODD_BD, lw=1.8, rad=-0.12)
    ax.text(6.80, 3.55, "P_t", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_ODD_BD, bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec=C_ODD_BD, lw=0.8))

    # Output Head + Euler ODE Loop
    _box(ax, 7.18, 2.04, 5.14, 0.98, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=1.2, r=0.08, z=2)
    ax.text(7.38, 2.80, "action_out_proj (720 -> 32)  +  10-Step Euler ODE Solver", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_TRAIN_BD)
    ax.text(
        7.38,
        2.36,
        "v_t = Expert(x_t, t, P_t)   |   x_{t - dt} = x_t - 0.1 * v_t\n"
        "10 Euler NFE total  |  0.301 s median inference on A100 (vs. 0.80 s chunk)",
        ha="left",
        va="center",
        fontsize=7.8,
        color=C_TEXT,
        linespacing=1.35,
    )
    _arrow(ax, 9.75, 3.22, 9.75, 3.02, color=C_TRAIN_BD, lw=1.5)

    # Bottom Loss Box
    _box(ax, 7.18, 0.90, 5.14, 1.00, fc=C_LOSS_BG, ec=C_LOSS_BD, lw=1.1, ls="--", r=0.08, z=2)
    ax.text(9.75, 1.62, "Single-Stage Conditional Flow-Matching Loss (All 20D Simultaneously)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEXT)
    ax.text(9.75, 1.24, r"$\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t, \epsilon}\left[\,\|v_\theta(x_t, t, P_t) - (\epsilon - a)\|_{20\mathrm{D}}^2\,\right]$   where $x_t = (1 - t)a + t\epsilon$", ha="center", va="center", fontsize=9.0, color=C_TEXT)

    # Zone 4: Executed Action Chunk & Task Result (x = 12.85 .. 15.75)
    _box(ax, 12.85, 0.72, 2.90, 7.30, fc="#FAFCFF", ec=C_BORDER, lw=1.3, r=0.14, z=1)
    ax.text(14.30, 7.77, "4. Single-Stage Output", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEXT)

    _box(ax, 13.03, 5.64, 2.54, 1.78, fc="#FFFFFF", ec="#334155", lw=1.2, r=0.10, z=2)
    ax.text(14.30, 7.18, "Executed Chunk A (16 x 20D)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_TEXT)
    _action_bar(ax, 13.18, 6.54, 2.24, 0.42, active_xyz=True, active_rot=True, active_grip=True)
    ax.text(14.30, 6.08, "XYZ, Rot6D, and Gripper\ndecoded simultaneously\n(0.80 s horizon @ 20 Hz)", ha="center", va="center", fontsize=7.9, color=C_MUTED)

    _arrow(ax, 12.32, 2.56, 13.03, 6.50, color="#334155", lw=1.8, rad=-0.14)

    _image_tile(ax, workcell, 13.06, 3.44, 2.48, 1.86, "Bimanual-CameraShutter", fontsize=7.6)

    # Empirical Summary Box
    _box(ax, 13.03, 0.90, 2.54, 2.30, fc="#F8FAFC", ec="#475569", lw=1.2, r=0.10, z=2)
    ax.text(14.30, 2.94, "Baseline Empirical Summary", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEXT)
    ax.text(
        13.16,
        2.54,
        "- NFE / Chunk: 10 (0.301 s A100)\n"
        "- A100 Train (10k): 43.1 min\n"
        "- test-80 Valid (15 deg): 61.67%\n"
        "- test-80 Presses: 66.67%\n"
        "- Failure mode: 80/240 timeouts\n"
        "  & higher p95 aim error (5.99 deg)",
        ha="left",
        va="top",
        fontsize=7.9,
        color=C_TEXT,
        linespacing=1.42,
    )

    _draw_legend(ax, include_cross_stage=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "smolvla_original_architecture.png"
    svg_path = OUT_DIR / "smolvla_original_architecture.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


def build_haf_smolvla(cams: dict[str, np.ndarray], workcell: np.ndarray) -> None:
    fig, ax = _new_canvas()

    # Header
    ax.text(
        0.25,
        8.66,
        "HAF-SmolVLA Architecture — Cumulative Action Flows (6D -> 18D -> 20D)",
        ha="left",
        va="center",
        fontsize=17.5,
        fontweight="bold",
        color=C_TEXT,
    )
    ax.text(
        0.25,
        8.30,
        "One shared 16-layer SmolVLA action expert runs 3 cumulative stages conditioned on frozen VLM prefix P_t and clean causal cross-stage KV caches C_t^(1), C_t^(2).",
        ha="left",
        va="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    # Zone 1: Shared VLM Prefix (x = 0.25 .. 2.85)
    _box(ax, 0.25, 0.72, 2.60, 7.30, fc=C_FROZEN_BG, ec=C_FROZEN_BD, lw=1.4, r=0.14, z=1)
    ax.text(1.55, 7.77, "1. Shared Prefix (1x)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_TEXT)
    _badge(ax, 0.85, 7.34, "COMPUTED ONCE", fc=C_FROZEN_BADGE, fontsize=6.7, w=1.40, h=0.22)

    # Compact 3 camera views
    _image_tile(ax, cams["table_cam"], 0.42, 6.08, 1.06, 1.06, "table", fontsize=6.8)
    _image_tile(ax, cams["left_wrist_cam"], 1.62, 6.08, 1.06, 1.06, "left_w", fontsize=6.8)
    _image_tile(ax, cams["right_wrist_cam"], 0.42, 4.90, 1.06, 1.06, "right_w", fontsize=6.8)

    # Language pill next to right_w
    _box(ax, 1.60, 4.90, 1.10, 1.06, fc="#FFFFFF", ec=C_FROZEN_BD, lw=1.0, r=0.07, z=2)
    ax.text(2.15, 5.66, "Task Text", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_FROZEN_BD)
    ax.text(2.15, 5.25, '"Aim camera\n& press\nshutter"', ha="center", va="center", fontsize=7.2, color=C_TEXT, style="italic")

    # State proj box
    _box(ax, 0.42, 3.74, 2.26, 0.96, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=1.2, r=0.08, z=2)
    ax.text(1.55, 4.46, "18D State -> state_proj", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_TRAIN_BD)
    ax.text(1.55, 4.02, "Trainable Linear(32->960)\n(differentiable in Stage 1-3)", ha="center", va="center", fontsize=7.4, color=C_TEXT)

    # VLM Box
    _box(ax, 0.42, 2.38, 2.26, 1.12, fc="#FFFFFF", ec=C_FROZEN_BD, lw=1.2, r=0.09, z=2)
    ax.text(1.55, 3.22, "SmolVLM2-500M [Frozen]", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_FROZEN_BD)
    ax.text(1.55, 2.74, "16 Layers, d = 960\nSigLIP + SmolLM2 prefix", ha="center", va="center", fontsize=7.7, color=C_MUTED)

    # P_t output cache box
    _box(ax, 0.42, 0.92, 2.26, 1.24, fc="#E0E7FF", ec=C_ODD_BD, lw=1.4, r=0.09, z=2)
    ax.text(1.55, 1.88, "Shared VLM KV Cache P_t", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ODD_BD)
    ax.text(1.55, 1.34, "Broadcast to Odd Layers\n(1, 3, ..., 15) of ALL 3 Stages\n& Stage-1/2 Clean Encodes", ha="center", va="center", fontsize=7.4, color=C_TEXT)

    _arrow(ax, 1.55, 3.74, 1.55, 3.50, color=C_TRAIN_BD, lw=1.4)
    _arrow(ax, 1.55, 2.38, 1.55, 2.16, color=C_ODD_BD, lw=1.5)

    # Zone 2 Container (x = 3.05 .. 13.05)
    _box(ax, 3.05, 0.72, 10.00, 7.30, fc="#FFFDF7", ec=C_TRAIN_BD, lw=1.5, r=0.14, z=1)
    ax.text(8.05, 7.77, "2. Three Cumulative Stages Sharing One 16-Layer Action Expert (d = 720)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_TEXT)

    # Top VLM P_t broadcast bus across the 3 stages
    bus_y = 7.42
    ax.plot([2.68, 2.94, 2.94, 11.40], [1.54, 1.54, bus_y, bus_y], color=C_ODD_BD, lw=1.7, zorder=4)
    ax.text(3.60, bus_y + 0.14, "Shared VLM Prefix KV Cache P_t -> Odd Layers (1, 3, ..., 15)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_ODD_BD)

    stages = [
        {
            "x": 3.22,
            "title": "Stage 1: Position (6D)",
            "mask_lbl": "m_1: L/R XYZ [0:3, 10:13]",
            "xyz": True,
            "rot": False,
            "grip": False,
            "noise": "Noise eps^(1), Flow t_1",
            "even_txt": "Even L (0,2..14): Self-Attn\n(Stage-1 tokens only; causal)",
            "head": "Head W_out^(1) -> A^(1) (6D)\nRe-encode t=0 -> C_t^(1) (P+0..15)",
            "even_fc": C_EVEN_BG,
            "even_ec": C_EVEN_BD,
        },
        {
            "x": 6.50,
            "title": "Stage 2: + Orientation (18D)",
            "mask_lbl": "m_2: Revise XYZ + Add 12D Rot6D",
            "xyz": True,
            "rot": True,
            "grip": False,
            "noise": "Noise eps^(2), Flow t_2",
            "even_txt": "Even L: Causal Cross-Stage Attn\nreads [C_t^(1), Stage 2] (step h <= h)",
            "head": "Head W_out^(2) -> A^(2) (18D)\nRe-encode t=0 -> C_t^(2) (P+16..31)",
            "even_fc": C_HAF_ATTN_BG,
            "even_ec": C_HAF_ATTN_BD,
        },
        {
            "x": 9.78,
            "title": "Stage 3: + Grippers (20D)",
            "mask_lbl": "m_3: Full 20D (XYZ+Rot+Grip)",
            "xyz": True,
            "rot": True,
            "grip": True,
            "noise": "Noise eps^(3), Flow t_3",
            "even_txt": "Even L: Causal Cross-Stage Attn\nreads [C_t^(1), C_t^(2), Stage 3] (0..h)",
            "head": "Head W_out^(3) -> A^(3) (20D)\nONLY A^(3) executed on robots!",
            "even_fc": C_HAF_ATTN_BG,
            "even_ec": C_HAF_ATTN_BD,
        },
    ]

    card_w = 2.98
    for idx, st in enumerate(stages):
        sx = st["x"]
        cx = sx + card_w / 2
        _box(ax, sx, 2.58, card_w, 4.58, fc="#FFFFFF", ec=C_TRAIN_BD, lw=1.3, r=0.11, z=2)
        ax.text(cx, 6.95, st["title"], ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_TEXT)

        # Bus drop arrow to Odd Layer box inside this stage
        _arrow(ax, cx, bus_y, cx, 7.16, color=C_ODD_BD, lw=1.5)

        # Mask bar
        _action_bar(ax, sx + 0.16, 6.32, card_w - 0.32, 0.34, active_xyz=st["xyz"], active_rot=st["rot"], active_grip=st["grip"])
        ax.text(cx, 6.13, st["mask_lbl"], ha="center", va="center", fontsize=7.5, color=C_MUTED)

        # Noise + Stage Embedding box
        _box(ax, sx + 0.14, 5.46, card_w - 0.28, 0.50, fc=C_TRAIN_BG, ec=C_TRAIN_BD, lw=0.9, r=0.06, z=3)
        ax.text(cx, 5.71, f"{st['noise']}\n+ Stage e_{idx+1} & Layer Emb (16x720)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_TEXT, zorder=4)

        # Shared Action Expert container
        _box(ax, sx + 0.14, 3.48, card_w - 0.28, 1.84, fc="#F8FAFC", ec="#475569", lw=1.0, r=0.08, z=3)
        ax.text(cx, 5.14, "Shared Expert (10 Euler Steps)", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_TEXT, zorder=4)

        # Odd cross-attn
        _box(ax, sx + 0.24, 4.40, card_w - 0.48, 0.54, fc=C_ODD_BG, ec=C_ODD_BD, lw=1.0, r=0.06, z=4)
        ax.text(cx, 4.67, "Odd L (1,3..15): VLM Cross-Attn\nQ = Stage Action <- K,V = P_t", ha="center", va="center", fontsize=7.2, color=C_ODD_BD, fontweight="bold", zorder=5)

        # Even self / cross-stage attn
        _box(ax, sx + 0.24, 3.60, card_w - 0.48, 0.68, fc=st["even_fc"], ec=st["even_ec"], lw=1.1, r=0.06, z=4)
        ax.text(cx, 3.94, st["even_txt"], ha="center", va="center", fontsize=7.2, color=st["even_ec"], fontweight="bold", zorder=5)

        # Output Head & Clean Cache Re-encode box
        out_fc = "#ECFDF5" if idx == 2 else "#FFF7ED"
        out_ec = C_EVEN_BD if idx == 2 else C_HAF_ATTN_BD
        _box(ax, sx + 0.14, 2.70, card_w - 0.28, 0.64, fc=out_fc, ec=out_ec, lw=1.1, r=0.06, z=3)
        ax.text(cx, 3.02, st["head"], ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_TEXT, zorder=4)

        _arrow(ax, cx, 5.46, cx, 5.32, color=C_TRAIN_BD, lw=1.3)
        _arrow(ax, cx, 3.48, cx, 3.34, color=out_ec, lw=1.3)

    # Cross-Stage KV Cache arrows C_t^(1) -> Stage 2 and C_t^(2) -> Stage 3
    _arrow(ax, 6.06, 3.02, 6.74, 3.96, color=C_HAF_ATTN_BD, lw=1.8, rad=-0.16)
    ax.text(6.35, 3.48, "C_t^(1)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_HAF_ATTN_BD, bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=C_HAF_ATTN_BD, lw=0.8), zorder=7)

    _arrow(ax, 9.34, 3.02, 10.02, 4.02, color=C_HAF_ATTN_BD, lw=1.8, rad=-0.16)
    ax.text(9.63, 3.48, "C_t^(2)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_HAF_ATTN_BD, bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=C_HAF_ATTN_BD, lw=0.8), zorder=7)

    # C_t^(1) bypass route along y=2.30, up the Stage 2/3 gap (x=9.63), and into Stage 3 Even Layer left edge (no box overlap)
    ax.plot([4.71, 4.71, 9.63, 9.63], [2.70, 2.30, 2.30, 3.74], color=C_HAF_ATTN_BD, lw=1.5, ls="--", zorder=4)
    _arrow(ax, 9.63, 3.74, 10.02, 3.74, color=C_HAF_ATTN_BD, lw=1.5, ls="--")
    ax.text(7.20, 2.30, "C_t^(1) also routes into Stage 3 Even Layers (causal mask: step h <= h)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_HAF_ATTN_BD, bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec=C_HAF_ATTN_BD, lw=0.8), zorder=6)

    # Bottom SmolVLA Adaptations Strip (4 cards inside y = 0.86 .. 2.02)
    adaptations = [
        ("1. Even-Only Causal Attn", "Even layers read prior KVs (0..h causal;\nblocks clamped tail leakage); odd VLM-only"),
        ("2. Sum Stage Loss (Eq. 9)", "L = L1 + L2 + L3; restores 1.0x Stage-3\ngripper gradient + zero-vel on masked dims"),
        ("3. Stage Heads + Layer Emb", "3 output heads W_out^(s) + 16x3x720 emb\npersist past Layer 15 VLM cross-attention"),
        ("4. Train Cache Noise / NoCache", "0.015 clean-cache noise (no_grad encode);\nNoCache omits C_t (72.5% test-40, 0 tilted)"),
    ]
    ax_x0 = 3.22
    aw = 2.30
    agap = 0.14
    for i, (atitle, abody) in enumerate(adaptations):
        bx = ax_x0 + i * (aw + agap)
        _box(ax, bx, 0.86, aw, 1.18, fc=C_LOSS_BG, ec=C_LOSS_BD, lw=1.0, r=0.08, z=2)
        ax.text(bx + aw / 2, 1.84, atitle, ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_TEXT)
        ax.text(bx + aw / 2, 1.28, abody, ha="center", va="center", fontsize=7.1, color=C_MUTED, linespacing=1.35)

    # Zone 3: Execute Stage 3 Only (x = 13.25 .. 15.75)
    _box(ax, 13.25, 0.72, 2.50, 7.30, fc="#FAFCFF", ec=C_BORDER, lw=1.3, r=0.14, z=1)
    ax.text(14.50, 7.77, "3. Deploy Stage 3", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_TEXT)
    _badge(ax, 13.48, 7.34, "EXECUTE A^(3) ONLY", fc=C_EVEN_BD, fontsize=6.7, w=2.04, h=0.22)

    _box(ax, 13.40, 5.56, 2.20, 1.60, fc="#FFFFFF", ec=C_EVEN_BD, lw=1.3, r=0.10, z=2)
    ax.text(14.50, 6.92, "Final Chunk A^(3) (16x20D)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_TEXT)
    _action_bar(ax, 13.52, 6.38, 1.96, 0.36, active_xyz=True, active_rot=True, active_grip=True)
    ax.text(
        14.50,
        5.92,
        "S1: Reach XYZ -> S2: Aim <=5 deg\n-> S3: Pinch & Press (>3 mm)",
        ha="center",
        va="center",
        fontsize=7.3,
        color=C_MUTED,
        linespacing=1.32,
    )

    _arrow(ax, 12.76, 2.98, 13.40, 6.35, color=C_EVEN_BD, lw=1.9, rad=-0.12)

    _image_tile(ax, workcell, 13.42, 3.44, 2.16, 1.82, "Bimanual-CameraShutter", fontsize=7.2)

    _box(ax, 13.40, 0.86, 2.20, 2.36, fc="#F8FAFC", ec="#475569", lw=1.2, r=0.10, z=2)
    ax.text(14.50, 2.98, "HAF A100 Highlights", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEXT)
    ax.text(
        13.50,
        2.62,
        "- NFE: 32 (HAF) / 30 (NoCache)\n"
        "- Latency: 0.86s / 0.83s (0.80s chk)\n"
        "- Train (10k): 80.3m / 70.5m\n"
        "- test-80 (15 deg): 64.58% (+2.9pp)\n"
        "- test-80 Presses: 70.00% (+3.3pp)\n"
        "- NoCache test-40: 72.50% (0 tilt)",
        ha="left",
        va="top",
        fontsize=7.4,
        color=C_TEXT,
        linespacing=1.42,
    )

    _draw_legend(ax, include_cross_stage=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "haf_smolvla_architecture.png"
    svg_path = OUT_DIR / "haf_smolvla_architecture.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


def main() -> None:
    _configure_rc()
    cams, workcell = _load_images()
    build_original_smolvla(cams, workcell)
    build_haf_smolvla(cams, workcell)


if __name__ == "__main__":
    main()
