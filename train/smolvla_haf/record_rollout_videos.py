#!/usr/bin/env python3
"""Record closed-loop camera-shutter policy rollout videos (2x2 views + live HUD) from Isaac Sim."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sim  # noqa: E402

FPS = 20
WIDTH, HEIGHT = 896, 1040  # divisible by 16 for H.264 yuv420p
HEADER_H = 52
TITLE_H = 26
PANEL_SIZE = 448
FOOTER_H = 40
RECORD_VIEWS = [
    ("table_cam", "Table camera"),
    ("lens_cam", "Camera lens (target view)"),
    ("left_wrist_cam", "Left wrist camera"),
    ("right_wrist_cam", "Right wrist camera"),
]


def _load_fonts():
    sans = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    if sans.is_file() and bold.is_file():
        return (
            ImageFont.truetype(str(bold), 18),
            ImageFont.truetype(str(sans), 15),
            ImageFont.truetype(str(sans), 14),
        )
    f = ImageFont.load_default()
    return f, f, f


FONT_BOLD, FONT_MED, FONT_SMALL = _load_fonts()


def _yaw_deg_from_xyzw(quat) -> float:
    x, y, z, w = [float(v) for v in quat]
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _capture_views(obs) -> list[np.ndarray]:
    return [
        np.ascontiguousarray(obs[cam][0].detach().cpu().numpy()[..., :3], dtype=np.uint8)
        for cam, _ in RECORD_VIEWS
    ]


def _render_frame(
    images: list[np.ndarray],
    *,
    seed: int,
    step: int,
    total_steps: int,
    stats: dict,
    max_aim_deg: float,
    max_roll_deg: float,
    terminal_outcome: str | None = None,
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#131c2c")
    draw = ImageDraw.Draw(canvas)

    t_sec = step / FPS
    if terminal_outcome is None:
        badge_text = "LIVE ROLLOUT"
        badge_bg, badge_fg = "#2b4c7e", "#ffffff"
    elif terminal_outcome == "success":
        badge_text = "SUCCESS: VALID PHOTO"
        badge_bg, badge_fg = "#1f7a3e", "#ffffff"
    else:
        badge_text = f"FAILURE: {terminal_outcome.upper()}"
        badge_bg, badge_fg = ("#b85d00" if terminal_outcome in {"tilted", "off_aim"} else "#a61b1b"), "#ffffff"

    header = f"HAF-SmolVLA (step-10000) | Seed {seed} | t = {t_sec:5.2f}s (step {step}/{total_steps})"
    draw.text((14, 15), header, font=FONT_BOLD, fill="#ffffff")
    bx0, bx1 = WIDTH - 255, WIDTH - 14
    draw.rounded_rectangle([bx0, 10, bx1, HEADER_H - 10], radius=6, fill=badge_bg)
    bbox = draw.textbbox((0, 0), badge_text, font=FONT_MED)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((bx0 + bx1 - tw) // 2, 10 + ((HEADER_H - 20 - th) // 2) - 1), badge_text, font=FONT_MED, fill=badge_fg)

    for idx, (_, label) in enumerate(RECORD_VIEWS):
        col, row = idx % 2, idx // 2
        x = col * PANEL_SIZE
        y_title = HEADER_H + row * (TITLE_H + PANEL_SIZE)
        y_img = y_title + TITLE_H
        draw.rectangle([x, y_title, x + PANEL_SIZE, y_img], fill="#1b2840")
        draw.text((x + 12, y_title + 5), label, font=FONT_SMALL, fill="#d4e0f4")
        tile = Image.fromarray(images[idx]).resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.NEAREST)
        canvas.paste(tile, (x, y_img))

    y_foot = HEADER_H + 2 * (TITLE_H + PANEL_SIZE)
    draw.rectangle([0, y_foot, WIDTH, HEIGHT], fill="#0f1724")
    shutter_mm = stats["shutter_depth_m"] * 1000.0
    aim_deg = stats["aim_error_deg"]
    roll_deg = stats["roll_deg"]
    lift_cm = stats["lift_m"] * 100.0
    footer = (
        f"shutter: {shutter_mm:5.2f} / 3.00 mm   |   "
        f"aim: {aim_deg:5.2f}° (<={max_aim_deg:.0f}°)   |   "
        f"roll: {roll_deg:+6.2f}° (±{max_roll_deg:.0f}°)   |   "
        f"lift: {lift_cm:5.1f} cm"
    )
    draw.text((14, y_foot + 11), footer, font=FONT_MED, fill="#e6edf8")
    return canvas


def _encode_episode_mp4(
    ffmpeg: str,
    mp4_path: Path,
    poster_path: Path,
    recorded_steps: list[tuple[list[np.ndarray], dict, int]],
    *,
    seed: int,
    outcome: str,
    max_aim_deg: float,
    max_roll_deg: float,
) -> None:
    total_steps = recorded_steps[-1][2]
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    terminal_frame = None
    try:
        for idx, (imgs, stats, step_num) in enumerate(recorded_steps):
            is_last = idx == len(recorded_steps) - 1
            frame = _render_frame(
                imgs,
                seed=seed,
                step=step_num,
                total_steps=total_steps,
                stats=stats,
                max_aim_deg=max_aim_deg,
                max_roll_deg=max_roll_deg,
                terminal_outcome=outcome if is_last else None,
            )
            raw_bytes = np.asarray(frame, dtype=np.uint8).tobytes()
            proc.stdin.write(raw_bytes)
            if is_last:
                terminal_frame = frame
                for _ in range(FPS):
                    proc.stdin.write(raw_bytes)
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}) for {mp4_path}: {stderr}")
    if terminal_frame is not None:
        terminal_frame.save(poster_path, quality=92)


def _run_and_capture_episode(env, args, seed: int, conn):
    import torch
    from tasks.camera_shutter import OUTCOME

    obs = env.reset(seed=seed)[0]["policy"]
    initial_pose = obs["camera_prop_pose"][0].detach().cpu().numpy().reshape(7).copy()
    initial_height = float(initial_pose[2])
    button_body = env.scene["camera_prop"].find_bodies("shutter_button")[0][0]
    reply = eval_sim.exchange(conn, {"cmd": "reset", "seed": seed})
    expected_name = f"step-{args.checkpoint:08d}"
    if Path(reply["checkpoint"]).name != expected_name:
        raise ValueError(f"Worker loaded {reply['checkpoint']}; expected {expected_name}")

    queued = deque()
    first = dict.fromkeys(("grasp_approach", "lift", "aim", "right_approach", "press", "success"))
    peaks = {"max_lift_m": 0.0, "max_shutter_depth_m": 0.0}
    for key in ("left_grasp_distance_m", "right_shutter_distance_m", "lifted_aim_error_deg"):
        peaks["min_" + key] = None

    init_stats = eval_sim.measurements(env, obs, button_body, initial_height)
    recorded_steps = [(_capture_views(obs), init_stats, 0)]
    outcome = "timeout"

    for step in range(1, args.max_steps + 1):
        if not queued:
            actions, _, _, _ = eval_sim.policy_chunk(conn, obs, args.action_steps)
            queued.extend(actions)
        action = torch.as_tensor(queued.popleft(), device=env.device)
        result, _, terminated, truncated, _ = env.step(action)
        if bool(terminated[0]) or bool(truncated[0]):
            raise RuntimeError("Unexpected environment auto-reset during recording")
        obs = result["policy"]
        stats = eval_sim.measurements(env, obs, button_body, initial_height)
        recorded_steps.append((_capture_views(obs), stats, step))

        lifted = stats["lift_m"] >= eval_sim.LIFT_HEIGHT_M
        aimed = stats["aim_error_deg"] <= args.max_aim_deg and abs(stats["roll_deg"]) <= args.max_roll_deg
        pressed = stats["shutter_depth_m"] > OUTCOME.shutter_press_depth_m
        dropped = stats["height_m"] < -OUTCOME.camera_drop_m
        reached = {
            "grasp_approach": stats["left_grasp_distance_m"] <= eval_sim.GRASP_APPROACH_M,
            "lift": lifted,
            "aim": lifted and aimed,
            "right_approach": lifted and stats["right_shutter_distance_m"] <= eval_sim.SHUTTER_APPROACH_M,
            "press": pressed and not dropped,
            "success": pressed and aimed and not dropped,
        }
        for stage, achieved in reached.items():
            if achieved and first[stage] is None:
                first[stage] = step
        peaks["max_lift_m"] = max(peaks["max_lift_m"], stats["lift_m"])
        peaks["max_shutter_depth_m"] = max(peaks["max_shutter_depth_m"], stats["shutter_depth_m"])
        distances = {key: stats[key] for key in ("left_grasp_distance_m", "right_shutter_distance_m")}
        if lifted:
            distances["lifted_aim_error_deg"] = stats["aim_error_deg"]
        for key, value in distances.items():
            minimum = peaks["min_" + key]
            peaks["min_" + key] = value if minimum is None else min(value, minimum)
        if dropped:
            outcome = "dropped"
            break
        if pressed:
            if stats["aim_error_deg"] > args.max_aim_deg:
                outcome = "off_aim"
            elif abs(stats["roll_deg"]) > args.max_roll_deg:
                outcome = "tilted"
            else:
                outcome = "success"
            break

    meta = {
        "seed": seed,
        "outcome": outcome,
        "success": outcome == "success",
        "steps": step,
        "sim_seconds": float(step * env.step_dt),
        "press_aim_error_deg": None if first["press"] is None else float(stats["aim_error_deg"]),
        "press_roll_deg": None if first["press"] is None else float(stats["roll_deg"]),
        "max_shutter_depth_m": float(peaks["max_shutter_depth_m"]),
        "max_lift_m": float(peaks["max_lift_m"]),
        "min_left_grasp_distance_m": peaks["min_left_grasp_distance_m"],
        "min_right_shutter_distance_m": peaks["min_right_shutter_distance_m"],
        "approach_without_press": bool(first["right_approach"] is not None and first["press"] is None),
        "initial_yaw_deg": float(_yaw_deg_from_xyzw(initial_pose[3:])),
    }
    return meta, recorded_steps


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--target-outcome", choices=("success", "failure"), required=True)
    parser.add_argument("--target-count", type=int, default=10)
    parser.add_argument("--checkpoint", type=int, default=10000)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--action-steps", type=int, default=16)
    parser.add_argument("--max-aim-deg", type=float, default=eval_sim.MAX_AIM_DEG)
    parser.add_argument("--max-roll-deg", type=float, default=15.0)
    parser.add_argument("--mounts", type=Path, default=Path("collect/wrist_camera_mounts.json"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    launcher = AppLauncher(args, enable_cameras=True)
    app = launcher.app
    env = conn = None
    manifest_entries = []
    try:
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.sensors import CameraCfg
        from isaaclab_tasks.utils import parse_env_cfg
        import tasks

        sys.path.insert(0, str(Path(tasks.__file__).resolve().parents[2] / "collect"))
        from rerender_camera_views import read_mounts

        cfg = parse_env_cfg(tasks.CAMERA_SHUTTER_TASK, num_envs=1)
        cfg.seed = args.seeds[0]
        cfg.terminations.success = None
        cfg.terminations.time_out = None
        cfg.terminations.camera_dropped = None
        for side, mount in read_mounts(args.mounts).items():
            sensor = getattr(cfg.scene, f"{side}_wrist_cam")
            sensor.offset = CameraCfg.OffsetCfg(
                pos=tuple(mount["pos"]), rot=tuple(mount["rot"]), convention=mount["convention"]
            )
            sensor.update_latest_camera_pose = True

        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()
        env.sim.step()
        env.scene.update(cfg.sim.dt)
        conn = Client(str(args.socket), family="AF_UNIX", authkey=eval_sim.AUTHKEY)

        prefix = args.target_outcome
        manifest_path = args.output_dir / f"{prefix}_manifest.json"
        for seed in args.seeds:
            if len(manifest_entries) >= args.target_count:
                break
            t0 = time.monotonic()
            meta, rec_steps = _run_and_capture_episode(env, args, seed, conn)
            matched = (meta["outcome"] == "success") == (args.target_outcome == "success")
            if not matched:
                print(f"[SKIP] Seed {seed}: outcome={meta['outcome']} != {args.target_outcome}", flush=True)
                continue
            idx = len(manifest_entries) + 1
            stem = f"{prefix}_{idx:02d}_seed{seed}_{meta['outcome']}"
            mp4_path = args.output_dir / f"{stem}.mp4"
            poster_path = args.output_dir / f"{stem}_poster.jpg"
            _encode_episode_mp4(
                ffmpeg,
                mp4_path,
                poster_path,
                rec_steps,
                seed=seed,
                outcome=meta["outcome"],
                max_aim_deg=args.max_aim_deg,
                max_roll_deg=args.max_roll_deg,
            )
            meta["filename"] = mp4_path.name
            meta["poster"] = poster_path.name
            meta["index"] = idx
            meta["category"] = prefix
            manifest_entries.append(meta)
            tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            tmp.write_text(json.dumps(manifest_entries, indent=2, allow_nan=False) + "\n")
            tmp.replace(manifest_path)
            print(
                f"[SAVED {idx}/{args.target_count}] {mp4_path.name} "
                f"({meta['steps']} steps, {time.monotonic() - t0:.1f}s)",
                flush=True,
            )
        if len(manifest_entries) < args.target_count:
            raise RuntimeError(
                f"Only captured {len(manifest_entries)}/{args.target_count} {args.target_outcome} rollouts"
            )
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if conn is not None:
            conn.close()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
