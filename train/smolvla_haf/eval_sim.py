"""Evaluate a live single-stage or HAF-SmolVLA policy against the Isaac Lab camera-shutter task."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

CAMERAS = ("table_cam", "left_wrist_cam", "right_wrist_cam")
AUTHKEY = b"shutter-eval-v1"
LIFT_HEIGHT_M = 0.05
GRASP_APPROACH_M = 0.035
SHUTTER_APPROACH_M = 0.04
MAX_AIM_DEG = 5.0
MAX_ROLL_DEG = 15.0
CONTACT_TRACE_WINDOW = 20


def decode_action(action):
    """Convert two XYZ/rotation-rows/gripper targets to the task's XYZW actions."""
    from scipy.spatial.transform import Rotation

    rows = np.asarray(action, dtype=np.float64)
    if rows.shape != (20,) or not np.isfinite(rows).all():
        raise ValueError("Expected a finite 20D policy action")
    left_right = rows.reshape(2, 10)
    first = left_right[:, 3:6]
    first_norm = np.linalg.norm(first, axis=1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("Degenerate first rotation row")
    first = first / first_norm
    second = left_right[:, 6:9]
    second = second - np.sum(first * second, axis=1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("Degenerate second rotation row")
    second = second / second_norm
    matrices = np.stack((first, second, np.cross(first, second)), axis=1)
    quats = Rotation.from_matrix(matrices).as_quat()
    grip = np.where(left_right[:, 9:] >= 0, 1.0, -1.0)
    return np.concatenate((left_right[:, :3], quats, grip), axis=1).reshape(1, 16).astype(np.float32)


def exchange(conn, payload):
    conn.send(payload)
    if not conn.poll(120):
        raise TimeoutError(f"Policy worker did not respond to {payload['cmd']} within 120 seconds")
    reply = conn.recv()
    if not reply.get("ok"):
        raise RuntimeError(f"Policy worker rejected {payload['cmd']}: {reply.get('error')}")
    return reply


def policy_chunk(conn, obs, action_steps):
    state = np.concatenate([obs[f"{side}_joint_pos"].detach().cpu().numpy() for side in ("left", "right")], axis=1)
    if state.shape != (1, 18) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError(f"Unexpected joint observation {state.shape}, {state.dtype}")
    rgb = {}
    for name in CAMERAS:
        pixels = obs[name].detach().cpu().numpy()[..., :3]
        if pixels.shape != (1, 224, 224, 3) or pixels.dtype != np.uint8:
            raise ValueError(f"Unexpected {name} observation {pixels.shape}, {pixels.dtype}")
        rgb[name] = np.ascontiguousarray(pixels)
    started = time.monotonic()
    reply = exchange(conn, {"cmd": "act", "state": state, "rgb": rgb})
    latency_seconds = time.monotonic() - started
    chunk = np.asarray(reply["chunk"])
    if chunk.ndim != 2 or chunk.shape[1] != 20 or not len(chunk):
        raise ValueError(f"Unexpected policy chunk shape {chunk.shape}")
    if len(chunk) < action_steps:
        raise ValueError(f"Policy horizon {len(chunk)} is shorter than execution window {action_steps}")
    return (
        [decode_action(action) for action in chunk[:action_steps]],
        latency_seconds,
        reply.get("worker_inference_seconds"),
        reply.get("stage_revision"),
    )


def measurements(env, obs, button_body, initial_height):
    from scipy.spatial.transform import Rotation

    left_hand, right_hand, prop = [
        obs[name][0].detach().cpu().numpy().reshape(7)
        for name in ("left_hand_pose", "right_hand_pose", "camera_prop_pose")
    ]
    prop_rot = Rotation.from_quat(prop[3:])
    grasp_center = prop[:3] + prop_rot.apply((0.0005, 0.053, 0.046))
    left_rotation = Rotation.from_quat(left_hand[3:])
    right_rotation = Rotation.from_quat(right_hand[3:])
    left_tcp = left_hand[:3] + left_rotation.apply((0, 0, 0.1034))
    right_tcp = right_hand[:3] + right_rotation.apply((0, 0, 0.1034))
    prop_data = env.scene["camera_prop"].data
    button_origin = prop_data.body_link_pos_w.torch[0, button_body].detach().cpu().numpy()
    button_top = button_origin + prop_rot.apply((0, 0, 0.0048))
    root_position = prop_data.root_pos_w.torch[0].detach().cpu().numpy()
    root_quat = prop_data.root_quat_w.torch[0].detach().cpu().numpy()
    width_axis_z = Rotation.from_quat(root_quat).apply((0, 1, 0))[2]
    return {
        "height_m": float(root_position[2]),
        "lift_m": float(prop[2] - initial_height),
        "left_grasp_distance_m": float(np.linalg.norm(left_tcp - grasp_center)),
        "right_shutter_distance_m": float(np.linalg.norm(right_tcp - button_top)),
        "left_finger_gap_m": float(obs["left_joint_pos"][0, -2:].sum().item()),
        "shutter_depth_m": -float(obs["shutter_pos"][0, 0].item()),
        "aim_error_deg": math.degrees(obs["lens_aim_error"][0, 0].item()),
        "roll_deg": math.degrees(math.asin(float(np.clip(width_axis_z, -1, 1)))),
    }


def run_episode(env, args, seed, conn):
    import torch

    from scripted_expert import ScriptedExpert
    from tasks.camera_shutter import OUTCOME

    started = time.monotonic()
    obs = env.reset(seed=seed)[0]["policy"]
    initial_pose = obs["camera_prop_pose"][0].detach().cpu().numpy().reshape(7).copy()
    initial_height = float(initial_pose[2])
    button_body = env.scene["camera_prop"].find_bodies("shutter_button")[0][0]
    expert = ScriptedExpert(env, seed=seed, noise_scale=0.0) if args.expert else None
    policy_seed = seed
    checkpoint_path = None
    handshake = {}
    if conn is not None:
        reply = exchange(conn, {"cmd": "reset", "seed": policy_seed})
        checkpoint_path = reply["checkpoint"]
        expected_name = f"step-{args.checkpoint:08d}"
        if Path(checkpoint_path).name != expected_name:
            raise ValueError(f"Worker loaded {checkpoint_path}; expected {expected_name}")
        if args.expected_arch is not None and reply.get("arch") != args.expected_arch:
            raise ValueError(f"Worker arch {reply.get('arch')!r}; expected {args.expected_arch!r}")
        if args.expected_num_steps is not None and reply.get("num_steps") != args.expected_num_steps:
            raise ValueError(f"Worker num_steps {reply.get('num_steps')}; expected {args.expected_num_steps}")
        if args.action_steps > reply["horizon"]:
            raise ValueError(f"Execution window exceeds the checkpoint horizon of {reply['horizon']}")
        handshake = {
            "arch": reply.get("arch"),
            "variant": reply.get("variant"),
            "trainable_sha256": reply.get("trainable_sha256"),
            "num_steps": reply.get("num_steps"),
            "total_nfe": reply.get("total_nfe"),
        }
    queued = deque()
    first = dict.fromkeys(("grasp_approach", "lift", "aim", "right_approach", "press", "success"))
    peaks = {"max_lift_m": 0.0, "max_shutter_depth_m": 0.0}
    for key in ("left_grasp_distance_m", "right_shutter_distance_m", "lifted_aim_error_deg"):
        peaks["min_" + key] = None
    outcome = "timeout"
    request_latencies = []
    worker_latencies = []
    stage_revisions = []
    trace_ring = deque(maxlen=CONTACT_TRACE_WINDOW)
    best_approach_trace = []
    min_shutter_dist = None
    min_dist_step = None
    for step in range(1, args.max_steps + 1):
        if expert is None:
            if not queued:
                actions, latency_seconds, worker_sec, stage_rev = policy_chunk(conn, obs, args.action_steps)
                queued.extend(actions)
                request_latencies.append(latency_seconds)
                if worker_sec is not None:
                    worker_latencies.append(worker_sec)
                if stage_rev is not None:
                    stage_revisions.append(stage_rev)
            action = torch.as_tensor(queued.popleft(), device=env.device)
        else:
            _, action = expert.act(step - 1)
        result, _, terminated, truncated, _ = env.step(action)
        if bool(terminated[0]) or bool(truncated[0]):
            raise RuntimeError("Unexpected environment auto-reset during evaluation")
        obs = result["policy"]
        stats = measurements(env, obs, button_body, initial_height)
        trace_ring.append(
            [
                step,
                round(stats["shutter_depth_m"], 6),
                round(stats["aim_error_deg"], 4),
                round(stats["roll_deg"], 4),
                round(stats["right_shutter_distance_m"], 5),
                round(stats["left_finger_gap_m"], 5),
            ]
        )
        if min_shutter_dist is None or stats["right_shutter_distance_m"] < min_shutter_dist:
            min_shutter_dist = stats["right_shutter_distance_m"]
            min_dist_step = step
            best_approach_trace = list(trace_ring)
        elif min_dist_step is not None and step - min_dist_step <= 5:
            best_approach_trace = list(trace_ring)

        lifted = stats["lift_m"] >= LIFT_HEIGHT_M
        aimed = stats["aim_error_deg"] <= args.max_aim_deg and abs(stats["roll_deg"]) <= args.max_roll_deg
        pressed = stats["shutter_depth_m"] > OUTCOME.shutter_press_depth_m
        dropped = stats["height_m"] < -OUTCOME.camera_drop_m
        reached = {
            "grasp_approach": stats["left_grasp_distance_m"] <= GRASP_APPROACH_M,
            "lift": lifted,
            "aim": lifted and aimed,
            "right_approach": lifted and stats["right_shutter_distance_m"] <= SHUTTER_APPROACH_M,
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
    contact_trace = list(trace_ring) if outcome in {"success", "off_aim", "tilted", "dropped"} else best_approach_trace
    return {
        "checkpoint": args.checkpoint,
        "checkpoint_path": checkpoint_path,
        "policy": "scripted_expert" if args.expert else handshake.get("arch", "smolvla"),
        **handshake,
        "seed": seed,
        "policy_seed": None if args.expert else policy_seed,
        "initial_camera_pose_xyzw": initial_pose.tolist(),
        "steps": step,
        "sim_seconds": step * env.step_dt,
        "max_steps": args.max_steps,
        "action_steps": None if args.expert else args.action_steps,
        "policy_requests": len(request_latencies),
        "policy_request_round_trip_seconds": request_latencies,
        "worker_inference_seconds": worker_latencies,
        "stage_revisions": stage_revisions,
        "contact_trace": contact_trace,
        "outcome": outcome,
        "success": outcome == "success",
        "stage_first_step": first,
        "shutter_pressed": first["press"] is not None,
        "approach_without_press": first["right_approach"] is not None and first["press"] is None,
        "press_latency_seconds": None if first["press"] is None else first["press"] * env.step_dt,
        "press_aim_error_deg": None if first["press"] is None else stats["aim_error_deg"],
        "press_roll_deg": None if first["press"] is None else stats["roll_deg"],
        "max_aim_deg": float(args.max_aim_deg),
        "max_roll_deg": float(args.max_roll_deg),
        "terminal": stats,
        **peaks,
        "wall_seconds": time.monotonic() - started,
    }


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--expected-arch", type=str, default=None)
    parser.add_argument("--expected-num-steps", type=int, default=None)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--expert", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--action-steps", type=int, default=16)
    parser.add_argument("--max-aim-deg", type=float, default=MAX_AIM_DEG)
    parser.add_argument("--max-roll-deg", type=float, default=MAX_ROLL_DEG)
    parser.add_argument("--mounts", type=Path, default=Path("collect/wrist_camera_mounts.json"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.max_steps < 1 or args.action_steps < 1:
        parser.error("Step counts must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        parser.error("Seeds must be distinct uint32 values")
    if not args.expert and (args.socket is None or args.checkpoint is None):
        parser.error("Policy rollouts require --socket and --checkpoint")
    if args.expert and (args.socket is not None or args.checkpoint is not None):
        parser.error("Use --expert without a socket or checkpoint")
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    launcher = AppLauncher(args, enable_cameras=True)
    app = launcher.app
    env = conn = None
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
        if not args.expert:
            conn = Client(str(args.socket), family="AF_UNIX", authkey=AUTHKEY)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", buffering=1) as report:
            for seed in args.seeds:
                row = run_episode(env, args, seed, conn)
                print(json.dumps(row, allow_nan=False), file=report, flush=True)
                print(f"Seed {seed}: {row['outcome']} after {row['steps']} steps", flush=True)
    finally:
        if conn is not None:
            conn.close()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
