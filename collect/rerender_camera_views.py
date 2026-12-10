#!/usr/bin/env python3
"""Re-render recorded pre-action states with new fixed wrist mounts, without replaying dynamics.

Run with the project's Isaac Sim launcher. This creates an RGB-only HDF5 and a
sidecar validation JSON; it never changes the source archive or action labels.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import traceback

import h5py
import numpy as np

from camera_archive import open_hdf5

VIEWS = ('table_cam', 'left_wrist_cam', 'right_wrist_cam', 'lens_cam')
DEFAULT_EPISODES = (0, 13, 26, 40, 53, 66, 79, 93, 106, 119)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_tree(group):
    return {key: value[...] if isinstance(value, h5py.Dataset) else read_tree(value)
            for key, value in group.items()}


def numeric(value):
    if hasattr(value, 'torch'):
        value = value.torch
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def pose_error(actual, expected):
    actual, expected = numeric(actual), numeric(expected)
    position = float(np.max(np.abs(actual[..., :3] - expected[..., :3])))
    qa, qb = actual[..., 3:7], expected[..., 3:7]
    rotation = float(np.max(np.minimum(np.max(np.abs(qa - qb), axis=-1),
                                       np.max(np.abs(qa + qb), axis=-1))))
    return max(position, rotation)


def check_state(env, expected, observations, frame, body_ids, tolerance):
    errors = {}
    actual = env.scene.get_state(is_relative=True)
    for kind, entities in expected.items():
        for name, fields in entities.items():
            for field, target in fields.items():
                value = actual[kind][name][field]
                error = pose_error(value, target) if field == 'root_pose' else float(
                    np.max(np.abs(numeric(value) - numeric(target))))
                errors[f'{name}/{field}'] = error
    for side in ('left', 'right'):
        robot = env.scene[f'robot_{side}']
        errors[f'{side}/hand_pose'] = pose_error(
            robot.data.body_pose_w.torch[:, body_ids[side]], observations[f'{side}_hand_pose'][frame:frame + 1])
        errors[f'{side}/observed_joint_position'] = float(np.max(np.abs(
            numeric(robot.data.joint_pos)[0] - observations[f'{side}_joint_pos'][frame])))
    prop = env.scene['camera_prop']
    errors['camera_prop/observed_body_pose'] = pose_error(
        prop.data.body_pose_w.torch[:, body_ids['camera_prop']], observations['camera_prop_pose'][frame:frame + 1])
    errors['camera_prop/observed_shutter'] = float(np.max(np.abs(
        numeric(prop.data.joint_pos)[0] - observations['shutter_pos'][frame])))
    for field, error in errors.items():
        if not np.isfinite(error) or error > tolerance:
            raise AssertionError(f'Frame {frame}: {field} differs from recorded state by {error} > {tolerance}')
    return errors


def read_mounts(path):
    mounts = json.loads(path.read_text())
    if 'mounts' in mounts:
        mounts = mounts['mounts']
    result = {}
    for side in ('left', 'right'):
        mount = mounts[side]
        position = np.asarray(mount['pos'], dtype=float)
        rotation = np.asarray(mount['rot'], dtype=float)
        convention = mount['convention']
        if position.shape != (3,) or rotation.shape != (4,) or not np.isfinite(np.r_[position, rotation]).all():
            raise ValueError(f'Invalid {side} camera offset')
        if abs(np.linalg.norm(rotation) - 1) > 1e-3:
            raise ValueError(f'{side} camera quaternion must be normalized, xyzw')
        if convention not in ('ros', 'world', 'opengl'):
            raise ValueError(f'Invalid {side} camera convention: {convention}')
        result[side] = {'pos': position.tolist(), 'rot': rotation.tolist(), 'convention': convention}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New RGB-only HDF5 output')
    parser.add_argument('--episodes', type=int, nargs='+', default=list(DEFAULT_EPISODES))
    parser.add_argument('--mounts', type=Path, required=True, help='JSON with left/right pos, rot(xyzw), convention')
    parser.add_argument('--tolerance', type=float, default=1e-5)
    parser.add_argument('--first-frame-renders', type=int, default=4)
    parser.add_argument('--frame-renders', type=int, default=2)
    parser.add_argument('--hash-archive', action='store_true')
    args = parser.parse_args()
    if len(args.episodes) != len(set(args.episodes)) or any(ep < 0 for ep in args.episodes):
        parser.error('Episode IDs must be unique nonnegative integers')
    if args.first_frame_renders < 1 or args.frame_renders < 1 or args.tolerance <= 0:
        parser.error('Render counts and tolerance must be positive')
    output = args.output.resolve()
    report_path = output.with_suffix('.validation.json')
    if output.exists() or report_path.exists():
        parser.error('Refusing to overwrite an existing output or validation report')
    if args.archive.resolve() == output:
        parser.error('Output must differ from source archive')
    mounts = read_mounts(args.mounts)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {
        'status': 'in_progress', 'created_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'archive': str(args.archive.resolve()), 'archive_bytes': args.archive.stat().st_size,
        'archive_mtime_ns': args.archive.stat().st_mtime_ns, 'output': str(output),
        'source_hdf5_member': 'camera_shutter_dataset/camera_shutter_random.hdf5',
        'episode_ids': args.episodes, 'mounts': mounts, 'quaternion_order': 'xyzw',
        'mount_frame': 'panda_hand',
        'alignment': 'Frame 0 uses initial_state; frame t>0 uses states[t-1], matching stored pre-action RGB.',
        'method': 'Recorded physics states restored independently; no action execution or new demonstration collection.',
        'discarded_bootstrap_physics_steps': 1,
        'first_frame_renders': args.first_frame_renders, 'frame_renders': args.frame_renders,
        'state_tolerance': args.tolerance, 'episodes': [], 'total_frames': 0,
        'renderer_note': 'One discarded bootstrap step initializes native Fabric before any recorded-state restoration.',
    }
    if args.hash_archive:
        report['archive_sha256'] = sha256_file(args.archive)
    def write_report():
        report['elapsed_seconds'] = time.monotonic() - started
        temporary = report_path.with_suffix(report_path.suffix + '.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(report_path)
    write_report()
    app = env = destination = None
    exit_code = 1
    try:
        destination = h5py.File(output, 'x')
        destination.attrs['status'] = 'in_progress'
        destination.attrs['source_archive'] = str(args.archive.resolve())
        destination.attrs['mounts_json'] = json.dumps(mounts)
        from isaaclab.app import AppLauncher
        app = AppLauncher(enable_cameras=True).app
        import torch
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.sensors import CameraCfg
        from isaaclab_tasks.utils import parse_env_cfg
        from isaaclab.utils.math import (subtract_frame_transforms,
                                        convert_camera_frame_orientation_convention)
        import tasks
        cfg = parse_env_cfg(tasks.CAMERA_SHUTTER_TASK)
        cfg.seed = 0
        cfg.scene.num_envs = 1
        for side, mount in mounts.items():
            sensor_cfg = getattr(cfg.scene, f'{side}_wrist_cam')
            sensor_cfg.offset = CameraCfg.OffsetCfg(pos=tuple(mount['pos']), rot=tuple(mount['rot']),
                                                   convention=mount['convention'])
            sensor_cfg.update_latest_camera_pose = True
        env = ManagerBasedRLEnv(cfg=cfg)
        env.reset()
        before_bootstrap = env.sim.get_physics_step_count()
        env.sim.step()
        env.scene.update(cfg.sim.dt)
        physics_step = env.sim.get_physics_step_count()
        if physics_step != before_bootstrap + 1:
            raise AssertionError('Unexpected bootstrap physics-step count')
        control_dt = cfg.sim.dt * cfg.decimation
        destination.attrs['fps'] = 1.0 / control_dt
        report.update(task=tasks.CAMERA_SHUTTER_TASK, fps=1.0 / control_dt,
                      physics_step_count_during_replay=physics_step,
                      gpu=torch.cuda.get_device_name(),
                      packages={name: importlib.metadata.version(name) for name in ('isaacsim', 'isaaclab', 'torch')})
        repo = Path(tasks.__file__).resolve().parents[2]
        report['repository'] = str(repo)
        for key, command in [('source_commit', ['git', 'rev-parse', 'HEAD']),
                             ('source_status', ['git', 'status', '--short'])]:
            result = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True)
            report[key] = result.stdout.strip()
        body_ids = {side: env.scene[f'robot_{side}'].find_bodies('panda_hand')[0][0] for side in ('left', 'right')}
        body_ids['camera_prop'] = env.scene['camera_prop'].find_bodies('body')[0][0]
        mount_tensors = {side: (torch.tensor([m['pos']], dtype=torch.float32, device=env.device),
                                torch.tensor([m['rot']], dtype=torch.float32, device=env.device))
                         for side, m in mounts.items()}
        camera_configs = {}
        for view in VIEWS:
            scfg = getattr(cfg.scene, view)
            camera_configs[view] = {'prim_path': scfg.prim_path, 'width': scfg.width, 'height': scfg.height,
                                   'focal_length_mm': scfg.spawn.focal_length,
                                   'horizontal_aperture_mm': scfg.spawn.horizontal_aperture,
                                   'clipping_range_m': list(scfg.spawn.clipping_range),
                                   'offset': {'pos': list(scfg.offset.pos), 'rot': list(scfg.offset.rot),
                                              'convention': scfg.offset.convention}}
        report['camera_configs'] = camera_configs
        def state_at(tree, index):
            return {key: state_at(value, index) if isinstance(value, dict) else
                    torch.as_tensor(value[index:index + 1], device=env.device)
                    for key, value in tree.items()}
        def assert_no_step():
            if env.sim.get_physics_step_count() != physics_step:
                raise AssertionError('Physics advanced during recorded-state rendering')
        with open_hdf5(args.archive) as source, torch.inference_mode():
            for episode in args.episodes:
                demo = source[f'data/demo_{episode}']
                length = len(demo['actions'])
                initial, states = read_tree(demo['initial_state']), read_tree(demo['states'])
                observations = {key: demo[f'obs/{key}'][...] for key in
                                ('left_hand_pose', 'right_hand_pose', 'left_joint_pos', 'right_joint_pos',
                                 'camera_prop_pose', 'shutter_pos')}
                group = destination.create_group(f'data/demo_{episode}')
                group.attrs['num_samples'] = length
                group.attrs['frames_written'] = 0
                group.attrs['status'] = 'in_progress'
                datasets = {view: group.create_dataset(view, shape=(length, 224, 224, 3), dtype='uint8',
                                                       chunks=(1, 224, 224, 3), compression='gzip', compression_opts=1)
                            for view in VIEWS}
                summary = {'episode': episode, 'frames': length, 'frames_written': 0, 'status': 'in_progress',
                           'max_state_errors': {}, 'runtime_mounts_world_convention': {},
                           'source_action_sha256': hashlib.sha256(demo['actions'][...].tobytes()).hexdigest()}
                if 'expert_actions' in demo:
                    summary['source_expert_action_sha256'] = hashlib.sha256(demo['expert_actions'][...].tobytes()).hexdigest()
                report['episodes'].append(summary)
                for frame in range(length):
                    state = state_at(initial if frame == 0 else states, 0 if frame == 0 else frame - 1)
                    env.scene.reset_to(state, is_relative=True)
                    env.sim.forward()
                    env.scene.update(control_dt)
                    assert_no_step()
                    checks = [check_state(env, state, observations, frame, body_ids, args.tolerance)]
                    hands = {}
                    for side, mount in mounts.items():
                        hand = torch.as_tensor(observations[f'{side}_hand_pose'][frame:frame + 1], device=env.device)
                        hands[side] = hand
                        # Camera offsets are fixed on panda_hand in the scene config.
                        # Restoring the articulation moves each attached camera automatically.
                    for _ in range(args.first_frame_renders if frame == 0 else args.frame_renders):
                        env.sim.render()
                        for view in VIEWS:
                            env.scene[view].update(control_dt, force_recompute=True)
                    assert_no_step()
                    checks.append(check_state(env, state, observations, frame, body_ids, args.tolerance))
                    for check in checks:
                        for key, value in check.items():
                            summary['max_state_errors'][key] = max(summary['max_state_errors'].get(key, 0.0), value)
                    for side, hand in hands.items():
                        sensor = env.scene[f'{side}_wrist_cam']
                        local_pos, local_quat = subtract_frame_transforms(
                            hand[:, :3], hand[:, 3:7], sensor.data.pos_w.torch, sensor.data.quat_w_world.torch)
                        expected_pos, expected_quat = mount_tensors[side]
                        expected_quat = convert_camera_frame_orientation_convention(
                            expected_quat, origin=mounts[side]['convention'], target='world')
                        extrinsic_error = pose_error(torch.cat([local_pos, local_quat], -1),
                                                     torch.cat([expected_pos, expected_quat], -1))
                        if extrinsic_error > args.tolerance:
                            raise AssertionError(f'{side} camera mount changed: {extrinsic_error}')
                        summary['max_state_errors'][f'{side}/camera_mount'] = max(
                            summary['max_state_errors'].get(f'{side}/camera_mount', 0.0), extrinsic_error)
                        if frame in (0, length - 1):
                            summary['runtime_mounts_world_convention'][f'{side}_frame_{frame}'] = {
                                'pos': numeric(local_pos)[0].tolist(), 'rot': numeric(local_quat)[0].tolist()}
                    for view in VIEWS:
                        pixels = numeric(env.scene[view].data.output['rgb'])[0, :, :, :3].copy()
                        if pixels.shape != (224, 224, 3) or pixels.dtype != np.uint8:
                            raise AssertionError(f'{view}: unexpected RGB shape or dtype: {pixels.shape} {pixels.dtype}')
                        datasets[view][frame] = pixels
                    group.attrs.modify('frames_written', frame + 1)
                    summary['frames_written'] = frame + 1
                    report['total_frames'] += 1
                    if (frame + 1) % 50 == 0:
                        destination.flush()
                        write_report()
                        print(f'RENDER demo_{episode} {frame + 1}/{length}', flush=True)
                group.attrs.modify('status', 'complete')
                summary['status'] = 'complete'
                group.attrs['validation_json'] = json.dumps(summary)
                destination.flush()
                write_report()
                print(f'EPISODE_COMPLETE demo_{episode} frames={length}', flush=True)
        assert_no_step()
        report['physics_step_count_after_replay'] = env.sim.get_physics_step_count()
        report['status'] = 'complete'
        destination.attrs.modify('status', 'complete')
        destination.attrs['total_frames'] = report['total_frames']
        destination.attrs['provenance_json'] = json.dumps(report)
        destination.flush()
        write_report()
        print(f'RERENDER_COMPLETE {report["total_frames"]} frames -> {output}', flush=True)
        exit_code = 0
    except BaseException:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        if destination is not None:
            destination.attrs.modify('status', 'failed')
            destination.attrs['error'] = report['error']
            destination.flush()
        write_report()
        traceback.print_exc()
    finally:
        if destination is not None:
            destination.close()
        if env is not None:
            env.close()
        if app is not None:
            app.close()
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
