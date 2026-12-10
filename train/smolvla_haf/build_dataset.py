#!/usr/bin/env python3
"""Build and validate the three-camera shutter imitation-learning dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from camera_archive import open_hdf5

CAMERA_KEYS = ("table_cam", "left_wrist_cam", "right_wrist_cam")
REVIEWED = (0, 13, 26, 40, 53, 66, 79, 93, 106, 119)
SIDES = ("left", "right")
TASK_PROMPT = "Pick up the camera with the left gripper, aim it at the target, and press the shutter button with the right gripper."
IMG_SHAPE = (224, 224, 3)
EPISODE_IDS = tuple(range(120))
SPLIT_SEED = 42


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def publish_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def unit(vector):
    norms = np.linalg.norm(vector, axis=-1, keepdims=True)
    if not np.all(norms > 1e-12):
        raise ValueError("Cannot normalize a degenerate rotation axis")
    return vector / norms


def encode_action(expert):
    action = np.empty((len(expert), 20), dtype=np.float32)
    largest_error = 0.0
    for side_index in range(2):
        source, dest = side_index * 8, side_index * 10
        position = expert[:, source : source + 3]
        quat = expert[:, source + 3 : source + 7]
        gripper = expert[:, source + 7]
        np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1, atol=2e-6, rtol=0)
        assert np.all(np.isin(gripper, (-1, 1)))
        rotation = Rotation.from_quat(quat)
        matrix = rotation.as_matrix()
        action[:, dest : dest + 3] = position
        action[:, dest + 3 : dest + 9] = matrix[:, :2, :].reshape(-1, 6)
        action[:, dest + 9] = gripper

        rows = action[:, dest + 3 : dest + 9].astype(np.float64).reshape(-1, 2, 3)
        first = unit(rows[:, 0])
        second = unit(rows[:, 1] - (first * rows[:, 1]).sum(axis=-1, keepdims=True) * first)
        decoded = Rotation.from_matrix(np.stack([first, second, np.cross(first, second)], axis=1))
        angle = (decoded.inv() * rotation).magnitude()
        largest_error = max(largest_error, float(angle.max()))
        np.testing.assert_allclose(angle, 0, atol=2e-7, rtol=0)
        np.testing.assert_array_equal(action[:, dest : dest + 3], position)
        np.testing.assert_array_equal(action[:, dest + 9], gripper)
    return action, largest_error


def observations(demo, n):
    joints = []
    for side in SIDES:
        observed = demo[f"obs/{side}_joint_pos"][:]
        key = f"articulation/robot_{side}/joint_position"
        restored = np.concatenate([demo[f"initial_state/{key}"][:], demo[f"states/{key}"][:-1]])
        assert observed.shape == (n, 9) and observed.dtype == np.float32
        np.testing.assert_array_equal(observed, restored)
        joints.append(observed)
    return np.concatenate(joints, axis=1)


def stats(array):
    data = array.astype(np.float64)
    q01, q99 = np.quantile(data, (0.01, 0.99), axis=0)
    return {
        "count": len(data), "min": data.min(axis=0).tolist(), "max": data.max(axis=0).tolist(),
        "mean": data.mean(axis=0).tolist(), "std": data.std(axis=0).tolist(),
        "q01": q01.tolist(), "q99": q99.tolist(),
    }


def prepare(args, pending_path):
    records = []
    with open_hdf5(args.archive) as source, h5py.File(pending_path, "x", libver="v110") as output:
        output.attrs["status"] = "preparing"
        assert set(source["data"].keys()) == {f"demo_{episode}" for episode in EPISODE_IDS}
        sim = json.loads(source["data"].attrs["env_args"])["sim_args"]
        fps = 1 / (sim["dt"] * sim["decimation"])
        for episode in EPISODE_IDS:
            group_path = f"data/demo_{episode}"
            demo = source[group_path]
            expert = demo["expert_actions"][:]
            executed = demo["actions"][:]
            n = int(demo.attrs["num_samples"])
            assert n > 0 and bool(demo.attrs["success"])
            assert expert.shape == executed.shape == (n, 16) and expert.dtype == np.float32
            state = observations(demo, n)
            action, roundtrip = encode_action(expert)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            initial_pose = demo["obs/camera_prop_pose"][0]
            yaw = Rotation.from_quat(initial_pose[3:7]).as_euler("xyz", degrees=True)[2]
            assert -60 <= yaw <= 60

            out = output.create_group(group_path)
            out.attrs.update(num_samples=n, initial_yaw_deg=yaw, episode_id=episode)
            out.create_dataset("state", data=state, fletcher32=True)
            out.create_dataset("action", data=action, fletcher32=True)
            table = demo["obs/table_cam"]
            assert table.shape == (n, *IMG_SHAPE) and table.dtype == np.uint8
            rgb = table[:]
            out.create_dataset(
                "table_cam", data=rgb, chunks=(1, *IMG_SHAPE), compression="gzip", compression_opts=1,
                fletcher32=True,
            )
            records.append({
                "episode_id": episode, "frames": n, "initial_yaw_deg": float(yaw),
                "action_roundtrip_max_rad": roundtrip, "source_actions_sha256": digest(executed),
                "source_expert_actions_sha256": digest(expert), "table_cam_rgb_sha256": digest(rgb),
                "state_sha256": digest(state), "action_sha256": digest(action),
            })
            if (episode + 1) % 10 == 0:
                print(f"PREPARED {episode + 1}/{len(EPISODE_IDS)} episodes", flush=True)

        sorted_records = sorted(records, key=lambda record: (record["initial_yaw_deg"], record["episode_id"]))
        rng = np.random.default_rng(SPLIT_SEED)
        strata = []
        for index in range(0, len(sorted_records), 12):
            bucket = sorted_records[index : index + 12]
            eligible = [record["episode_id"] for record in bucket if record["episode_id"] not in REVIEWED]
            val_ids = sorted(int(episode) for episode in rng.choice(eligible, size=2, replace=False))
            strata.append({
                "initial_yaw_range_deg": [bucket[0]["initial_yaw_deg"], bucket[-1]["initial_yaw_deg"]],
                "episode_ids": [record["episode_id"] for record in bucket], "val_episode_ids": val_ids,
            })
        val_ids = sorted(episode for stratum in strata for episode in stratum["val_episode_ids"])
        train_ids = sorted(set(EPISODE_IDS) - set(val_ids))
        assert len(train_ids) == 100 and len(val_ids) == 20 and set(REVIEWED).issubset(train_ids)
        output.attrs.update(status="prepared", fps=fps, task_prompt=TASK_PROMPT)
        metadata = {
            "schema_version": 1, "dataset_file": "dataset.hdf5",
            "source_archive": str(args.archive.resolve()), "task_prompt": TASK_PROMPT, "fps": fps,
            "episode_count": len(records), "total_frames": sum(r["frames"] for r in records),
            "state_dim": 18, "action_dim": 20, "camera_keys": list(CAMERA_KEYS),
            "image_shape_hwc": list(IMG_SHAPE), "image_dtype": "uint8", "color_order": "RGB",
            "split_seed": SPLIT_SEED, "train_episode_ids": train_ids, "val_episode_ids": val_ids,
            "train_frames": sum(records[ep]["frames"] for ep in train_ids),
            "val_frames": sum(records[ep]["frames"] for ep in val_ids),
            "reviewed_episode_ids": list(REVIEWED), "yaw_strata": strata,
            "split_method": "Sort all episodes by initial camera yaw (episode ID breaks ties); divide into ten equal-count strata and draw two non-reviewed episodes from each stratum without replacement using NumPy PCG64.",
            "alignment": "Camera RGB and joint state at t are pre-action (initial_state at t=0, states[t-1] otherwise); clean expert target at t is the action label.",
            "state_source": "Recorded actual joint positions, checked exactly against initial_state/states for every row.",
            "state_unit_order": (["rad"] * 7 + ["m"] * 2) * 2,
            "state_feature_order": [
                f"{side}/{joint}" for side in SIDES for joint in
                [*(f"panda_joint{i}" for i in range(1, 8)), "panda_finger_joint1", "panda_finger_joint2"]
            ],
            "action_source": "Clean expert_actions for each arm, kept in the respective arm base frame.",
            "action_representation": "Absolute panda_hand pose target; XYZ in meters, then first two rows of the active rotation matrix flattened row-major, then gripper command.",
            "action_feature_order": [
                f"{side}/{feature}" for side in SIDES for feature in
                ("x_m", "y_m", "z_m", "r00", "r01", "r02", "r10", "r11", "r12", "gripper")
            ],
            "rotation_decoder": "Normalize first row; subtract its projection from the second and normalize the remainder; third row is their cross product; stack the rows. Simulator quaternions are xyzw.",
            "gripper_commands": {"close": -1, "open": 1},
            "camera_sources": {"table_cam": "Original recorded RGB, copied losslessly",
                               "left_wrist_cam": "Adjusted recorded-state replay, stored losslessly in dataset.hdf5",
                               "right_wrist_cam": "Adjusted recorded-state replay, stored losslessly in dataset.hdf5"},
            "train_stats": {
                key: stats(np.concatenate([output[f"data/demo_{ep}/{key}"][:] for ep in train_ids]))
                for key in ("state", "action")
            },
            "episodes": records,
        }
        output.create_dataset("train_episode_ids", data=train_ids)
        output.create_dataset("val_episode_ids", data=val_ids)
        for record in records:
            ep = record["episode_id"]
            output[f"data/demo_{ep}"].attrs["split"] = "val" if ep in val_ids else "train"
        for split in ("train", "val"):
            members = metadata[f"{split}_episode_ids"]
            output.create_dataset(f"mask/{split}", data=[f"demo_{ep}".encode() for ep in members])
    publish_json(args.output_dir / "prepared.json", metadata)
    print(f"PREPARE_COMPLETE {metadata['total_frames']} frames", flush=True)


def replay_metadata(path, episode_ids):
    report_path = path.with_suffix(".validation.json")
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete", (report_path, report["status"])
    assert report["episode_ids"] == list(episode_ids)
    assert report["physics_step_count_during_replay"] == report["physics_step_count_after_replay"]
    assert report["discarded_bootstrap_physics_steps"] == 1
    assert report["state_tolerance"] <= 1e-5
    assert report["first_frame_renders"] == 4 and report["frame_renders"] == 2
    assert sum(entry["frames"] for entry in report["episodes"]) == report["total_frames"]
    return report


def wait_for_replay(path):
    report_path = path.with_suffix(".validation.json")
    while True:
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report["status"] == "complete":
                try:
                    with h5py.File(path, "r"):
                        return
                except BlockingIOError:
                    pass
            elif report["status"] != "in_progress":
                raise RuntimeError(report.get("error", f"Replay status: {report['status']}"))
        time.sleep(5)


def copy_wrist_chunks(source, destination, key, frame_count):
    assert source.shape == (frame_count, *IMG_SHAPE) and source.dtype == np.uint8
    assert source.chunks == (1, *IMG_SHAPE) and source.compression == "gzip"
    assert source.compression_opts == 1 and not source.shuffle and not source.fletcher32
    assert source.scaleoffset is None
    target = destination.require_dataset(
        key, shape=source.shape, dtype=source.dtype, chunks=source.chunks,
        compression=source.compression, compression_opts=source.compression_opts, exact=True,
    )
    assert target.chunks == source.chunks and target.compression == source.compression
    assert target.compression_opts == source.compression_opts and not target.is_virtual
    for frame in range(frame_count):
        coordinate = (frame, 0, 0, 0)
        filter_mask, raw = source.id.read_direct_chunk(coordinate)
        target.id.write_direct_chunk(coordinate, raw, filter_mask=filter_mask)


def finalize(args, pending_path):
    work = args.output_dir
    target, manifest_path = work / "dataset.hdf5", work / "manifest.json"
    assert not target.exists() and not manifest_path.exists()
    metadata = json.loads((work / "prepared.json").read_text())
    remaining = tuple(episode for episode in EPISODE_IDS if episode not in REVIEWED)
    reviewed_report = replay_metadata(args.reviewed, REVIEWED)
    remaining_report = replay_metadata(args.remaining, remaining)
    if args.prune_generated_replay:
        assert args.remaining == work / "adjusted_rgb_remaining.hdf5"
        assert args.remaining == Path(remaining_report["output"]).resolve()
        assert args.remaining != args.reviewed and args.remaining != args.archive.resolve()
    for key in ("mounts", "camera_configs", "quaternion_order", "mount_frame", "archive_sha256", "fps"):
        assert reviewed_report[key] == remaining_report[key], key
    assert metadata["fps"] == remaining_report["fps"]
    assert Path(reviewed_report["archive"]) == Path(remaining_report["archive"]) == args.archive.resolve()
    assert args.archive.stat().st_size == remaining_report["archive_bytes"]
    assert args.archive.stat().st_mtime_ns == remaining_report["archive_mtime_ns"]
    metadata.update(
        source_archive_sha256=remaining_report["archive_sha256"],
        camera_configs={key: remaining_report["camera_configs"][key] for key in CAMERA_KEYS},
        wrist_mounts=remaining_report["mounts"],
        camera_sources={
            "table_cam": "Original recorded RGB, copied losslessly into dataset.hdf5",
            "left_wrist_cam": "Adjusted recorded-state replay, compressed chunks copied into dataset.hdf5",
            "right_wrist_cam": "Adjusted recorded-state replay, compressed chunks copied into dataset.hdf5",
        },
        storage="Self-contained, lossless HDF5 with three frame-indexed uint8 RGB datasets per episode.",
        replay_shards=[
            {"file": str(path.resolve()), "report": str(path.with_suffix(".validation.json").resolve()),
             "total_frames": report["total_frames"], "episode_ids": report["episode_ids"],
             "source_commit": report["source_commit"], "source_status": report["source_status"],
             "intermediate_retained": not (args.prune_generated_replay and path == args.remaining)}
            for path, report in ((args.reviewed, reviewed_report), (args.remaining, remaining_report))
        ],
    )
    for record in metadata["episodes"]:
        ep = record["episode_id"]
        record["wrist_replay_shard"] = 0 if ep in REVIEWED else 1

    with h5py.File(args.reviewed, "r") as reviewed, h5py.File(args.remaining, "r") as rest:
        for shard in (reviewed, rest):
            assert shard.attrs["status"] == "complete"
            assert json.loads(shard.attrs["mounts_json"]) == metadata["wrist_mounts"]

        free_bytes = shutil.disk_usage(work).free
        wrist_chunk_bytes = sum(
            group[key].id.get_storage_size()
            for shard in (reviewed, rest)
            for group in shard["data"].values()
            for key in CAMERA_KEYS[1:]
        )
        if free_bytes < wrist_chunk_bytes + 128 * 2**20:
            raise OSError(f"Need {wrist_chunk_bytes + 128 * 2**20:,} bytes free to assemble wrists; have {free_bytes:,}")
        print(f"ASSEMBLING {wrist_chunk_bytes:,} compressed wrist bytes; {free_bytes:,} bytes free", flush=True)
        with h5py.File(pending_path, "r+", libver="v110") as output:
            assert output.attrs["status"] in ("prepared", "validated")
            for record in metadata["episodes"]:
                ep, num_frames = record["episode_id"], record["frames"]
                group_path = f"data/demo_{ep}"
                shard = (reviewed, rest)[record["wrist_replay_shard"]]
                origin = shard[group_path]
                summary = json.loads(origin.attrs["validation_json"])
                assert origin.attrs["status"] == summary["status"] == "complete"
                assert int(origin.attrs["frames_written"]) == summary["frames_written"] == num_frames
                assert summary["source_action_sha256"] == record["source_actions_sha256"]
                assert summary["source_expert_action_sha256"] == record["source_expert_actions_sha256"]
                assert summary["max_state_errors"]
                assert all(np.isfinite(x) and x <= 1e-5 for x in summary["max_state_errors"].values())
                record["replay_max_state_errors"] = summary["max_state_errors"]
                group = output[group_path]
                for key in CAMERA_KEYS[1:]:
                    copy_wrist_chunks(origin[key], group, key, num_frames)
                if (ep + 1) % 10 == 0:
                    print(f"ASSEMBLED {ep + 1}/{len(EPISODE_IDS)} episodes", flush=True)
            output.attrs["status"] = "validated"

        # Open from a new file handle, exactly as a consumer will, and validate every row and view.
        with h5py.File(pending_path, "r", libver="v110") as output:
            for record in metadata["episodes"]:
                ep = record["episode_id"]
                group = output[f"data/demo_{ep}"]
                origin = (reviewed, rest)[record["wrist_replay_shard"]][group.name]
                for field in ("state", "action", "table_cam"):
                    checksum_key = f"{field}_rgb_sha256" if field == "table_cam" else f"{field}_sha256"
                    assert digest(group[field][:]) == record[checksum_key]
                for field in CAMERA_KEYS[1:]:
                    rgb = group[field][:]
                    np.testing.assert_array_equal(rgb, origin[field][:])
                    assert np.all(np.max(rgb, axis=(1, 2, 3)) > 0)
                    record[f"{field}_rgb_sha256"] = digest(rgb)
                if (ep + 1) % 10 == 0:
                    print(f"VERIFIED {ep + 1}/{len(EPISODE_IDS)} episodes", flush=True)

    with h5py.File(pending_path, "r+", libver="v110") as output:
        output.attrs["status"] = "complete"
        output.attrs["source_archive_sha256"] = metadata["source_archive_sha256"]
        output.attrs["rotation_representation"] = "row-major first two rows"
    metadata["validation"] = {
        "status": "complete", "all_rgb_frames_read_and_verified": True,
        "proprio_roundtrip_max_abs_error": 0.0,
        "rotation_roundtrip_max_rad": max(record["action_roundtrip_max_rad"] for record in metadata["episodes"]),
        "replay_max_state_error": max(max(record["replay_max_state_errors"].values()) for record in metadata["episodes"]),
    }
    pending_path.replace(target)
    if args.prune_generated_replay:
        args.remaining.unlink()
        print(f"REMOVED VERIFIED INTERMEDIATE {args.remaining}", flush=True)
    publish_json(manifest_path, metadata)
    print(f"DATASET_COMPLETE {metadata['total_frames']} frames -> {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "finalize", "wait-finalize", "build"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--remaining", type=Path, required=True)
    parser.add_argument("--prune-generated-replay", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.reviewed = args.reviewed.resolve()
    args.remaining = args.remaining.resolve()
    pending_path = args.output_dir / "dataset.pending.hdf5"
    if args.phase in ("prepare", "build"):
        prepare(args, pending_path)
    if args.phase in ("build", "wait-finalize"):
        wait_for_replay(args.remaining)
    if args.phase in ("finalize", "wait-finalize", "build"):
        finalize(args, pending_path)


if __name__ == "__main__":
    main()
