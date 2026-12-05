# SmolVLA shutter baseline

Fine-tune LeRobot SmolVLA on the two-Franka camera shutter task. The pipeline builds a self-contained `dataset.hdf5` for all 120 demonstrations, with 17,898 aligned frames at 20 Hz. The episode split is 100 training demonstrations (14,905 frames) and 20 held-out demonstrations (2,993 frames), stratified by initial camera yaw. The final `manifest.json` appears only after the builder verifies all rows and views. It records the exact split, replay provenance, camera mounts, training statistics, and checksums.

## Environment and model

Use [.venv and dependency setup](ENVIRONMENT.md) and the local assets recorded in [assets/revisions.json](assets/revisions.json). The policy starts from `lerobot/smolvla_base` at `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`. The backbone config and tokenizer are from `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d208e19519c36917aa170fffc7e381aa0ad`. The integrated base checkpoint supplies all model weights. Loading and training use local assets offline.

CPU verification covered a strict pretrained load and an AdamW update with the VLM frozen. A separate small-model test verified checkpoint save and restore. A separate CPU smoke test used an aligned demo 40 frame with both adjusted wrists at the stock 512-pixel model input and a 16-step action horizon. Flow loss and denoised actions were finite. The GPU pilots completed on an RTX 3090. The [recorded selection](runs/shutter/selection.json) chose batch 16 for 10,000 optimizer updates. Training launched, and the first recovery checkpoint was published at step 25. A CPU reload recovered the saved optimizer and random-number generator states and produced a finite 16×20 action chunk on held-out demo 4. Read [metrics.jsonl](runs/shutter/train/metrics.jsonl) and [latest.json](runs/shutter/train/latest.json) for current progress.

## Data and training

- The input order is table, left wrist, right wrist. The HDF5 keys are `table_cam`, `left_wrist_cam`, and `right_wrist_cam`. Images are 224×224 RGB uint8 before model preprocessing. The table view comes from the original recording. Both wrist views come from adjusted-camera replay.
- The 18D pre-action state contains seven joints and two finger positions per arm, left then right. Angles are in radians and finger positions are in metres.
- Each 20D clean expert action contains two 10D absolute `panda_hand` targets, left then right, in their respective arm base frames. Each target is XYZ in metres, the first two rows of the active rotation matrix in row-major order, then the gripper command. The gripper commands are `-1` for close and `+1` for open.
- The stock flow-matching model trains the expert and projections with the VLM frozen. The trainer fits mean and standard deviation using training frames, uses a 16-step action horizon by default, and masks episode-tail padding and unused action dimensions in the loss. Held-out loss uses the same normalization and the same per-element flow loss.

## Monitor, start, or resume

Run from the training workspace. The active tmux session is `smolvla-shutter-baseline`.

```bash
cd /home/ubuntu/cs577/smolvla-camera
tmux capture-pane -t smolvla-shutter-baseline -p -S -40
tail -n 20 baseline-launch.log rerender.log build_dataset.log

# These files appear after profiling or during training.
cat runs/shutter/selection.json
tail -F runs/shutter/train/metrics.jsonl
cat runs/shutter/train/latest.json
```

Start a fresh run with the runner below. It waits for the verified manifest, profiles batches 4 and 8 and tries 16 when projected memory permits. It selects the highest measured throughput with 3 GiB GPU headroom and uses gradient accumulation to reach effective batch 16. The selected command, measured throughput and peaks, optimizer step count, and estimated optimizer time are written to `runs/shutter/selection.json`. Pilot logs and `profile.json` live under `runs/shutter/pilot-bs*/`. The first checkpoint is scheduled at optimizer update 25 and subsequent saves are every 500 updates and at the end. The trainer keeps the latest checkpoint, including losslessly compressed optimizer state and the trainable weights. Keep the original local base and processor assets for both resume and inference.

```bash
cd /home/ubuntu/cs577/smolvla-camera
# Fresh run in a separate output directory.
.venv/bin/python -u run_baseline.py --output runs/shutter-repeat

# Resume the original training run after it has stopped and latest.json exists.
.venv/bin/python -u run_baseline.py --resume
```

## Replay and assemble again

The following commands reuse the ten previously reviewed episodes and replay the other 110 using the same mount file. `rerender.log` and `build_dataset.log` in the original workspace record the current run. The verification report for each shard records its source revision and working-tree status. Set `shutter_repro` to a filesystem with space for both the temporary replay shard and the assembled HDF5.

```bash
cs577_root=/home/ubuntu/cs577
shutter_repo="$cs577_root/cs50700-robot-learning"
shutter_work="$cs577_root/smolvla-camera"
shutter_repro="$shutter_work/repro"
shutter_archive="$cs577_root/camera_shutter_dataset.zip"
shutter_reviewed="$cs577_root/camera-shutter-camera-adjustment/adjusted_rgb.hdf5"
mkdir -p "$shutter_repro"
cd "$shutter_repo"
mapfile -t shutter_ids < <(
  seq 0 119 | awk '$1 !~ /^(0|13|26|40|53|66|79|93|106|119)$/'
)
"$cs577_root/environment/isaacsim-run.sh" collect/rerender_camera_views.py \
  --archive "$shutter_archive" --mounts collect/wrist_camera_mounts.json \
  --output "$shutter_repro/adjusted_rgb_remaining.hdf5" --hash-archive \
  --episodes "${shutter_ids[@]}"
PYTHONPATH="$shutter_repo/collect" "$cs577_root/environment/isaacsim/bin/python" \
  "$shutter_work/build_dataset.py" build --archive "$shutter_archive" \
  --output-dir "$shutter_repro" --reviewed "$shutter_reviewed" \
  --remaining "$shutter_repro/adjusted_rgb_remaining.hdf5"
```

## Run inference from the latest checkpoint

This example reads the first held-out observation and prints the raw action chunk shape and first target for each arm. Replace the HDF5 inputs with live pre-action state and the same three ordered, batched RGB views for deployment.

```bash
cd /home/ubuntu/cs577/smolvla-camera
.venv/bin/python - <<'PY'
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from train_smolvla import CAMERAS, load_checkpoint_policy, predict_action_chunk

run_dir = Path("runs/shutter/train")
latest = json.loads((run_dir / "latest.json").read_text())
policy, run = load_checkpoint_policy(run_dir / latest["checkpoint"], "cuda:0")
with h5py.File(run["dataset"], "r") as data:
    demo = data[f"data/demo_{run['val_episode_ids'][0]}"]
    state = demo["state"][0:1]
    rgb = {camera: demo[camera][0:1] for camera in CAMERAS}
chunk = predict_action_chunk(policy, run, state, rgb).cpu().numpy()
print(chunk.shape)  # batch × horizon × 20, unnormalized

for side, arm in zip(("left", "right"), chunk[0, 0].reshape(2, 10), strict=True):
    row0 = arm[3:6].astype(np.float64)
    length0 = np.linalg.norm(row0)
    if not np.isfinite(length0) or length0 < 1e-8:
        raise ValueError(f"Invalid first rotation row for {side}")
    row0 /= length0
    row1 = arm[6:9] - np.dot(arm[6:9], row0) * row0
    length1 = np.linalg.norm(row1)
    if not np.isfinite(length1) or length1 < 1e-8:
        raise ValueError(f"Invalid second rotation row for {side}")
    row1 /= length1
    matrix = np.stack((row0, row1, np.cross(row0, row1)))
    quaternion_xyzw = Rotation.from_matrix(matrix).as_quat()
    gripper = 1 if arm[9] >= 0 else -1
    print(side, arm[:3], quaternion_xyzw, gripper)
PY
```
