# Scripted demos and how they map onto HAF-VLA training

Status: 2026-11-26. The demo dataset is recorded. Conversion to a LeRobot dataset for OpenPi is not done yet; section 5 is the spec for it. Decisions still open are listed in section 7.

## 1. Dataset

`collect/datasets/camera_shutter_random.hdf5` (git-ignored, 2.6 GB) holds 120 successful demos recorded at 20 Hz, from 120 attempts (a 10-demo pilot plus 110). At each reset the env places the camera within ±4 cm in x and y and ±60° in yaw of its start pose, (0.35, 0.15) m with yaw 0.

`python collect/summarize_demos.py collect/datasets/camera_shutter_random.hdf5` prints these statistics:

| Statistic | Min / median / max |
| --- | --- |
| Length (steps) | 127 / 149 / 169 (17,898 frames in total) |
| Shutter travel when saved (mm) | -3.99 / -3.36 / -3.02 |
| Final lens aim error (deg) | 0.46 / 0.79 / 3.46 |
| Final camera roll, absolute (deg) | 0.66 / 1.61 / 8.89 |
| Camera start yaw (deg) | -59.9 / -8.6 / 59.7 |
| Left hand turn from its start (deg) | 6.8 / 35.0 / 59.9 |
| Right hand turn from its start (deg) | 5.8 / 10.2 / 14.8 |
| Steps with both hands still (%) | 3.1 / 6.6 / 10.3 |

Why the start pose is random: in an earlier fixed-start version the hands turned by only 6 to 15 degrees, so the orientation dimensions were nearly constant and HAF's second stage would have had little to learn. With the random start the left hand turns to grasp and turns back to aim (median 35 degrees). Start yaws cover the range evenly: 4 to 14 demos in each 10-degree bin, against 10 expected. Setting `camera_prop_xy_range_m` and `camera_prop_yaw_range_deg` in `LayoutSettings` to 0 gives the fixed start again.

## 2. How the demos are made

A scripted expert (`collect/scripted_expert.py`) reads the simulator state and drives both hands; `collect/record_scripted_demos.py` records it.

1. The left hand reaches above the left end of the camera body, descends, and closes while it arrives.
2. It lifts the camera and moves and turns it so the lens points at the green post. While the camera is held, the hand target follows the measured hand-to-camera transform rather than the planned one, phased in with a minimum-jerk weight over the lift. This corrects both the hand's tracking lag after a large wrist turn and any slip of the camera in the fingers, so the camera stays on its path and level.
3. While the camera is still moving, the right hand approaches above the shutter button and closes its fingers.
4. Once the camera is aimed, the right hand presses along the button axis, pushing deeper in 1.5 mm steps until the shutter is down.

An attempt is saved only if the task's success term fires (shutter travel past 3 mm), the lens aim error is at most 5 degrees, and the camera is rolled about its lens axis by at most 10 degrees. A dropped camera or 20 s without a press discards it.

Collection runs in two steps: a 10-demo pilot, checked with `summarize_demos.py` and the videos, then the remaining 110 with a different `--seed`, merged with Isaac Lab's `scripts/tools/merge_hdf5_datasets.py`. The random set merges the pilot (seed 0, demos 0-9) and the rest (seed 1, demos 10-119); the part files were deleted after merging.

Scripted demos have known problems; the expert is built against them:

| Problem | Countermeasure |
| --- | --- |
| Idle frames teach the policy to stall | Overlapping minimum-jerk submovements; each demo ends at the press |
| Identical paths, no coverage | Grasp point, heights, timing, aim pose, and arm overlap are sampled per demo; the start pose is randomized |
| No recovery behavior | Smooth noise perturbs free-space motion while the clean target is stored as the label (DART-style) |
| Data already shaped like the method | Position and orientation always move together; no segment moves first and turns later (see 4.3) |

Why not teleoperation: HAF used kinematically matched master arms. Here only a keyboard and mouse are available, and Isaac Lab's keyboard teleop moves one arm at a time in fixed steps, which is slow and produces exactly the idle frames above.

## 3. File layout

Isaac Lab's `record_demos.py` layout, so `replay_demos.py` can replay a demo. Each demo is `data/demo_<i>` with `T` steps.

| Key | Shape | Content |
| --- | --- | --- |
| `expert_actions` | (T, 16) | Clean expert action: the training label |
| `actions` | (T, 16) | Action actually executed (label plus noise) |
| `obs/table_cam`, `obs/left_wrist_cam`, `obs/right_wrist_cam`, `obs/lens_cam` | (T, 224, 224, 3) uint8 | RGB images |
| `obs/left_joint_pos`, `obs/right_joint_pos` | (T, 9) | 7 arm joints (rad) and 2 finger joints (m) |
| `obs/left_hand_pose`, `obs/right_hand_pose` | (T, 7) | `panda_hand` pose in the env frame: xyz (m) + quaternion (x, y, z, w) |
| `obs/camera_prop_pose` | (T, 7) | Camera body pose in the env frame |
| `obs/shutter_pos` | (T, 1) | Shutter joint (m): about -0.0002 at rest, -0.004 fully pressed |
| `obs/lens_aim_error` | (T, 1) | Angle between the lens axis and the line to the post (rad) |
| `processed_actions` | (T, 18) | Per arm: the 7D pose command and the two finger targets |
| `states/...` | (T, ...) | Full simulator state after each step |
| `initial_state/...` | (1, ...) | State after reset, including the camera's random start pose |
| `expert_seed` | (1, 1) | Seed that reproduces the demo's sampled plan |

Timing: `obs[t]` is recorded before `actions[t]` is applied, so (`obs[t]`, `expert_actions[t]`) is one training pair. The last `obs/shutter_pos` is therefore not yet past -3 mm; the press shows in `states/articulation/camera_prop/joint_position`.

16D action layout (`common/franka.py`):

| Index | Content |
| --- | --- |
| 0-2 | Left `panda_hand` target position (m), in the left arm's base frame |
| 3-6 | Left target orientation, quaternion (x, y, z, w), same frame |
| 7 | Left gripper: +1 open, -1 close |
| 8-10 | Right target position (m), in the right arm's base frame |
| 11-14 | Right target orientation, quaternion (x, y, z, w) |
| 15 | Right gripper |

Targets are absolute poses, not deltas; differential IK turns them into joint targets.

## 4. HAF-VLA, the parts that shape the data

Source: Gu et al., arXiv:2610.26584 (`docs/papers/2610.26584v1.md`), sections 3.1 to 3.4 and appendices S1 and S2.

### 4.1 What HAF trains on

| Item | HAF |
| --- | --- |
| Model | π0.5 (openpi) with learnable stage embeddings, stage masks, and a cross-stage KV cache |
| Action chunk | H = 100 steps by D = 32 dims: 26 effective, 6 zero-padded |
| Action content | 14 arm joint targets, 2 hand open-close commands, 3 locomotion velocities, 2 head joints, 4 waist commands, 1 skill mode |
| Image | One egocentric RGB camera |
| State | Proprioception (36D on Tian Gong 2.0, 99D on 3.0), quantile-normalized and discretized into prompt tokens |
| Language | One task-level instruction per task |
| Normalization | Per-dimension 1% and 99% quantiles, for actions and states |
| Data | 120 teleoperated demos per task, start positions varied over 3 to 9 placements |
| Training | LoRA (gemma_2b_lora, rank 16) on the VLM, trainable gemma_300m action expert, 50k steps, batch 64, peak LR 2.5e-5 with cosine decay |
| Inference | Three stages of 10 denoising steps each; executes the first 40 of 100 steps, then re-plans |

### 4.2 Stages are masks, not separate data

HAF does not record body parts separately. Different input devices (master arms for arms and hands, a joystick for locomotion and waist, an IMU for the head) are used in the same demonstration, so every timestep holds all 26 dimensions.

Stages exist only in training: each stage s has a binary mask m_s over the action dimensions, and the same ground-truth chunk is masked three times. The stage s input is the masked noisy chunk, and its target is the masked flow velocity. The losses of the three stages are summed. Cross-stage caches are built from the masked ground truth (teacher forcing).

Our demos are recorded the same way: one action vector per timestep with all dimensions, split into stages only by masks.

### 4.3 Why the demos move position and orientation together

The three stages all predict the same future window. They differ only in generation order: first where the hands go, then how they are turned given that plan, then the grippers. "Position, then orientation" is an order of generation, not of motion.

If the scripted hands translated first and turned afterwards, every chunk would follow a fixed rule (the turn starts when the translation stops), which stage 2 could read straight off the stage 1 cache. A win for HAF would then not show whether coarse-to-fine generation helps in general or only on data shaped like the method, and the stage-order ablation would be biased toward the forward order. Human teleop data, as HAF used, does not have that shape. Of the steps in which a hand moves, 67% both translate and rotate it.

## 5. Mapping onto our setup

### 5.1 Action vector

20 effective dimensions, padded to π0.5's `action_dim` of 32 (openpi pads in its model transforms, so store the 20).

| Index | Content | Stage (forward order) |
| --- | --- | --- |
| 0-2 | Left xyz | 1 |
| 3-8 | Left rotation, 6D | 2 |
| 9 | Left gripper | 3 |
| 10-12 | Right xyz | 1 |
| 13-18 | Right rotation, 6D | 2 |
| 19 | Right gripper | 3 |
| 20-31 | Zero padding | none |

Cumulative stage masks:

- m1 = {0, 1, 2, 10, 11, 12}
- m2 = m1 + {3..8, 13..18}
- m3 = m2 + {9, 19} (all effective dimensions)

Reverse-order ablation from the proposal (grippers, then orientation, then position): m1 = {9, 19}, m2 = m1 + {3..8, 13..18}, m3 = all. Stage-count ablations merge masks. All variants train on the same data.

Correspondence with HAF:

| HAF | Ours |
| --- | --- |
| Stage 1: locomotion, head, skill (6 dims) | Hand positions (6 dims) |
| Stage 2: + waist (4 dims) | + hand orientations (12 dims) |
| Stage 3: + arms and hands (16 dims) | + grippers (2 dims) |
| Grouped by body part along the kinematic chain | Grouped by aspect of the same two hands |

### 5.2 Converting the 16D HDF5 action to 20D

- Use `expert_actions`, not `actions`.
- xyz: copy (meters, each arm's base frame).
- Rotation: quaternion (x, y, z, w) to rotation matrix R, then the first two columns flattened as (R00, R10, R20, R01, R11, R21). Decode with Gram-Schmidt on the two columns and a cross product for the third.
- Gripper: -1 (close) to 1, +1 (open) to 0, matching HAF's normalized open-close command. At deployment, values above 0.5 mean close.

### 5.3 Observations and prompt

| openpi input | Source |
| --- | --- |
| `base_0_rgb` | `obs/table_cam` |
| `left_wrist_0_rgb` | `obs/left_wrist_cam` |
| `right_wrist_0_rgb` | `obs/right_wrist_cam` |
| State (18D) | `obs/left_joint_pos` + `obs/right_joint_pos` |
| Prompt | "Pick up the camera with the left hand, aim it at the green post, and press the shutter with the right hand." |

π0.5 has three image slots, so `lens_cam` is unused (section 7). `obs/camera_prop_pose`, `obs/shutter_pos`, and `obs/lens_aim_error` are simulator ground truth a real robot would not have; keep them out of the policy input and use them for evaluation metrics (aim error, time to shot).

### 5.4 Horizon

Action horizon H = 50 (2.5 s at 20 Hz), which is also openpi's π0.5 default. HAF's 100 would cover two thirds of a 150-step demo. Chunks that run past the end of a demo are padded with the last frame by the LeRobot loader, so the policy learns to hold its final pose after the press.

### 5.5 Normalization

Run openpi's `compute_norm_stats` (quantiles for π0.5). Check the right hand's 6D rotation dimensions: they vary little even in the random set, and openpi's troubleshooting notes that near-zero q01 to q99 ranges cause numerical problems.

### 5.6 Training config, HAF versus suggestion

| Setting | HAF | Suggestion here |
| --- | --- | --- |
| Base | π0.5 checkpoint | Same |
| Adaptation | LoRA rank 16 on the VLM, action expert trainable | Same |
| Steps, batch | 50k, 64 | Fewer: 120 demos are about 18k frames, so 50k steps of 64 is roughly 180 epochs; watch validation loss |
| Horizon, executed | 100, 40 | 50, open (see section 7) |
| Denoising | 3 stages of 10 steps | Same; baseline π0.5 with 10 and 30 steps, as in HAF's budget control |
| GPU | RTX 5090 inference; A100s for baselines | LoRA fine-tuning needs more than 22.5 GB (openpi README), so a 16 GB card cannot train |

## 6. Simulator changes the demos depend on

The demos were recorded with these local changes to `sim/`. Training and evaluation must use the same env, so they belong in the same commit series as `collect/`.

| File | Change | Why |
| --- | --- | --- |
| `sim/common/franka.py` | `FRANKA_PANDA_LEGACY_HIGH_PD_CFG` instead of `FRANKA_PANDA_HIGH_PD_CFG` | The non-legacy config expects a mimic joint that the legacy USD lacks, which leaves `panda_finger_joint2` undriven; the gripper could not hold anything |
| `sim/assets/camera_prop/camera.usda` | `GripMaterial` (friction 1.2 / 1.0, combine mode max) and a 1 cm torsional patch on the housing | Held at one end, the camera rolled about 45 degrees out of the grasp at default friction |
| `sim/tasks/camera_shutter.py` | `update_latest_camera_pose=True` on `lens_cam` | Isaac Lab keeps a camera's initial pose by default, which froze `lens_aim_error` at its start value |
| `sim/tasks/camera_shutter.py` | `randomize_camera_prop` reset event, ranges in `LayoutSettings` | Start-pose randomization for Pass 2 |

## 7. Limitations and open decisions

Limitations:

- Wrist cameras are blocked for roughly the last quarter of each demo, when the hands meet. The mount sits 13 cm to the side of each hand; facing outward puts it inside the arm's own links, which is worse. Fixing it means moving the mount in `wrist_cam_cfg`.
- From the table camera, the shutter button is a few pixels, so the final press may rely on state more than on images.
- Stage 3 adds only two binary gripper dimensions, against 16 in HAF, so its effect may be small. The planned three-finger hand would enlarge it.
- The camera slips in the grasp and rolls about its lens axis, because it is held at one end: its weight and the press act about 5 and 9 cm from the fingers. Without correction, 12 of 120 random-start demos ended rolled by more than 10 degrees, almost all with start yaws below -40 degrees, which left that range nearly uncovered. Grasp tracking now turns the hand back against the roll, and the roll check discards what remains. The press still adds 2 to 5 degrees of roll, and the left hand's correction shows as small kinks (up to 0.5 degrees per step squared) in its orientation labels during the last few steps.
- The right hand turns little even in the random set, because its press pose follows the aim pose. Randomizing the post position would add variety, but `lens_aim_error` reads the post position once at startup and would have to change first.
- Demos are scripted and smooth, not human.

Open decisions:

- Steps executed per chunk (HAF's ratio, 40 of 100, would be 20 of 50).
- Whether `lens_cam` should replace one wrist camera.
- Training hardware (more than 22.5 GB) and step count.

## 8. Reproducing

```bash
conda activate isaacsim

# Random start (current settings): a 10-demo pilot, check it, then the rest with another seed, then merge
python collect/record_scripted_demos.py --num_demos 10 --seed 0 --dataset_file collect/datasets/random_part1.hdf5
python collect/summarize_demos.py collect/datasets/random_part1.hdf5
python collect/record_scripted_demos.py --num_demos 110 --seed 1 --dataset_file collect/datasets/random_part2.hdf5
python third_party/IsaacLab/scripts/tools/merge_hdf5_datasets.py \
    --input_files collect/datasets/random_part1.hdf5 collect/datasets/random_part2.hdf5 \
    --output_file collect/datasets/camera_shutter_random.hdf5

# Statistics and videos
python collect/summarize_demos.py collect/datasets/camera_shutter_random.hdf5
python collect/render_demo_videos.py collect/datasets/camera_shutter_random.hdf5
```

Setup notes from Ubuntu 26.04 (should apply to other hosts with Isaac Lab's installer):

- `isaaclab.sh -i` installs torch `2.11.0+cu130` regardless of the cu128 index in `environment.yml`. Its NVRTC cannot find `libnvrtc-builtins.so.13.0` (TorchScript fails in `articulation_data.py`) until the env's `nvidia/cu13/lib` is on `LD_LIBRARY_PATH`. With the env active, run the command below, then reactivate the env:
  `conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13/lib`
- `isaaclab.sh -i` calls `sudo apt-get install cmake` when `cmake` is missing; `pip install cmake` in the env avoids sudo.
