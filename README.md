# Hierarchical Action Generation for Bimanual Manipulation

KAIST CS577 (Fall 2026), Team 8. The left Franka holds and aims a rangefinder camera at a target post, and the right Franka presses its spring-loaded shutter. We adapt **Hierarchical Action Flows (`HAF-VLA`, `arXiv:2610.26584v1`)** to post-train **`SmolVLA`** (`lerobot/smolvla_base`) with cumulative action generation (`6D hand position → 18D + hand orientation → 20D + grippers`).

## Results, Analysis & Demonstrations (`train/smolvla_haf/`)

- **Overview, Architecture & Plots:** [`train/smolvla_haf/README.md`](train/smolvla_haf/README.md)
- **Full A100 Experimental Report & Roll-Tilt Analysis:** [`train/smolvla_haf/EXPERIMENT_RESULTS.md`](train/smolvla_haf/EXPERIMENT_RESULTS.md)
- **Slide-Ready Evaluation Tables:** [`train/smolvla_haf/presentation_tables.md`](train/smolvla_haf/presentation_tables.md)
- **Policy Rollout Demos (`10` Success + `10` Failure MP4s):** [`train/smolvla_haf/demos/rollout_videos/README.md`](train/smolvla_haf/demos/rollout_videos/README.md)
- **Scripted-Expert Dataset Demos (`10` MP4s):** [`train/smolvla_haf/demos/dataset_demos/README.md`](train/smolvla_haf/demos/dataset_demos/README.md)

| Metric (`\|roll\| <= 15.0°`, `aim <= 5.0°`) | Single-Stage SmolVLA | HAF-SmolVLA (`+KV`) | HAF No-Cache (Masks Only) |
|---|---:|---:|---:|
| **Pooled `test-80` (`240` rollouts, Seeds 17–19)** | `61.67%` (`148/240`) | **`64.58%` (`155/240`)** | — |
| **Pooled `test-80` Shutter Presses** | `66.67%` (`160/240`) | **`70.00%` (`168/240`)** | — |
| **Seed-17 `test-40` Causal Controls (`n = 40`)** | `67.50%` (`27/40`) | `70.00%` (`28/40`) | **`72.50%` (`29/40`, `0` tilted)** |

![HAF-SmolVLA Architecture](train/smolvla_haf/figures/haf_smolvla_architecture.png)
![Main 3-Seed Evaluation](train/smolvla_haf/figures/eval_test80_3seed_results.png)

## Layout

```
📁 robot-learning/
├── 📁 sim/
│   ├── 📁 assets/   # USD models and textures
│   ├── 📁 scenes/   # Prebuilt scenes from USD assets
│   ├── 📁 tasks/    # Isaac Lab task configs
│   ├── 📁 common/   # Shared simulation code
│   └── 📁 scripts/  # Simulation launch and tests
├── 📁 collect/    # Scripted demo collection
├── 📁 train/
│   └── 📁 smolvla_haf/  # HAF-SmolVLA code, figures, results, analysis & demo videos
├── 📁 docs/
├── 📁 third_party/
│   └── 📁 IsaacLab/  # v3.0.0, git submodule
├── 📄 environment.yml
└── 📄 README.md
```

## Setup

Requires Linux with an NVIDIA RTX GPU, Isaac Sim 6.2.0 (`environment.yml`), and Isaac Lab v3.0.0 (`third_party/IsaacLab` submodule).

```bash
git clone --recursive https://github.com/kaist-projects/cs50700-robot-learning.git
cd cs50700-robot-learning
conda env create -f environment.yml
conda activate isaacsim
# Install Isaac Lab in the active Conda environment
./third_party/IsaacLab/isaaclab.sh -i
```

## Simulation environment

In `Bimanual-CameraShutter-Franka`, the left arm holds and aims the camera at a green post while the right arm presses the shutter.

| Component | Setup |
| --- | --- |
| Simulator | Isaac Sim 6.2.0 with Isaac Lab v3.0.0 |
| Robot arms | Two fixed-base Franka Panda arms |
| Grippers | Franka Panda two-finger parallel grippers |
| Camera | Poly Haven's Camera 01 rangefinder model with a spring-loaded shutter button |

![Two Franka Panda arms with parallel grippers facing each other across the work table, with the camera on it and the green post on a rack beyond it](docs/images/readme/franka-panda-workcell.png)

| Camera prop in Blender | Before pressing | Shutter pressed |
| --- | --- | --- |
| ![Camera 01 rangefinder with its shutter button visible](docs/images/readme/camera-prop.png) | ![Closed gripper hovering above the shutter button in Isaac Lab](docs/images/readme/shutter-approach.png) | ![The same gripper lowered onto the shutter button in Isaac Lab](docs/images/readme/shutter-press.png) |

### Task definition

Use `Bimanual-CameraShutter-Franka` to load the environment defined in [`sim/tasks/camera_shutter.py`](sim/tasks/camera_shutter.py).

| Setting | Summary |
| --- | --- |
| Scene | Two Franka arms, a camera, and fixtures from the [workcell USD](sim/scenes/camera_shutter.usda) |
| Actions | Hand pose and gripper command for each arm |
| Observations | Arm and camera state, shutter travel, aim error, and RGB views |
| Reset | Camera placed within ±4 cm and ±60° of yaw around its start (`LayoutSettings`) |
| Episode end | Shutter press, dropped camera, or timeout |

Run from the repository root.

```bash
conda activate isaacsim

# Open the static scene in Isaac Sim
isaacsim --exec "open_stage.py '$PWD/sim/scenes/camera_shutter.usda'"

# Run the task for a few steps
python sim/scripts/simple_run.py
```

## Demo collection

[`collect/record_scripted_demos.py`](collect/record_scripted_demos.py) records demos from a scripted expert ([`collect/scripted_expert.py`](collect/scripted_expert.py)) that reads the simulator state: the left hand picks up the camera, lifts it, and aims it at the post, and the right hand presses the shutter. Only attempts that press the shutter with the lens within 5° of the post and the camera rolled less than 10° are saved.

| Concern with scripted demos | How the expert handles it |
| --- | --- |
| Idle frames | Overlapping minimum-jerk submovements, so a hand rarely stops; each demo ends at the press |
| Identical paths | Grasp point, heights, timing, aim pose, and arm overlap are sampled per demo; the env randomizes the camera's start pose |
| No recovery behavior | Smooth noise perturbs free-space motion; the clean target is stored as the label (DART-style) |
| Data that already follows the method's stages | Position and orientation always move together, never position first |

The output is an HDF5 file in the layout of Isaac Lab's `record_demos.py` (`actions`, `obs`, `states`, `initial_state` per demo), so `replay_demos.py` can replay it. Two keys are added: `expert_actions`, the clean 16D labels to train on (`actions` holds the executed, noisy ones), and `expert_seed`, which reproduces each demo's plan. The [dataset and HAF mapping notes](docs/ai/2026-11-26-demo-dataset-haf-mapping.md) describe every key and how the demos become HAF-VLA training data.

```bash
conda activate isaacsim

# Pilot: 10 demos (about 10 s each), then check the statistics and videos of six contrasting demos
python collect/record_scripted_demos.py --num_demos 10 --seed 0 --dataset_file collect/datasets/random_part1.hdf5
python collect/summarize_demos.py collect/datasets/random_part1.hdf5
python collect/render_demo_videos.py collect/datasets/random_part1.hdf5

# The remaining 110 with another seed, merged into one file
python collect/record_scripted_demos.py --num_demos 110 --seed 1 --dataset_file collect/datasets/random_part2.hdf5
python third_party/IsaacLab/scripts/tools/merge_hdf5_datasets.py \
    --input_files collect/datasets/random_part1.hdf5 collect/datasets/random_part2.hdf5 \
    --output_file collect/datasets/camera_shutter_random.hdf5

# Watch a few in a GUI window; --noise_scale 0 records noise-free demos
python collect/record_scripted_demos.py --num_demos 3 --viz kit --dataset_file collect/datasets/preview.hdf5
```

## Assets

The simulation loads its assets from [`sim/assets/`](sim/assets/).

| Folder | Asset | Source |
| --- | --- | --- |
| [`franka_panda/`](sim/assets/franka_panda/) | Franka Panda arm with a two-finger gripper | [Isaac Lab USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/IsaacLab/Robots/FrankaEmika/Legacy/panda_instanceable.usd) |
| [`camera_prop/`](sim/assets/camera_prop/) | Rangefinder camera with a spring-loaded shutter | [Poly Haven Camera 01 (CC0)](https://polyhaven.com/a/Camera_01) |
| [`packing_table/`](sim/assets/packing_table/) | Heavy-duty worktable | [Isaac Sim Packing Table USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01/SM_HeavyDutyPackingTable_C02_01.usd) |
| [`office_rack/`](sim/assets/office_rack/) | Storage rack for the green target | [Isaac Sim Office Rack USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Environments/Office/Props/SM_Rack1m.usd) |
