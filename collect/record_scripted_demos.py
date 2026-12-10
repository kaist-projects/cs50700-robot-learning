"""Record scripted camera-shutter demos into an Isaac Lab HDF5 dataset.

Each attempt resets the env, lets the scripted expert in scripted_expert.py drive both arms, and keeps the episode
only if the shutter is pressed with the camera aimed at the subject and held level. The file has record_demos.py's
layout (actions, obs, states, initial_state per demo), so Isaac Lab's replay_demos.py can replay it. Two keys are added:
- expert_actions: the clean expert targets. They are the training labels, since actions holds the noisy executed ones.
- expert_seed: the seed that reproduces the demo's sampled plan.

Run from the repository root in the `isaacsim` conda env:

    python collect/record_scripted_demos.py --num_demos 100
    python collect/record_scripted_demos.py --num_demos 3 --viz kit   # watch in a GUI window
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record scripted demos for the bimanual camera-shutter task.")
parser.add_argument("--num_demos", type=int, default=10, help="Number of successful demos to save.")
parser.add_argument(
    "--dataset_file", default="collect/datasets/camera_shutter_random.hdf5", help="Output HDF5 file (must not exist)."
)
parser.add_argument("--seed", type=int, default=0, help="Base seed; attempt i uses seed * 100000 + i.")
parser.add_argument("--noise_scale", type=float, default=1.0, help="Scale of the injected motion noise; 0 disables it.")
parser.add_argument("--max_steps", type=int, default=400, help="Steps before an attempt counts as failed (20 s).")
parser.add_argument(
    "--max_attempts", type=int, default=None, help="Stop after this many attempts (default: 3 per requested demo)."
)
parser.add_argument(
    "--max_aim_error_deg", type=float, default=5.0, help="Discard presses whose lens aim error is larger than this."
)
parser.add_argument(
    "--max_roll_deg",
    type=float,
    default=10.0,
    help="Discard presses with the camera rolled more than this about its lens axis (it can slip in the grasp).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_overrides = parser.parse_known_args()
simulation_app = AppLauncher(args_cli, enable_cameras=True).app

import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import tasks  # noqa: E402
from scripted_expert import ScriptedExpert  # noqa: E402


def main():
    dataset_file = Path(args_cli.dataset_file)
    if dataset_file.exists():
        raise SystemExit(f"{dataset_file} already exists; choose another --dataset_file so no demos are overwritten.")
    env, success_term = make_env(dataset_file)

    max_attempts = args_cli.max_attempts or 3 * args_cli.num_demos
    outcomes = {"saved": 0, "off_aim": 0, "tilted": 0, "dropped": 0, "timeout": 0}
    saved, attempts, lengths = 0, 0, []
    start = time.time()
    while saved < args_cli.num_demos and attempts < max_attempts and simulation_app.is_running():
        attempts += 1
        seed = args_cli.seed * 100000 + attempts
        env.recorder_manager.reset()
        env.reset()
        expert = ScriptedExpert(env, seed=seed, noise_scale=args_cli.noise_scale)
        outcome, steps, aim_deg = run_attempt(env, expert, success_term, seed)
        outcomes[outcome] += 1
        if outcome == "saved":
            saved += 1
            lengths.append(steps)
        aim = f", aim error {aim_deg:.1f} deg" if aim_deg is not None else ""
        print(f"[collect] attempt {attempts}: {outcome} after {steps} steps{aim} ({saved}/{args_cli.num_demos} saved)")

    elapsed = time.time() - start
    mean_len = sum(lengths) / len(lengths) if lengths else 0.0
    print(f"[collect] {saved} demos in {attempts} attempts ({outcomes}), mean length {mean_len:.0f} steps, "
          f"{elapsed / 60:.1f} min -> {dataset_file}")
    env.close()


def make_env(dataset_file: Path) -> tuple[ManagerBasedRLEnv, DoneTerm]:
    """Build the env with a recorder, as record_demos.py does: success is checked here, and only successes export."""
    env_cfg = parse_env_cfg(tasks.CAMERA_SHUTTER_TASK, num_envs=1, overrides=hydra_overrides)
    env_cfg.seed = args_cli.seed  # the reset events sample the camera's start pose, so seed them too
    success_term, env_cfg.terminations.success = env_cfg.terminations.success, None
    env_cfg.terminations.time_out = None  # --max_steps bounds each attempt instead
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(dataset_file.parent)
    env_cfg.recorders.dataset_filename = dataset_file.stem
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    return ManagerBasedRLEnv(cfg=env_cfg), success_term


def run_attempt(
    env: ManagerBasedRLEnv, expert: ScriptedExpert, success_term: DoneTerm, seed: int
) -> tuple[str, int, float | None]:
    """Step the expert until the shutter is pressed, the camera drops, or --max_steps runs out.

    Returns the outcome ("saved", "off_aim", "tilted", "dropped", or "timeout"), the steps taken, and the aim error
    at a press.
    """
    env.recorder_manager.add_to_episodes("expert_seed", torch.tensor([[seed]], device=env.device))
    for step in range(args_cli.max_steps):
        clean, executed = expert.act(step)
        env.recorder_manager.add_to_episodes("expert_actions", clean)
        obs, _, terminated, _, _ = env.step(executed)
        if terminated[0]:
            return "dropped", step + 1, None  # the env has already reset and discarded the episode
        if bool(success_term.func(env, **success_term.params)[0]):
            aim_deg = math.degrees(obs["policy"]["lens_aim_error"][0, 0].item())
            if aim_deg > args_cli.max_aim_error_deg:
                return "off_aim", step + 1, aim_deg
            if abs(camera_roll_deg(env)) > args_cli.max_roll_deg:
                return "tilted", step + 1, aim_deg
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], device=env.device))
            env.recorder_manager.export_episodes([0])
            return "saved", step + 1, aim_deg
    return "timeout", args_cli.max_steps, None


def camera_roll_deg(env: ManagerBasedRLEnv) -> float:
    """How far the camera's width axis (prop +y) tilts out of the horizontal: 0 for a level photo."""
    width_axis = math_utils.matrix_from_quat(env.scene["camera_prop"].data.root_quat_w.torch[:1])[0, :, 1]
    return math.degrees(math.asin(max(-1.0, min(1.0, width_axis[2].item()))))


if __name__ == "__main__":
    main()
    simulation_app.close()
