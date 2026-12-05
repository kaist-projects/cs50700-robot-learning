"""Fine-tune the upstream LeRobot SmolVLA base policy on shutter demonstrations."""

from __future__ import annotations

import argparse
import bisect
import fcntl
import gzip
import io
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# All model artifacts are supplied locally, including the VLM config and tokenizer.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from haf_smolvla import (
    ARCH_CHOICES,
    CROSS_STAGE_ATTN_CHOICES,
    HAFSmolVLAPolicy,
    STAGE_LOSS_REDUCTION_CHOICES,
    TIME_SAMPLING_CHOICES,
    metadata_for_arch,
)


CAMERAS = ("table_cam", "left_wrist_cam", "right_wrist_cam")
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
STATE_KEY = "observation.state"
ACTION_KEY = "action"
TOKEN_KEY = "observation.language.tokens"
TOKEN_MASK_KEY = "observation.language.attention_mask"
STATE_DIM = 18
ACTION_DIM = 20


@dataclass(frozen=True)
class Normalization:
    state_mean: list[float]
    state_std: list[float]
    action_mean: list[float]
    action_std: list[float]

    def tensors(self, device):
        return {
            name: torch.as_tensor(value, device=device, dtype=torch.float32)
            for name, value in vars(self).items()
        }


class ShutterDataset(Dataset):
    def __init__(self, path, episode_ids, horizon):
        self.path = Path(path)
        self.episode_ids = list(episode_ids)
        self.horizon = horizon
        self.file = None
        self.ends = []
        self.image_shapes = {}
        with h5py.File(self.path, "r") as source:
            for episode_id in self.episode_ids:
                episode = source[f"data/demo_{episode_id}"]
                frames = len(episode[ACTION_KEY])
                if frames == 0 or episode["state"].shape != (frames, STATE_DIM):
                    raise ValueError(f"{episode.name} has invalid state shape")
                if episode[ACTION_KEY].shape != (frames, ACTION_DIM):
                    raise ValueError(f"{episode.name} has invalid action shape")
                for camera in CAMERAS:
                    image = episode[camera]
                    if image.ndim != 4 or image.shape[-1] != 3 or len(image) != frames:
                        raise ValueError(f"{image.name} is not aligned NHWC RGB")
                    if image.dtype != np.uint8:
                        raise ValueError(f"{image.name} must store uint8 RGB")
                    shape = (3, *image.shape[1:3])
                    if shape != self.image_shapes.setdefault(camera, shape):
                        raise ValueError(f"{image.name} resolution varies across episodes")
                    if image.is_virtual:
                        for virtual in image.virtual_sources():
                            path = Path(os.fsdecode(virtual.file_name))
                            if path != Path(".") and not (self.path.parent / path).is_file():
                                raise FileNotFoundError(self.path.parent / path)
                self.ends.append(frames + (self.ends[-1] if self.ends else 0))
        if not self.ends:
            raise ValueError("Each split must contain at least one episode")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self.ends, index)
        frame = index - (self.ends[episode_index - 1] if episode_index else 0)
        valid = min(self.horizon, self.ends[episode_index] - index)
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        episode = self.file[f"data/demo_{self.episode_ids[episode_index]}"]
        actions = np.zeros((self.horizon, ACTION_DIM), dtype=np.float32)
        actions[:valid] = episode[ACTION_KEY][frame : frame + valid]
        if valid < self.horizon:
            actions[valid:] = actions[valid - 1]
        result = {
            STATE_KEY: torch.from_numpy(episode["state"][frame].astype(np.float32)),
            ACTION_KEY: torch.from_numpy(actions),
            "action_valid": torch.arange(self.horizon) < valid,
        }
        for camera, key in zip(CAMERAS, IMAGE_KEYS, strict=True):
            result[key] = torch.from_numpy(episode[camera][frame]).permute(2, 0, 1)
        return result


def training_normalization(path, train_ids):
    columns = {"state": [], ACTION_KEY: []}
    with h5py.File(path, "r") as source:
        for episode_id in train_ids:
            episode = source[f"data/demo_{episode_id}"]
            for key, arrays in columns.items():
                values = np.asarray(episode[key], dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(f"{episode[key].name} contains nonfinite targets or observations")
                arrays.append(values)
    stats = {}
    for key, arrays in columns.items():
        values = np.concatenate(arrays)
        stats[f"{key}_mean"] = values.mean(axis=0).tolist()
        stats[f"{key}_std"] = np.maximum(values.std(axis=0), 1e-6).tolist()
    return Normalization(**stats)


class TrainingBatches:
    """Frame-balanced shuffle reproducible from the next global update number."""

    def __init__(self, size, batch_size, seed, start_step, stop_step, accumulate=1):
        self.size = size
        self.batch_size = batch_size
        self.accumulate = accumulate
        self.seed = seed
        self.start_step = start_step
        self.stop_step = stop_step

    def __iter__(self):
        effective_batch = self.batch_size * self.accumulate
        batches_per_epoch = self.size // effective_batch
        epoch, offset = divmod(self.start_step, batches_per_epoch)
        remaining = self.stop_step - self.start_step
        while remaining > 0:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            indices = torch.randperm(self.size, generator=generator)
            for batch_index in range(offset, min(batches_per_epoch, offset + remaining)):
                begin = batch_index * effective_batch
                macro = indices[begin : begin + effective_batch].tolist()
                for micro in range(self.accumulate):
                    yield macro[micro * self.batch_size : (micro + 1) * self.batch_size]
                remaining -= 1
            epoch += 1
            offset = 0

    def __len__(self):
        return (self.stop_step - self.start_step) * self.accumulate


def load_base(base, backbone, image_shapes, horizon, image_size=None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    config = PreTrainedConfig.from_pretrained(str(base), local_files_only=True)
    if config.type != "smolvla":
        raise ValueError(f"Expected SmolVLA base weights, found {config.type}")
    config.device = "cpu"
    config.push_to_hub = False
    config.vlm_model_name = str(backbone)
    # The checkpoint contains the VLM tensors. Construct its architecture from local config.
    config.load_vlm_weights = False
    config.train_expert_only = True
    config.freeze_vision_encoder = True
    config.train_state_proj = True
    config.chunk_size = horizon
    config.n_action_steps = horizon
    config.empty_cameras = 0
    config.input_features = {
        key: PolicyFeature(FeatureType.VISUAL, image_shapes[camera])
        for key, camera in zip(IMAGE_KEYS, CAMERAS, strict=True)
    }
    config.input_features[STATE_KEY] = PolicyFeature(FeatureType.STATE, (STATE_DIM,))
    config.output_features = {ACTION_KEY: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))}
    if image_size is not None:
        config.resize_imgs_with_padding = (image_size, image_size)
    return SmolVLAPolicy.from_pretrained(str(base), config=config, local_files_only=True, strict=True)


def prepare_batch(raw, normalization, tokens, device, tail_mode="zero"):
    batch = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
    for key in IMAGE_KEYS:
        batch[key] = batch[key].float().mul_(1 / 255)
    batch[STATE_KEY] = (batch[STATE_KEY] - normalization["state_mean"]) / normalization["state_std"]
    actions = (batch[ACTION_KEY] - normalization["action_mean"]) / normalization["action_std"]
    if tail_mode == "clamp":
        batch[ACTION_KEY] = actions
    elif tail_mode in ("zero", "mask"):
        batch[ACTION_KEY] = actions.masked_fill(~batch["action_valid"].unsqueeze(-1), 0)
    else:
        raise ValueError(f"Unknown tail_mode {tail_mode!r}")
    size = batch[STATE_KEY].shape[0]
    batch[TOKEN_KEY] = tokens["input_ids"].expand(size, -1)
    batch[TOKEN_MASK_KEY] = tokens["attention_mask"].expand(size, -1).bool()
    return batch


def flow_loss(
    policy,
    batch,
    *,
    time_sampling="independent",
    stage_loss_reduction="mean",
    channel_reweight=False,
    cache_noise_std=0.0,
    cache_dropout=0.0,
    cache_mask_padded=False,
    training=True,
):
    images, image_masks = policy.prepare_images(batch)
    if isinstance(policy, HAFSmolVLAPolicy):
        return policy.model.compute_haf_loss(
            images,
            image_masks,
            batch[TOKEN_KEY],
            batch[TOKEN_MASK_KEY],
            policy.prepare_state(batch),
            policy.prepare_action(batch),
            batch["action_valid"],
            time_sampling=time_sampling,
            stage_loss_reduction=stage_loss_reduction,
            channel_reweight=channel_reweight,
            cache_noise_std=cache_noise_std,
            cache_dropout=cache_dropout,
            cache_mask_padded=cache_mask_padded,
            training=training,
        )
    # Upstream provides the unreduced flow-matching error. Reduce over observed
    # timesteps and physical action channels, keeping base-size projection weights.
    element_loss = policy.model(
        images,
        image_masks,
        batch[TOKEN_KEY],
        batch[TOKEN_MASK_KEY],
        policy.prepare_state(batch),
        policy.prepare_action(batch),
    )
    valid = batch["action_valid"]
    return (element_loss[..., :ACTION_DIM] * valid.unsqueeze(-1)).sum(), valid.sum() * ACTION_DIM, {}


def tokenize(policy, prompt, device):
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    return tokenizer(
        prompt if prompt.endswith("\n") else prompt + "\n",
        padding=policy.config.pad_language_to,
        padding_side="right",
        max_length=policy.config.tokenizer_max_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)


def validation_batches(dataset, batch_size, max_batches):
    if max_batches == 0 or max_batches * batch_size >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        count = max_batches * batch_size
        boundaries = np.linspace(0, len(dataset), count + 1, dtype=np.int64)
        indices = ((boundaries[:-1] + boundaries[1:]) // 2).tolist()
    return [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]


@torch.no_grad()
def validate(
    policy,
    loader,
    normalization,
    tokens,
    device,
    amp,
    seed,
    *,
    tail_mode="zero",
    time_sampling="independent",
    stage_loss_reduction="mean",
    channel_reweight=False,
    cache_mask_padded=False,
    rollout_batches=2,
):
    policy.eval()
    total = torch.zeros(2, device=device)
    is_haf = isinstance(policy, HAFSmolVLAPolicy)
    diag_sums = {}
    diag_weight = 0.0
    rollout_num = 0.0
    rollout_den = 0.0
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        for batch_idx, raw in enumerate(loader):
            batch = prepare_batch(raw, normalization, tokens, device, tail_mode=tail_mode)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                numerator, denominator, diag = flow_loss(
                    policy,
                    batch,
                    time_sampling=time_sampling,
                    stage_loss_reduction=stage_loss_reduction,
                    channel_reweight=channel_reweight,
                    cache_mask_padded=cache_mask_padded,
                    training=False,
                )
            total += torch.stack((numerator, denominator))
            if diag:
                w = float(batch["action_valid"].sum().item())
                diag_weight += w
                for k, v in diag.items():
                    diag_sums[k] = diag_sums.get(k, 0.0) + v * w
            if is_haf and batch_idx < rollout_batches:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    pred = policy.predict_action_chunk(batch)
                valid_3d = batch["action_valid"].unsqueeze(-1).float()
                rollout_num += (((pred.float() - batch[ACTION_KEY].float()) ** 2) * valid_3d).sum().item()
                rollout_den += float(batch["action_valid"].sum().item()) * ACTION_DIM
    policy.train()
    metrics = {"loss": (total[0] / total[1]).item()}
    if diag_weight > 0:
        for k, v in diag_sums.items():
            metrics[k] = v / diag_weight
    if rollout_den > 0:
        metrics["rollout_mse"] = rollout_num / rollout_den
    return metrics


class CudaProcessMemory:
    def __init__(self, device):
        self.device = device
        self.peak_mib = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self.stop.is_set():
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=3,
                )
            except (OSError, subprocess.SubprocessError):
                return
            for row in result.stdout.splitlines():
                pid, _, mib = row.partition(",")
                if pid.strip() == str(os.getpid()) and mib.strip().isdigit():
                    self.peak_mib = max(int(mib), self.peak_mib or 0)
            self.stop.wait(0.2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def log_event(output, **event):
    text = json.dumps(event, allow_nan=False, sort_keys=True)
    print(text, flush=True)
    with (output / "metrics.jsonl").open("a") as stream:
        stream.write(text + "\n")


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(output, policy, optimizer, step, run, keep, best_val, elapsed_opt_seconds=0.0):
    from safetensors.torch import save_file

    folder = output / f"step-{step:08d}"
    staging = output / f".step-{step:08d}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        policy.config.save_pretrained(staging)
        weights = {name: p.detach().cpu().contiguous() for name, p in policy.named_parameters() if p.requires_grad}
        weights_path = staging / "trainable.safetensors"
        save_file(weights, str(weights_path))
        trainable_sha256 = sha256_file(weights_path)
        training_state = {
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        # Stream compressed state into the staging directory without an intermediate
        # uncompressed file. The prior checkpoint remains usable until publication.
        with gzip.open(staging / "training.pt.gz", "wb", compresslevel=1) as stream:
            torch.save(training_state, stream)
        atomic_json(
            staging / "run.json",
            {
                **run,
                "step": step,
                "best_val": best_val,
                "trainable_sha256": trainable_sha256,
                "elapsed_opt_seconds": float(elapsed_opt_seconds),
            },
        )
        if not folder.exists():
            staging.rename(folder)
        atomic_json(output / "latest.json", {"checkpoint": folder.name, "step": step})
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    checkpoints = sorted(output.glob("step-[0-9]*"))
    for old in checkpoints[:-keep]:
        shutil.rmtree(old)
    return folder


def save_milestone_weights(output, policy, step, run, best_val, elapsed_opt_seconds=0.0, reason="milestone"):
    """Save an unpruned inference-only milestone snapshot (~0.20 GiB, no optimizer state)."""
    from safetensors.torch import save_file

    milestones_dir = output / "milestones"
    milestones_dir.mkdir(exist_ok=True)
    folder = milestones_dir / f"step-{step:08d}"
    if folder.exists():
        return folder
    staging = milestones_dir / f".step-{step:08d}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        policy.config.save_pretrained(staging)
        weights = {name: p.detach().cpu().contiguous() for name, p in policy.named_parameters() if p.requires_grad}
        weights_path = staging / "trainable.safetensors"
        save_file(weights, str(weights_path))
        trainable_sha256 = sha256_file(weights_path)
        atomic_json(
            staging / "run.json",
            {
                **run,
                "step": step,
                "best_val": best_val,
                "trainable_sha256": trainable_sha256,
                "elapsed_opt_seconds": float(elapsed_opt_seconds),
                "milestone_reason": reason,
            },
        )
        staging.rename(folder)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return folder


def read_training_state(checkpoint):
    compressed = checkpoint / "training.pt.gz"
    if compressed.exists():
        # Materialize the gzip payload once in RAM so the PyTorch ZIP reader can seek.
        with gzip.open(compressed, "rb") as stream:
            payload = io.BytesIO(stream.read())
        return torch.load(payload, map_location="cpu", weights_only=True)
    return torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)


def read_checkpoint_weights(policy, checkpoint):
    from safetensors.torch import load_file

    weights = load_file(str(checkpoint / "trainable.safetensors"))
    trainable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    if weights.keys() != trainable.keys():
        raise ValueError("Checkpoint has different trainable parameter names from base policy")
    with torch.no_grad():
        for name, target in trainable.items():
            if weights[name].shape != target.shape:
                raise ValueError(f"Checkpoint parameter shape differs for {name}")
            target.copy_(weights[name])


def load_checkpoint_policy(checkpoint, device, base=None, backbone=None, num_steps=None):
    """Restore an inference-ready policy and the run metadata used to preprocess it."""
    checkpoint = Path(checkpoint)
    run = json.loads((checkpoint / "run.json").read_text())
    device = torch.device(device)
    arch = run.get("arch", "single")
    local_assets = Path(__file__).resolve().parent / "assets"
    resolved_base = base or (run["base"] if Path(run["base"]).exists() else local_assets / "smolvla_base")
    resolved_backbone = backbone or (
        run["backbone"] if Path(run["backbone"]).exists() else local_assets / "smolvlm_processor"
    )
    policy = load_base(
        resolved_base,
        resolved_backbone,
        run["image_shapes"],
        run["horizon"],
        run["image_size"],
    )
    if arch != "single":
        haf_meta = run.get("haf", {})
        policy = HAFSmolVLAPolicy.from_smolvla_policy(
            policy,
            arch=arch,
            init_seed=run.get("seed", 17),
            cross_stage_attn=haf_meta.get("cross_stage_attn", "full"),
            stage_heads=bool(haf_meta.get("stage_heads", False)),
        )
    read_checkpoint_weights(policy, checkpoint)
    if num_steps is not None:
        policy.config.num_steps = int(num_steps)
    policy.to(device).eval()
    policy.config.device = str(device)
    return policy, run


@torch.no_grad()
def predict_action_chunk(policy, run, state, rgb, *, noise=None, return_stages=False):
    """Predict absolute clean command chunks from B×18 state and uint8 B×H×W×3 RGB."""
    device = next(policy.parameters()).device
    norm = Normalization(**run["normalization"]).tensors(device)
    state = torch.as_tensor(state, dtype=torch.float32, device=device)
    tokens = tokenize(policy, run["prompt"], device)
    batch = {
        STATE_KEY: (state - norm["state_mean"]) / norm["state_std"],
        TOKEN_KEY: tokens["input_ids"].expand(len(state), -1),
        TOKEN_MASK_KEY: tokens["attention_mask"].expand(len(state), -1).bool(),
    }
    for camera, key in zip(CAMERAS, IMAGE_KEYS, strict=True):
        image = torch.as_tensor(rgb[camera], device=device)
        if image.dtype != torch.uint8 or image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(f"{camera} must be uint8 B×H×W×3 RGB")
        batch[key] = image.permute(0, 3, 1, 2).float().mul_(1 / 255)
    amp = run["precision"] == "bf16" and device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        if return_stages and isinstance(policy, HAFSmolVLAPolicy):
            actions, stage_outputs = policy.predict_action_chunk_with_stages(batch, noise=noise)
            unnorm_final = actions.float() * norm["action_std"] + norm["action_mean"]
            unnorm_stages = [s.float() * norm["action_std"] + norm["action_mean"] for s in stage_outputs]
            return unnorm_final, unnorm_stages
        actions = policy.predict_action_chunk(batch, noise=noise)
    unnorm = actions.float() * norm["action_std"] + norm["action_mean"]
    if return_stages:
        return unnorm, None
    return unnorm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "base", "backbone", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--image-size", type=int, help="Square model input in pixels. Default uses the base config.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=24, help="Use 0 for all held-out frames.")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--save-first", type=int, default=25)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="single")
    parser.add_argument("--stage-loss-reduction", choices=STAGE_LOSS_REDUCTION_CHOICES, default="mean")
    parser.add_argument("--time-sampling", choices=TIME_SAMPLING_CHOICES, default="independent")
    parser.add_argument("--tail-mode", choices=("auto", "clamp", "zero", "mask"), default="auto")
    parser.add_argument("--channel-reweight", action="store_true")
    parser.add_argument("--cache-noise-std", type=float, default=0.0)
    parser.add_argument("--cache-dropout", type=float, default=0.0)
    parser.add_argument("--cross-stage-attn", choices=CROSS_STAGE_ATTN_CHOICES, default="full")
    parser.add_argument("--stage-heads", action="store_true")
    parser.add_argument("--milestones", type=int, nargs="*", default=[])
    parser.add_argument("--milestone-seconds", type=float, default=None)
    args = parser.parse_args()
    if min(args.accumulate, args.batch_size, args.horizon, args.steps, args.log_every, args.eval_every, args.save_every, args.keep) < 1:
        parser.error("batch size, horizon, steps, event intervals, and keep must be positive")
    if min(args.workers, args.eval_batches, args.profile_steps, args.profile_warmup, args.warmup_steps, args.save_first) < 0:
        parser.error("workers, eval batches, profile steps, and warmup counts must be nonnegative")
    if args.lr <= 0 or (args.image_size is not None and args.image_size < 1):
        parser.error("learning rate and optional image size must be positive")
    if args.cache_noise_std < 0 or not (0.0 <= args.cache_dropout < 1.0):
        parser.error("cache-noise-std must be >= 0 and cache-dropout in [0, 1)")
    if args.milestone_seconds is not None and args.milestone_seconds <= 0:
        parser.error("milestone-seconds must be positive")
    if args.profile_steps and (args.profile_warmup < 1 or args.resume):
        parser.error("profiling requires one or more warmup updates and a fresh output directory")
    return args


def main():
    args = parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another trainer owns {args.output}") from exc
        train_main(args)


def train_main(args):
    from importlib.metadata import version

    args.dataset = args.dataset.resolve(strict=True)
    args.base = args.base.resolve(strict=True)
    args.backbone = args.backbone.resolve(strict=True)
    manifest_file = (args.manifest or args.dataset.with_name("manifest.json")).resolve(strict=True)
    manifest_bytes = manifest_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    train_ids = manifest["train_episode_ids"]
    val_ids = manifest["val_episode_ids"]
    if set(train_ids) & set(val_ids) or len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("Train and validation episode IDs must be disjoint and unique")
    train = ShutterDataset(args.dataset, train_ids, args.horizon)
    val = ShutterDataset(args.dataset, val_ids, args.horizon)
    if train.image_shapes != val.image_shapes:
        raise ValueError("Train and held-out image shapes differ")
    if len(train) < args.batch_size * args.accumulate:
        raise ValueError("Effective batch size exceeds train split")
    tail_mode = ("zero" if args.arch == "single" else "clamp") if args.tail_mode == "auto" else args.tail_mode
    cache_mask_padded = tail_mode == "mask"
    prompt = manifest["task_prompt"]
    normalization = training_normalization(args.dataset, train_ids)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
    if args.profile_steps and device.type != "cuda":
        raise ValueError("GPU profiling requires a CUDA device")
    amp = args.precision == "bf16"
    if amp and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected CUDA device does not support BF16")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    run = {
        "lerobot": version("lerobot"),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "dataset": str(args.dataset),
        "manifest": str(manifest_file),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "train_episode_ids": train_ids,
        "val_episode_ids": val_ids,
        "normalization": vars(normalization),
        "base": str(args.base),
        "backbone": str(args.backbone),
        "image_shapes": {key: list(value) for key, value in train.image_shapes.items()},
        "horizon": args.horizon,
        "image_size": args.image_size,
        "prompt": prompt,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accumulate": args.accumulate,
        "steps": args.steps,
        "precision": args.precision,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
    }
    if args.arch != "single" or tail_mode != "zero":
        run["arch"] = args.arch
        run["haf"] = metadata_for_arch(
            args.arch,
            num_steps=10,
            stage_loss_reduction=args.stage_loss_reduction,
            time_sampling=args.time_sampling,
            tail_mode=tail_mode,
            channel_reweight=args.channel_reweight,
            cache_noise_std=args.cache_noise_std,
            cache_dropout=args.cache_dropout,
            cross_stage_attn=args.cross_stage_attn,
            stage_heads=args.stage_heads,
        )
    latest = args.output / "latest.json"
    start = 0
    best_val = None
    elapsed_opt_seconds = 0.0
    if args.resume:
        checkpoint = args.output / json.loads(latest.read_text())["checkpoint"]
        saved = json.loads((checkpoint / "run.json").read_text())
        start = saved.pop("step")
        best_val = saved.pop("best_val")
        saved.pop("trainable_sha256", None)
        elapsed_opt_seconds = float(saved.pop("elapsed_opt_seconds", 0.0))
        if saved != run:
            raise ValueError("Resume requires the saved data, model, and optimization configuration")
    elif (args.output / "run.json").exists():
        raise ValueError(f"{args.output} already contains a run. Use --resume or a new output directory.")
    if start >= args.steps:
        print(f"Run already reached {start} updates", flush=True)
        return

    policy = load_base(args.base, args.backbone, train.image_shapes, args.horizon, args.image_size)
    if args.arch != "single":
        policy = HAFSmolVLAPolicy.from_smolvla_policy(
            policy,
            arch=args.arch,
            init_seed=args.seed,
            cross_stage_attn=args.cross_stage_attn,
            stage_heads=args.stage_heads,
        )
    if args.resume:
        read_checkpoint_weights(policy, checkpoint)
    policy.to(device).train()
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.lr,
        betas=policy.config.optimizer_betas,
        eps=policy.config.optimizer_eps,
        weight_decay=policy.config.optimizer_weight_decay,
        fused=(device.type == "cuda" and getattr(torch.version, "hip", None) is None),
    )
    statistics = normalization.tensors(device)
    tokens = tokenize(policy, prompt, device)
    atomic_json(args.output / "run.json", run)
    policy.config.save_pretrained(args.output)
    log_event(
        args.output,
        event="start",
        arch=args.arch,
        tail_mode=tail_mode,
        profile=bool(args.profile_steps),
        resumed_from=start,
        train_frames=len(train),
        val_frames=len(val),
        trainable_params=sum(p.numel() for p in trainable),
        total_params=sum(p.numel() for p in policy.parameters()),
        resolved_image_shape=policy.config.resize_imgs_with_padding,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        batch_size=args.batch_size,
        effective_batch_size=args.batch_size * args.accumulate,
        horizon=args.horizon,
        precision=args.precision,
    )

    stop = args.profile_warmup + args.profile_steps if args.profile_steps else args.steps
    batches = TrainingBatches(
        len(train), args.batch_size, args.seed, start, stop, accumulate=args.accumulate
    )
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.workers:
        loader_options["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(
        train, batch_sampler=batches, generator=torch.Generator().manual_seed(args.seed), **loader_options
    )
    val_loader = DataLoader(
        val,
        batch_sampler=validation_batches(val, args.batch_size, args.eval_batches),
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    train_iter = iter(train_loader)
    if args.resume:
        saved_state = read_training_state(checkpoint)
        optimizer.load_state_dict(saved_state["optimizer"])
        torch.set_rng_state(saved_state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved_state["cuda_rng"], device)

    def update(step):
        if step <= args.warmup_steps:
            lr = args.lr * step / args.warmup_steps
        else:
            progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr = args.lr * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * min(progress, 1))))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        raw_batches = [next(train_iter) for _ in range(args.accumulate)]
        denominator = ACTION_DIM * sum(int(raw["action_valid"].sum()) for raw in raw_batches)
        loss_total = torch.zeros((), device=device)
        diag_acc = {}
        diag_den = 0.0
        for raw in raw_batches:
            batch = prepare_batch(raw, statistics, tokens, device, tail_mode=tail_mode)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                numerator, _, diag = flow_loss(
                    policy,
                    batch,
                    time_sampling=args.time_sampling,
                    stage_loss_reduction=args.stage_loss_reduction,
                    channel_reweight=args.channel_reweight,
                    cache_noise_std=args.cache_noise_std,
                    cache_dropout=args.cache_dropout,
                    cache_mask_padded=cache_mask_padded,
                    training=True,
                )
                loss = numerator / denominator
            loss.backward()
            loss_total += loss.detach()
            if diag:
                w = float(raw["action_valid"].sum().item())
                diag_den += w
                for k, v in diag.items():
                    diag_acc[k] = diag_acc.get(k, 0.0) + v * w
        grad = torch.nn.utils.clip_grad_norm_(trainable, policy.config.optimizer_grad_clip_norm)
        optimizer.step()
        if diag_den > 0:
            diag_acc = {k: v / diag_den for k, v in diag_acc.items()}
        return loss_total, grad.detach(), lr, diag_acc

    if args.profile_steps:
        for step in range(1, args.profile_warmup + 1):
            loss, grad, _, _ = update(step)
            log_event(args.output, event="profile_warmup", step=step, loss=loss.item(), grad_norm=grad.item())
        with CudaProcessMemory(device) as memory:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for step in range(args.profile_warmup + 1, stop + 1):
                loss, grad, _, _ = update(step)
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
        metrics = {
            "event": "profile",
            "arch": args.arch,
            "updates": args.profile_steps,
            "warmup_updates": args.profile_warmup,
            "batch_size": args.batch_size,
            "effective_batch_size": args.batch_size * args.accumulate,
            "horizon": args.horizon,
            "precision": args.precision,
            "image_shape": policy.config.resize_imgs_with_padding,
            "elapsed_seconds": seconds,
            "steps_per_second": args.profile_steps / seconds,
            "samples_per_second": args.profile_steps * args.batch_size * args.accumulate / seconds,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            "peak_process_sample_mib": memory.peak_mib,
            "device_total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
            "loss": loss.item(),
            "grad_norm": grad.item(),
        }
        log_event(args.output, **metrics)
        atomic_json(args.output / "profile.json", metrics)
        return

    milestone_steps = set(args.milestones)
    budget_milestone_saved = any(
        (p / "run.json").is_file() and json.loads((p / "run.json").read_text()).get("milestone_reason") == "budget_matched"
        for p in (args.output / "milestones").glob("step-[0-9]*")
    ) if (args.output / "milestones").is_dir() else False

    started = time.perf_counter()
    last_logged = start
    for step in range(start + 1, stop + 1):
        step_t0 = time.perf_counter()
        loss, grad, lr, diag = update(step)
        elapsed_opt_seconds += time.perf_counter() - step_t0
        if step == start + 1 or step % args.log_every == 0 or step == stop:
            loss_value, grad_value = loss.item(), grad.item()
            if not math.isfinite(loss_value) or not math.isfinite(grad_value):
                raise FloatingPointError(f"Nonfinite update at step {step}")
            current = time.perf_counter()
            log_event(
                args.output,
                event="train",
                step=step,
                loss=loss_value,
                grad_norm=grad_value,
                lr=lr,
                steps_per_second=(step - last_logged) / (current - started),
                elapsed_opt_seconds=elapsed_opt_seconds,
                **diag,
            )
            started = current
            last_logged = step
        if step % args.eval_every == 0 or step == stop:
            val_metrics = validate(
                policy,
                val_loader,
                statistics,
                tokens,
                device,
                amp,
                args.seed + 1,
                tail_mode=tail_mode,
                time_sampling=args.time_sampling,
                stage_loss_reduction=args.stage_loss_reduction,
                channel_reweight=args.channel_reweight,
                cache_mask_padded=cache_mask_padded,
            )
            score = val_metrics["loss"]
            best_val = score if best_val is None else min(best_val, score)
            extra_val = {k: v for k, v in val_metrics.items() if k != "loss"}
            log_event(
                args.output,
                event="validation",
                step=step,
                loss=score,
                best_loss=best_val,
                batches=len(val_loader),
                **extra_val,
            )
        if step == args.save_first or step % args.save_every == 0 or step == stop:
            saved_path = save_checkpoint(
                args.output, policy, optimizer, step, run, args.keep, best_val, elapsed_opt_seconds
            )
            log_event(args.output, event="checkpoint", step=step, path=str(saved_path))
        if step in milestone_steps:
            ms_path = save_milestone_weights(
                args.output, policy, step, run, best_val, elapsed_opt_seconds, reason="scheduled"
            )
            log_event(args.output, event="milestone", step=step, path=str(ms_path), reason="scheduled")
        if args.milestone_seconds is not None and not budget_milestone_saved and elapsed_opt_seconds >= args.milestone_seconds:
            ms_path = save_milestone_weights(
                args.output, policy, step, run, best_val, elapsed_opt_seconds, reason="budget_matched"
            )
            budget_milestone_saved = True
            log_event(args.output, event="milestone", step=step, path=str(ms_path), reason="budget_matched")


if __name__ == "__main__":
    main()
