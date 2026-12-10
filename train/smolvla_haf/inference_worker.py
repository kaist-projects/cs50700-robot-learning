"""Serve a single-stage or HAF-SmolVLA checkpoint to the simulator's Python environment."""

from __future__ import annotations

import argparse
from multiprocessing.connection import Listener
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

AUTHKEY = b"shutter-eval-v1"
DEFAULT_TRAINER = Path("/home/ubuntu/cs577/smolvla-camera")


def serve_rollout(connection, policy, run, trainer, haf_mod, checkpoint, trainable_sha256):
    # Sample in float32 on CPU: rng_s3 preserves the exact baseline noise stream across variants.
    rng_s1 = torch.Generator(device="cpu")
    rng_s2 = torch.Generator(device="cpu")
    rng_s3 = torch.Generator(device="cpu")
    noise_shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    device = next(policy.parameters()).device
    arch = run.get("arch", "single")
    num_steps = int(policy.config.num_steps)
    step = int(run.get("step", 0))
    variant = f"{arch}-steps{num_steps}-step{step}"
    if arch == "single":
        total_nfe = num_steps
    else:
        total_nfe = 3 * num_steps + (2 if haf_mod.use_stage_cache_for_arch(arch) else 0)
    ready = False
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        try:
            command = request["cmd"]
            if command == "reset":
                seed = int(request["seed"])
                rng_s1.manual_seed((seed + 1_000_003) % (2**32))
                rng_s2.manual_seed((seed + 2_000_003) % (2**32))
                rng_s3.manual_seed(seed)
                policy.reset()
                ready = True
                response = {
                    "ok": True,
                    "horizon": run["horizon"],
                    "checkpoint": str(checkpoint),
                    "arch": arch,
                    "variant": variant,
                    "step": step,
                    "trainable_sha256": trainable_sha256,
                    "num_steps": num_steps,
                    "total_nfe": total_nfe,
                }
            elif command == "act":
                if not ready:
                    raise RuntimeError("Send reset with an episode seed before requesting actions")
                state, rgb = request["state"], request["rgb"]
                if state.shape != (1, trainer.STATE_DIM) or not np.isfinite(state).all():
                    raise ValueError(f"Expected one finite, {trainer.STATE_DIM}-element robot state")
                for camera in trainer.CAMERAS:
                    channels, height, width = run["image_shapes"][camera]
                    if rgb[camera].shape != (1, height, width, channels):
                        raise ValueError(f"Unexpected image dimensions for {camera}: {rgb[camera].shape}")
                noise_s3 = torch.randn(noise_shape, generator=rng_s3, dtype=torch.float32)
                if arch == "single":
                    noise = noise_s3.to(device)
                else:
                    noise_s1 = torch.randn(noise_shape, generator=rng_s1, dtype=torch.float32)
                    noise_s2 = torch.randn(noise_shape, generator=rng_s2, dtype=torch.float32)
                    noise = torch.stack((noise_s1, noise_s2, noise_s3), dim=0).to(device)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if arch == "single":
                    chunk = trainer.predict_action_chunk(policy, run, state, rgb, noise=noise)
                    stage_revision = None
                else:
                    chunk, stage_outputs = trainer.predict_action_chunk(
                        policy, run, state, rgb, noise=noise, return_stages=True
                    )
                    stage_revision = haf_mod.compute_stage_revisions(stage_outputs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                worker_inference_seconds = time.perf_counter() - t0

                chunk = chunk[0].cpu().numpy()
                if chunk.shape != (run["horizon"], trainer.ACTION_DIM) or not np.isfinite(chunk).all():
                    raise ValueError("Checkpoint produced an invalid action chunk")
                response = {
                    "ok": True,
                    "chunk": chunk,
                    "worker_inference_seconds": float(worker_inference_seconds),
                    "stage_revision": stage_revision,
                }
            else:
                raise ValueError(f"Unknown command {command!r}")
        except Exception as error:
            traceback.print_exc()
            response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        try:
            connection.send(response)
        except (BrokenPipeError, ConnectionResetError):
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trainer", type=Path, default=DEFAULT_TRAINER)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--num-steps", type=int, default=None)
    args = parser.parse_args()
    if args.num_steps is not None and args.num_steps < 1:
        parser.error("--num-steps must be positive")

    sys.path.insert(0, str(args.trainer.resolve()))
    import haf_smolvla as haf_mod
    import train_smolvla as trainer

    checkpoint = args.checkpoint.resolve()
    trainable_sha256 = trainer.sha256_file(checkpoint / "trainable.safetensors")
    policy, run = trainer.load_checkpoint_policy(
        checkpoint, args.device, args.base, args.backbone, num_steps=args.num_steps
    )
    socket_path = args.socket.resolve()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        socket_path.unlink()
    os.umask(0o077)
    with Listener(str(socket_path), family="AF_UNIX", authkey=AUTHKEY) as listener:
        print(
            f"Ready on {socket_path} for {checkpoint} "
            f"(arch={run.get('arch', 'single')}, num_steps={policy.config.num_steps})",
            flush=True,
        )
        while True:
            with listener.accept() as connection:
                serve_rollout(connection, policy, run, trainer, haf_mod, checkpoint, trainable_sha256)


if __name__ == "__main__":
    main()
