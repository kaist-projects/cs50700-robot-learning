"""Wait for the verified dataset, profile real GPU updates, and run SmolVLA training."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
TRAINER = PROJECT / "train_smolvla.py"
DATASET = PROJECT / "dataset.hdf5"
MANIFEST = PROJECT / "manifest.json"
BASE = PROJECT / "assets/smolvla_base"
BACKBONE = PROJECT / "assets/smolvlm_processor"


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def wait_for_release():
    last_report = 0
    while not all(path.is_file() for path in (
        DATASET, MANIFEST, BASE / "model.safetensors", BACKBONE / "tokenizer.json"
    )):
        if time.monotonic() - last_report >= 60:
            print("Waiting for the verified dataset manifest and local model assets", flush=True)
            last_report = time.monotonic()
        time.sleep(10)
    release = json.loads(MANIFEST.read_text())
    if release.get("validation", {}).get("status") != "complete":
        raise ValueError(f"{MANIFEST} does not record completed dataset validation")


def process(cmd, log):
    print(f"Logging to {log}", flush=True)
    with log.open("a", buffering=1) as output:
        output.write(json.dumps({"command": cmd}) + "\n")
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT).returncode


def accelerator_peak(result):
    process_gib = (result["peak_process_sample_mib"] or 0) / 1024
    return max(result["peak_reserved_gib"], process_gib)


def draft_command(args):
    cmd = [
        sys.executable, str(TRAINER),
        "--dataset", str(DATASET), "--manifest", str(MANIFEST),
        "--base", str(BASE), "--backbone", str(BACKBONE),
        "--horizon", str(args.horizon), "--workers", str(args.workers),
        "--device", args.device,
    ]
    if args.image_size is not None:
        cmd.extend(["--image-size", str(args.image_size)])
    return cmd


def run_pilot(args, command, batch):
    output = args.output / f"pilot-bs{batch}"
    output.mkdir(exist_ok=True)
    results = output / "profile.json"
    if not results.is_file():
        cmd = command + [
            "--output", str(output), "--batch-size", str(batch),
            "--profile-warmup", str(args.profile_warmup), "--profile-steps", str(args.profile_steps),
        ]
        rc = process(cmd, output / "console.log")
        if rc:
            message = (output / "console.log").read_text(errors="replace")
            if "CUDA out of memory" in message or "torch.OutOfMemoryError" in message:
                print(f"Batch {batch} exhausted GPU memory", flush=True)
                return None
            raise RuntimeError(f"Batch {batch} profile exited with code {rc}. See {output / 'console.log'}")
    result = json.loads(results.read_text())
    if (
        result["horizon"] != args.horizon
        or result["batch_size"] != batch
        or result["updates"] != args.profile_steps
        or result["warmup_updates"] != args.profile_warmup
        or (args.image_size is not None and result["image_shape"] != [args.image_size] * 2)
    ):
        raise ValueError(f"{results} measures a different profile configuration")
    result["headroom_gib"] = result["device_total_gib"] - accelerator_peak(result)
    print(
        f"Batch {batch}: {result['samples_per_second']:.2f} samples/s, "
        f"{accelerator_peak(result):.2f} GiB peak, {result['headroom_gib']:.2f} GiB headroom",
        flush=True,
    )
    return result


def select(args, command):
    results = [run_pilot(args, command, 4), run_pilot(args, command, 8)]
    if all(result is not None for result in results):
        smaller, larger = results
        growth = max(0.0, accelerator_peak(larger) - accelerator_peak(smaller))
        predicted_peak = accelerator_peak(larger) + 2 * growth
        if larger["device_total_gib"] - predicted_peak >= args.headroom_gib:
            results.append(run_pilot(args, command, 16))
        else:
            print(f"Batch 16 estimated peak {predicted_peak:.2f} GiB; skip profile to preserve headroom", flush=True)
    measured = [result for result in results if result is not None]
    eligible = [result for result in measured if result["headroom_gib"] >= args.headroom_gib]
    if not eligible:
        raise RuntimeError(f"No profiled batch maintained {args.headroom_gib:.2f} GiB GPU headroom")
    selected = max(eligible, key=lambda result: result["samples_per_second"])
    batch_size = selected["batch_size"]
    accumulation = 16 // batch_size
    seconds_per_update = 16 / selected["samples_per_second"]
    steps = 10_000 if 10_000 * seconds_per_update <= 24 * 3600 else 5_000
    train_output = args.output / "train"
    train_command = command + [
        "--output", str(train_output),
        "--batch-size", str(batch_size), "--accumulate", str(accumulation),
        "--steps", str(steps), "--save-first", "25", "--keep", "1",
        "--save-every", "500", "--eval-every", "500",
    ]
    return {
        "profiles": measured,
        "selected_batch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_batch_size": 16,
        "optimizer_steps": steps,
        "estimated_optimizer_hours": steps * seconds_per_update / 3600,
        "command": train_command,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / "shutter")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--profile-steps", type=int, default=16)
    parser.add_argument("--headroom-gib", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.headroom_gib) or args.headroom_gib < 0:
        parser.error("--headroom-gib must be finite and nonnegative")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_release()
        selection_path = args.output / "selection.json"
        if args.resume:
            selection = json.loads(selection_path.read_text())
            cmd = selection["command"] + ["--resume"]
        else:
            selection = select(args, draft_command(args))
            write_json(selection_path, selection)
            cmd = selection["command"]
        print(
            f"Launching {selection['optimizer_steps']} optimizer updates, microbatch "
            f"{selection['selected_batch_size']} × {selection['gradient_accumulation']}, "
            f"estimated optimizer time {selection['estimated_optimizer_hours']:.2f} hours",
            flush=True,
        )
        log = args.output / "train" / "console.log"
        log.parent.mkdir(exist_ok=True)
        raise SystemExit(process(cmd, log))


if __name__ == "__main__":
    main()
