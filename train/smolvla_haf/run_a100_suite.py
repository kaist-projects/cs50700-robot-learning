#!/usr/bin/env python3
"""Resumable end-to-end A100 experiment orchestrator for HAF-SmolVLA vs SmolVLA."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parent
PYTHON = PROJECT / ".venv/bin/python"
ISAAC_RUN = Path("/home/robot/cs577/environment/isaacsim-run.sh")
DATASET = PROJECT / "dataset.hdf5"
MANIFEST = PROJECT / "manifest.json"
BASE = PROJECT / "assets/smolvla_base"
BACKBONE = PROJECT / "assets/smolvlm_processor"
RUNS = PROJECT / "runs_a100"

DEV_SEEDS = list(range(251201, 251221))
TEST_SEEDS = list(range(252001, 252081))
TEST40_SEEDS = list(range(252001, 252041))
EVAL_MAX_AIM_DEG = 5.0
EVAL_MAX_ROLL_DEG = 15.0


def _kill_proc_group(proc: subprocess.Popen | None, grace: float = 8.0) -> None:
    """Terminate a child process group cleanly, escalating to SIGKILL if needed."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def slice_jsonl_seeds(src: Path, seeds: list[int], dst: Path) -> Path:
    """Extract matched-seed rows from src into dst in exact seed order."""
    seed_set = set(seeds)
    by_seed = {}
    for line in src.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        s = int(row["seed"])
        if s in seed_set:
            by_seed[s] = line
    kept_seeds = [s for s in seeds if s in by_seed]
    assert kept_seeds == seeds, f"Missing seeds in {src}: {set(seeds) - set(kept_seeds)}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text("\n".join(by_seed[s] for s in seeds) + "\n")
    tmp.replace(dst)
    return dst


def log(msg: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_path = RUNS / "suite.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(line + "\n")


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_cmd(cmd: list[str], *, env_extra: dict[str, str] | None = None, log_file: Path | None = None):
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if env_extra:
        env.update(env_extra)
    log(f"RUN: {' '.join(cmd)}")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", buffering=1) as f:
            f.write(f"\n=== {' '.join(cmd)} ===\n")
            res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    else:
        res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def profile_arch(arch: str, batch_size: int) -> dict:
    out_dir = RUNS / "profiles" / f"{arch}-bs{batch_size}"
    prof_json = out_dir / "profile.json"
    if prof_json.is_file():
        return json.loads(prof_json.read_text())
    cmd = [
        str(PYTHON),
        str(PROJECT / "train_smolvla.py"),
        "--dataset", str(DATASET),
        "--manifest", str(MANIFEST),
        "--base", str(BASE),
        "--backbone", str(BACKBONE),
        "--arch", arch,
        "--batch-size", str(batch_size),
        "--accumulate", "1",
        "--horizon", "16",
        "--workers", "4",
        "--device", "cuda:0",
        "--profile-warmup", "5",
        "--profile-steps", "16",
        "--output", str(out_dir),
    ]
    run_cmd(cmd, log_file=out_dir / "console.log")
    return json.loads(prof_json.read_text())


def run_training(
    name: str,
    *,
    arch: str,
    seed: int,
    steps: int = 10_000,
    milestones: list[int] = (3500, 10000),
    milestone_seconds: float | None = None,
    extra_flags: list[str] = (),
) -> Path:
    train_dir = RUNS / name / "train"
    final_ms = train_dir / "milestones" / f"step-{steps:08d}"
    if (final_ms / "trainable.safetensors").is_file():
        log(f"SKIP training {name}: {final_ms} already exists")
        return final_ms
    cmd = [
        str(PYTHON),
        str(PROJECT / "train_smolvla.py"),
        "--dataset", str(DATASET),
        "--manifest", str(MANIFEST),
        "--base", str(BASE),
        "--backbone", str(BACKBONE),
        "--arch", arch,
        "--seed", str(seed),
        "--batch-size", "16",
        "--accumulate", "1",
        "--horizon", "16",
        "--workers", "4",
        "--device", "cuda:0",
        "--steps", str(steps),
        "--save-first", "25",
        "--save-every", "500",
        "--eval-every", "500",
        "--keep", "1",
        "--milestones", *[str(m) for m in milestones],
        "--output", str(train_dir),
        *extra_flags,
    ]
    if milestone_seconds is not None:
        cmd.extend(["--milestone-seconds", str(milestone_seconds)])
    if (train_dir / "latest.json").is_file():
        cmd.append("--resume")
    run_cmd(cmd, log_file=train_dir / "console.log")
    if not (final_ms / "trainable.safetensors").is_file():
        raise FileNotFoundError(f"Expected milestone missing after training: {final_ms}")
    return final_ms


def find_budget_milestone(run_name: str) -> Path:
    ms_root = RUNS / run_name / "train" / "milestones"
    for p in sorted(ms_root.glob("step-[0-9]*")):
        rj = p / "run.json"
        if rj.is_file() and json.loads(rj.read_text()).get("milestone_reason") == "budget_matched":
            return p
    raise FileNotFoundError(f"No budget_matched milestone found under {ms_root}")


def eval_shard(
    ckpt: Path,
    checkpoint_step: int,
    expected_arch: str,
    num_steps: int,
    seeds: list[int],
    out_jsonl: Path,
    sock_path: Path,
    worker_log: Path,
    sim_log: Path,
    shard_idx: int | None = None,
):
    if out_jsonl.is_file():
        lines = [l for l in out_jsonl.read_text().splitlines() if l.strip()]
        if len(lines) == len(seeds):
            log(f"SKIP eval shard {out_jsonl.name}: {len(lines)}/{len(seeds)} rows present")
            return
        out_jsonl.unlink()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    worker_log.parent.mkdir(parents=True, exist_ok=True)
    sim_log.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    worker_cmd = [
        str(PYTHON),
        "-u",
        str(PROJECT / "inference_worker.py"),
        "--socket", str(sock_path),
        "--checkpoint", str(ckpt),
        "--device", "cuda:0",
        "--num-steps", str(num_steps),
    ]
    sim_cmd = [
        str(ISAAC_RUN),
        str(PROJECT / "eval_sim.py"),
        "--checkpoint", str(checkpoint_step),
        "--expected-arch", expected_arch,
        "--expected-num-steps", str(num_steps),
        "--socket", str(sock_path),
        "--seeds", *[str(s) for s in seeds],
        "--output", str(out_jsonl),
    ]
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sim_env = env.copy()
    if shard_idx is not None:
        shard_root = Path(f"/tmp/isaac_shard_{shard_idx}")
        shard_setup = shard_root / "setup"
        shard_home = shard_root / "home"
        shard_home.mkdir(parents=True, exist_ok=True)
        base_setup = Path("/home/robot/cs577/environment/isaacsim-setup")
        if base_setup.is_dir() and not (shard_setup / "cache").exists():
            shutil.copytree(base_setup, shard_setup, dirs_exist_ok=True)
        else:
            shard_setup.mkdir(parents=True, exist_ok=True)
        for dotdir in (".nvidia-omniverse", ".nv"):
            src_dot = Path("/home/robot") / dotdir
            dst_dot = shard_home / dotdir
            if src_dot.is_dir() and not dst_dot.exists():
                shutil.copytree(src_dot, dst_dot, dirs_exist_ok=True)
        sim_env["ISAAC_SIM_SETUP"] = str(shard_setup)
        sim_env["ISAAC_SHARD_HOME"] = str(shard_home)

    sim_timeout = max(1200, 150 * len(seeds))
    log(f"START worker+eval ({expected_arch}, steps={num_steps}, n_seeds={len(seeds)}) -> {out_jsonl.name}")
    sproc = None
    with worker_log.open("w", buffering=1) as wf, sim_log.open("w", buffering=1) as sf:
        wproc = subprocess.Popen(
            worker_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=wf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 90.0
            while not sock_path.exists():
                if wproc.poll() is not None:
                    raise RuntimeError(f"Worker exited early (rc={wproc.returncode}); see {worker_log}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Worker socket timed out: {sock_path}")
                time.sleep(0.5)
            sproc = subprocess.Popen(
                sim_cmd,
                env=sim_env,
                stdin=subprocess.DEVNULL,
                stdout=sf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            rc = sproc.wait(timeout=sim_timeout)
            if rc != 0:
                raise RuntimeError(f"eval_sim failed (rc={rc}); see {sim_log}")
        finally:
            _kill_proc_group(sproc)
            _kill_proc_group(wproc)
            if sock_path.exists():
                sock_path.unlink()


def eval_policy(
    label: str,
    ckpt: Path,
    expected_arch: str,
    num_steps: int,
    seeds: list[int],
    out_jsonl: Path,
    *,
    parallel_shards: int = 1,
) -> list[dict]:
    run_meta = json.loads((ckpt / "run.json").read_text())
    ckpt_step = int(run_meta["step"])
    if out_jsonl.is_file():
        rows = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
        if len(rows) == len(seeds) and [r["seed"] for r in rows] == seeds:
            log(f"SKIP eval {label}: {len(rows)}/{len(seeds)} rows present")
            return rows
        out_jsonl.unlink()

    if parallel_shards > 1:
        assert len(seeds) % parallel_shards == 0
        chunk = len(seeds) // parallel_shards
        shard_files = []
        procs = []
        try:
            for idx in range(parallel_shards):
                if idx > 0:
                    time.sleep(15.0)
                sub_seeds = seeds[idx * chunk : (idx + 1) * chunk]
                shard_out = out_jsonl.with_name(f"{out_jsonl.stem}.shard{idx}.jsonl")
                shard_files.append(shard_out)
                cmd = [
                    str(PYTHON),
                    "-u",
                    str(Path(__file__).resolve()),
                    "--_shard",
                    "--shard-idx", str(idx),
                    "--ckpt", str(ckpt),
                    "--ckpt-step", str(ckpt_step),
                    "--arch", expected_arch,
                    "--num-steps", str(num_steps),
                    "--out", str(shard_out),
                    "--sock", f"/tmp/a100_{label}_s{idx}.sock",
                    "--seeds", *[str(s) for s in sub_seeds],
                ]
                procs.append(subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True))
            for p in procs:
                if p.wait() != 0:
                    raise RuntimeError(f"Shard eval failed for {label}")
            with out_jsonl.open("w") as out_f:
                for sf in shard_files:
                    out_f.write(sf.read_text())
                    sf.unlink()
            return [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
        except Exception as exc:
            for p in procs:
                _kill_proc_group(p)
            for sf in shard_files:
                sf.unlink(missing_ok=True)
            if parallel_shards > 2:
                log(f"WARN: parallel_shards={parallel_shards} failed for {label} ({exc}); falling back to 2-shard parallel")
                return eval_policy(
                    label,
                    ckpt,
                    expected_arch,
                    num_steps,
                    seeds,
                    out_jsonl,
                    parallel_shards=2,
                )
            log(f"WARN: parallel_shards={parallel_shards} failed for {label} ({exc}); falling back to 1-shard sequential")

    eval_shard(
        ckpt,
        ckpt_step,
        expected_arch,
        num_steps,
        seeds,
        out_jsonl,
        Path(f"/tmp/a100_{label}.sock"),
        out_jsonl.with_suffix(".worker.log"),
        out_jsonl.with_suffix(".sim.log"),
    )
    return [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]


def summarize_rows(rows: list[dict]) -> dict:
    pressed = [r for r in rows if r["shutter_pressed"]]
    succ = [
        r for r in rows
        if r["shutter_pressed"]
        and float(r["press_aim_error_deg"]) <= EVAL_MAX_AIM_DEG
        and abs(float(r["press_roll_deg"])) <= EVAL_MAX_ROLL_DEG
    ]
    return {
        "n": len(rows),
        "successes": len(succ),
        "success_rate": len(succ) / len(rows),
        "shutter_presses": len(pressed),
        "mean_press_aim_deg": float(np.mean([r["press_aim_error_deg"] for r in pressed])) if pressed else None,
        "mean_press_abs_roll_deg": float(np.mean([abs(r["press_roll_deg"]) for r in pressed])) if pressed else None,
    }


def strip_cache_perturb_flags(flags: list[str]) -> list[str]:
    """Remove teacher-cache perturbation value flags while preserving stage/loss structure."""
    kept = []
    skip_next = False
    for flag in flags:
        if skip_next:
            skip_next = False
            continue
        if flag in ("--cache-noise-std", "--cache-dropout"):
            skip_next = True
            continue
        kept.append(flag)
    return kept


def compute_pooled_3seed_summary(
    test_dir: Path,
    seeds_list: tuple[int, ...],
    eval_seeds: list[int],
    out_json: Path,
    *,
    resamples: int = 10_000,
    bootstrap_seed: int = 20261205,
) -> dict:
    """Compute pooled 240-episode (3 seeds x 80 starts) and cluster-level stats."""
    import aggregate_paired as agg

    per_seed = {}
    pooled_first_succ, pooled_second_succ = [], []
    pooled_first_press, pooled_second_press = [], []
    cluster_diff_succ, cluster_diff_press = [], []
    first_rows_all, second_rows_all = [], []

    first_trials_by_seed = {}
    second_trials_by_seed = {}
    for s in seeds_list:
        f_trials = agg.read_trials(
            test_dir / f"single_s{s}_step10000.jsonl",
            eval_seeds,
            checkpoint=10_000,
            max_aim_deg=EVAL_MAX_AIM_DEG,
            max_roll_deg=EVAL_MAX_ROLL_DEG,
        )
        s_trials = agg.read_trials(
            test_dir / f"haf_locked_s{s}_step10000.jsonl",
            eval_seeds,
            checkpoint=10_000,
            max_aim_deg=EVAL_MAX_AIM_DEG,
            max_roll_deg=EVAL_MAX_ROLL_DEG,
        )
        first_trials_by_seed[s] = f_trials
        second_trials_by_seed[s] = s_trials
        f_sum = agg.summarize(f_trials)
        s_sum = agg.summarize(s_trials)
        per_seed[str(s)] = {
            "single_successes": f_sum["successes"],
            "single_success_rate": f_sum["success_rate"],
            "single_presses": f_sum["shutter_presses"],
            "haf_successes": s_sum["successes"],
            "haf_success_rate": s_sum["success_rate"],
            "haf_presses": s_sum["shutter_presses"],
            "delta_pp": 100.0 * (s_sum["success_rate"] - f_sum["success_rate"]),
        }
        first_rows_all.extend(f_trials.values())
        second_rows_all.extend(s_trials.values())

    for eval_seed in eval_seeds:
        f_s_vals = [bool(first_trials_by_seed[s][eval_seed]["success"]) for s in seeds_list]
        s_s_vals = [bool(second_trials_by_seed[s][eval_seed]["success"]) for s in seeds_list]
        f_p_vals = [bool(first_trials_by_seed[s][eval_seed]["shutter_pressed"]) for s in seeds_list]
        s_p_vals = [bool(second_trials_by_seed[s][eval_seed]["shutter_pressed"]) for s in seeds_list]
        pooled_first_succ.extend(f_s_vals)
        pooled_second_succ.extend(s_s_vals)
        pooled_first_press.extend(f_p_vals)
        pooled_second_press.extend(s_p_vals)
        cluster_diff_succ.append(100.0 * (float(np.mean(s_s_vals)) - float(np.mean(f_s_vals))))
        cluster_diff_press.append(100.0 * (float(np.mean(s_p_vals)) - float(np.mean(f_p_vals))))

    def pair_counts(f_arr: list[bool], s_arr: list[bool]) -> dict:
        both = sum(1 for a, b in zip(f_arr, s_arr) if a and b)
        first_only = sum(1 for a, b in zip(f_arr, s_arr) if a and not b)
        second_only = sum(1 for a, b in zip(f_arr, s_arr) if (not a) and b)
        neither = sum(1 for a, b in zip(f_arr, s_arr) if (not a) and (not b))
        return {
            "total_pairs": len(f_arr),
            "both": both,
            "first_only": first_only,
            "second_only": second_only,
            "neither": neither,
            "mcnemar_exact_p": agg.exact_mcnemar_pvalue(first_only, second_only),
            "paired_bootstrap_240": agg.paired_bootstrap_delta_pp(
                np.asarray(f_arr), np.asarray(s_arr), resamples, bootstrap_seed
            ),
        }

    rng = np.random.default_rng(bootstrap_seed + 7)
    cd_succ = np.asarray(cluster_diff_succ, dtype=np.float64)
    cd_press = np.asarray(cluster_diff_press, dtype=np.float64)
    idx_c = rng.integers(0, len(eval_seeds), size=(resamples, len(eval_seeds)))
    boot_succ_c = cd_succ[idx_c].mean(axis=1)
    boot_press_c = cd_press[idx_c].mean(axis=1)

    single_rates = [per_seed[str(s)]["single_success_rate"] for s in seeds_list]
    haf_rates = [per_seed[str(s)]["haf_success_rate"] for s in seeds_list]
    single_press_rates = [per_seed[str(s)]["single_presses"] / len(eval_seeds) for s in seeds_list]
    haf_press_rates = [per_seed[str(s)]["haf_presses"] / len(eval_seeds) for s in seeds_list]

    def summarize_pooled(rows: list[dict]) -> dict:
        pressed = [r for r in rows if r["shutter_pressed"]]
        succ = [r for r in rows if r["success"]]
        revs = [rev for r in rows for rev in r.get("stage_revisions", [])]
        out = {
            "episodes": len(rows),
            "successes": len(succ),
            "success_rate": len(succ) / len(rows),
            "shutter_presses": len(pressed),
            "shutter_press_rate": len(pressed) / len(rows),
            "outcomes": {
                o: sum(r["outcome"] == o for r in rows)
                for o in ("success", "off_aim", "tilted", "dropped", "timeout")
            },
            "press_aim_error_deg": agg.numeric_summary(r["press_aim_error_deg"] for r in pressed),
            "press_absolute_roll_deg": agg.numeric_summary(abs(r["press_roll_deg"]) for r in pressed),
            "successful_shot_latency_seconds": agg.numeric_summary(r["press_latency_seconds"] for r in succ),
        }
        if revs:
            out["stage_revisions"] = {
                k: agg.numeric_summary(rev[k] for rev in revs)
                for k in ("pos_s1_s2_m", "pos_s2_s3_m", "rot_s2_s3_frob")
            }
        return out

    result = {
        "training_seeds": list(seeds_list),
        "episodes_per_seed": len(eval_seeds),
        "total_episodes_per_method": len(eval_seeds) * len(seeds_list),
        "protocol": {"max_aim_deg": EVAL_MAX_AIM_DEG, "max_roll_deg": EVAL_MAX_ROLL_DEG},
        "per_seed": per_seed,
        "seed_level_stats": {
            "single_success_rate_mean": float(np.mean(single_rates)),
            "single_success_rate_sd": float(np.std(single_rates, ddof=1)),
            "haf_success_rate_mean": float(np.mean(haf_rates)),
            "haf_success_rate_sd": float(np.std(haf_rates, ddof=1)),
            "single_press_rate_mean": float(np.mean(single_press_rates)),
            "single_press_rate_sd": float(np.std(single_press_rates, ddof=1)),
            "haf_press_rate_mean": float(np.mean(haf_press_rates)),
            "haf_press_rate_sd": float(np.std(haf_press_rates, ddof=1)),
        },
        "single_pooled": summarize_pooled(first_rows_all),
        "haf_pooled": summarize_pooled(second_rows_all),
        "paired_success": {
            **pair_counts(pooled_first_succ, pooled_second_succ),
            "cluster_bootstrap_80": {
                "delta_pp": float(cd_succ.mean()),
                "ci95_pp": [float(v) for v in np.percentile(boot_succ_c, [2.5, 97.5])],
                "resamples": int(resamples),
                "bootstrap_seed": int(bootstrap_seed + 7),
            },
        },
        "paired_shutter_press": {
            **pair_counts(pooled_first_press, pooled_second_press),
            "cluster_bootstrap_80": {
                "delta_pp": float(cd_press.mean()),
                "ci95_pp": [float(v) for v in np.percentile(boot_press_c, [2.5, 97.5])],
                "resamples": int(resamples),
                "bootstrap_seed": int(bootstrap_seed + 7),
            },
        },
    }
    atomic_json(out_json, result)
    return result


def benchmark_latency(entries: list[tuple[str, Path, int]], out_json: Path):
    if out_json.is_file():
        log(f"SKIP latency benchmark: {out_json} exists")
        return json.loads(out_json.read_text())

    with h5py.File(DATASET, "r") as f:
        demo = f["data/demo_4"]
        state = demo["state"][0:1].astype(np.float32)
        rgb = {cam: np.ascontiguousarray(demo[cam][0:1]) for cam in ("table_cam", "left_wrist_cam", "right_wrist_cam")}

    results = {}
    for label, ckpt, num_steps in entries:
        sock = Path(f"/tmp/a100_lat_{label}.sock")
        if sock.exists():
            sock.unlink()
        wlog = RUNS / "latency_logs" / f"{label}.log"
        wlog.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(PYTHON), "-u", str(PROJECT / "inference_worker.py"),
            "--socket", str(sock), "--checkpoint", str(ckpt), "--device", "cuda:0", "--num-steps", str(num_steps),
        ]
        with wlog.open("w") as wf:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=wf, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 90.0
                while not sock.exists():
                    if proc.poll() is not None:
                        raise RuntimeError(f"Latency worker died for {label}")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Latency worker socket timeout for {label}")
                    time.sleep(0.25)
                with Client(str(sock), family="AF_UNIX", authkey=b"shutter-eval-v1") as conn:
                    conn.send({"cmd": "reset", "seed": 252001})
                    hs = conn.recv()
                    assert hs["ok"]
                    for _ in range(10):
                        conn.send({"cmd": "act", "state": state, "rgb": rgb})
                        assert conn.recv()["ok"]
                    ipc_secs, worker_secs = [], []
                    for _ in range(100):
                        t0 = time.perf_counter()
                        conn.send({"cmd": "act", "state": state, "rgb": rgb})
                        rep = conn.recv()
                        dt = time.perf_counter() - t0
                        assert rep["ok"]
                        ipc_secs.append(dt)
                        worker_secs.append(float(rep["worker_inference_seconds"]))
                results[label] = {
                    "arch": hs["arch"],
                    "num_steps": hs["num_steps"],
                    "total_nfe": hs["total_nfe"],
                    "warmup_chunks": 10,
                    "timed_chunks": 100,
                    "chunk_horizon_seconds": 0.8,
                    "worker_inference_seconds": {
                        "mean": float(np.mean(worker_secs)),
                        "median": float(np.median(worker_secs)),
                        "p95": float(np.percentile(worker_secs, 95)),
                    },
                    "ipc_round_trip_seconds": {
                        "mean": float(np.mean(ipc_secs)),
                        "median": float(np.median(ipc_secs)),
                        "p95": float(np.percentile(ipc_secs, 95)),
                    },
                }
                log(
                    f"LATENCY {label}: worker median={results[label]['worker_inference_seconds']['median']:.4f}s, "
                    f"p95={results[label]['worker_inference_seconds']['p95']:.4f}s"
                )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)
                if sock.exists():
                    sock.unlink()

    atomic_json(out_json, results)
    return results


def run_aggregate(name: str, first: Path, second: Path, seeds: list[int], out_json: Path):
    if out_json.is_file():
        return json.loads(out_json.read_text())
    cmd = [
        str(PYTHON), str(PROJECT / "aggregate_paired.py"),
        "--first", str(first), "--second", str(second),
        "--max-aim-deg", str(EVAL_MAX_AIM_DEG),
        "--max-roll-deg", str(EVAL_MAX_ROLL_DEG),
        "--seeds", *[str(s) for s in seeds],
        "--output", str(out_json),
    ]
    run_cmd(cmd)
    return json.loads(out_json.read_text())


def main_suite(args):
    RUNS.mkdir(parents=True, exist_ok=True)
    log("=== STAGE 1: A100 PROFILING ===")
    profiles = {}
    for arch in ("single", "haf"):
        for bs in (4, 8, 16):
            profiles[f"{arch}_bs{bs}"] = profile_arch(arch, bs)
            p = profiles[f"{arch}_bs{bs}"]
            log(f"Profile {arch} bs={bs}: {p['samples_per_second']:.2f} samples/s, peak={p['peak_reserved_gib']:.2f} GiB")

    t_base_a100 = round(10_000 * 16.0 / profiles["single_bs16"]["samples_per_second"], 1)
    log(f"Computed A100 10k baseline optimizer budget: T_BASE_A100 = {t_base_a100:.1f}s ({t_base_a100/60:.1f} min)")
    atomic_json(RUNS / "profiles" / "summary.json", {"t_base_a100_seconds": t_base_a100, "profiles": profiles})

    if args.stage_limit == 1:
        return

    log("=== STAGE 2: DEV-20 GATE (SEEDS 251201-251220) ===")
    ckpt_3090_10k = PROJECT / "runs/shutter/train/step-00010000"
    dev_base_10_path = RUNS / "eval_gate/single_s17_3090ckpt_dev20.jsonl"
    if dev_base_10_path.is_file():
        dev_base_10_rows = [json.loads(l) for l in dev_base_10_path.read_text().splitlines() if l.strip()]
    else:
        dev_base_10_rows = eval_policy("dev20_3090_s10", ckpt_3090_10k, "single", 10, DEV_SEEDS, dev_base_10_path)
    dev_base_30_path = RUNS / "evaluation/dev20/single_3090ckpt_steps30.jsonl"
    dev_base_30_rows = eval_policy("dev20_3090_s30", ckpt_3090_10k, "single", 30, DEV_SEEDS, dev_base_30_path)

    # Train and evaluate A100 single_s17 reference on dev-20 (reused directly in Stage 3 & Stage 4).
    ms_single_17 = run_training("single_s17", arch="single", seed=17, milestones=[3500, 10000])
    dev_a100_s17_path = RUNS / "evaluation/dev20/single_s17_step10000.jsonl"
    dev_a100_s17_rows = eval_policy("dev20_a100_single_s17", ms_single_17, "single", 10, DEV_SEEDS, dev_a100_s17_path)

    ms_vanilla = run_training(
        "haf_vanilla_s17",
        arch="haf",
        seed=17,
        milestones=[3500, 5000, 7500, 10000],
        milestone_seconds=t_base_a100,
    )
    ms_reg = run_training(
        "haf_reg_s17",
        arch="haf",
        seed=17,
        milestones=[3500, 5000, 7500, 10000],
        milestone_seconds=t_base_a100,
        extra_flags=["--cache-noise-std", "0.03", "--cache-dropout", "0.10", "--channel-reweight"],
    )
    v2_flags = ["--stage-loss-reduction", "sum", "--cross-stage-attn", "causal", "--stage-heads"]
    ms_v2 = run_training(
        "haf_v2_s17",
        arch="haf",
        seed=17,
        milestones=[3500, 5000, 7500, 10000],
        milestone_seconds=t_base_a100,
        extra_flags=v2_flags,
    )

    dev_van_rows = eval_policy(
        "dev20_haf_vanilla", ms_vanilla, "haf", 10, DEV_SEEDS, RUNS / "evaluation/dev20/haf_vanilla_s17_step10000.jsonl"
    )
    dev_reg_rows = eval_policy(
        "dev20_haf_reg", ms_reg, "haf", 10, DEV_SEEDS, RUNS / "evaluation/dev20/haf_reg_s17_step10000.jsonl"
    )
    dev_v2_rows = eval_policy(
        "dev20_haf_v2", ms_v2, "haf", 10, DEV_SEEDS, RUNS / "evaluation/dev20/haf_v2_s17_step10000.jsonl"
    )

    sum_b10 = summarize_rows(dev_base_10_rows)
    sum_b30 = summarize_rows(dev_base_30_rows)
    sum_a100_s17 = summarize_rows(dev_a100_s17_rows)
    sum_van = summarize_rows(dev_van_rows)
    sum_reg = summarize_rows(dev_reg_rows)
    sum_v2 = summarize_rows(dev_v2_rows)

    def rank_key(s):
        aim = s["mean_press_aim_deg"] if s["mean_press_aim_deg"] is not None else 999.0
        roll = s["mean_press_abs_roll_deg"] if s["mean_press_abs_roll_deg"] is not None else 999.0
        return (s["successes"], s["shutter_presses"], -(aim + roll))

    candidates = [
        ("haf_vanilla", "haf_vanilla_s17", [], sum_van),
        ("haf_reg", "haf_reg_s17", ["--cache-noise-std", "0.03", "--cache-dropout", "0.10", "--channel-reweight"], sum_reg),
        ("haf_v2", "haf_v2_s17", v2_flags, sum_v2),
    ]

    dev_sel = {
        "dev_seeds": [DEV_SEEDS[0], DEV_SEEDS[-1]],
        "baseline_3090_steps10": sum_b10,
        "baseline_3090_steps30": sum_b30,
        "single_s17_a100_steps10": sum_a100_s17,
        "haf_vanilla_s17": sum_van,
        "haf_reg_s17": sum_reg,
        "haf_v2_s17": sum_v2,
    }

    if sum_v2["successes"] < max(sum_b10["successes"], sum_a100_s17["successes"]):
        v2_cnoise_flags = [*v2_flags, "--cache-noise-std", "0.015"]
        ms_v2_cnoise = run_training(
            "haf_v2_cnoise_s17",
            arch="haf",
            seed=17,
            milestones=[3500, 5000, 7500, 10000],
            milestone_seconds=t_base_a100,
            extra_flags=v2_cnoise_flags,
        )
        dev_v2_cnoise_rows = eval_policy(
            "dev20_haf_v2_cnoise",
            ms_v2_cnoise,
            "haf",
            10,
            DEV_SEEDS,
            RUNS / "evaluation/dev20/haf_v2_cnoise_s17_step10000.jsonl",
        )
        sum_v2_cnoise = summarize_rows(dev_v2_cnoise_rows)
        dev_sel["haf_v2_cnoise_s17"] = sum_v2_cnoise
        candidates.append(("haf_v2_cnoise", "haf_v2_cnoise_s17", v2_cnoise_flags, sum_v2_cnoise))

    winner, winner_run, winner_flags, winner_sum = max(candidates, key=lambda item: rank_key(item[3]))
    gate_ok = winner_sum["successes"] >= min(sum_b10["successes"], sum_a100_s17["successes"]) - 1
    dev_sel.update(
        {
            "winner": winner,
            "winner_run_name": winner_run,
            "winner_flags": winner_flags,
            "gate_passed": gate_ok,
        }
    )
    atomic_json(RUNS / "dev20_selection.json", dev_sel)
    log(
        f"DEV-20 GATE: 3090_b10={sum_b10['successes']}/20, a100_s17={sum_a100_s17['successes']}/20, "
        f"b30={sum_b30['successes']}/20, vanilla={sum_van['successes']}/20, reg={sum_reg['successes']}/20, "
        f"v2={sum_v2['successes']}/20 -> winner={winner} ({winner_sum['successes']}/20, gate_passed={gate_ok})"
    )
    if not gate_ok:
        raise RuntimeError("DEV-20 GATE FAILED: all HAF candidates scored below both single baselines; inspect before Stage 3")

    if args.stage_limit == 2:
        return

    log("=== STAGE 3: MULTI-SEED REPLICATION & ABLATIONS ===")
    ms_single = {
        17: ms_single_17,
        18: run_training("single_s18", arch="single", seed=18, milestones=[3500, 10000]),
        19: run_training("single_s19", arch="single", seed=19, milestones=[3500, 10000]),
    }
    locked_s17_link = RUNS / "haf_locked_s17"
    if locked_s17_link.is_symlink():
        locked_s17_link.unlink()
    if not locked_s17_link.exists():
        locked_s17_link.symlink_to(RUNS / winner_run)

    ms_haf = {
        17: RUNS / "haf_locked_s17" / "train" / "milestones" / "step-00010000",
        18: run_training(
            "haf_locked_s18", arch="haf", seed=18, milestones=[3500, 10000],
            milestone_seconds=t_base_a100, extra_flags=winner_flags,
        ),
        19: run_training(
            "haf_locked_s19", arch="haf", seed=19, milestones=[3500, 10000],
            milestone_seconds=t_base_a100, extra_flags=winner_flags,
        ),
    }

    full_flags = [f for f in winner_flags if f != "--channel-reweight"]
    ms_full = run_training("haf_full_s17", arch="haf_full", seed=17, milestones=[3500, 10000], extra_flags=full_flags)

    nocache_flags = strip_cache_perturb_flags(winner_flags)
    ms_nocache = run_training(
        "haf_nocache_s17", arch="haf_nocache", seed=17, milestones=[3500, 10000], extra_flags=nocache_flags
    )

    if args.stage_limit == 3:
        return

    log("=== STAGE 4: TEST-80 LOCKED EVALUATION & LATENCY BENCHMARK ===")
    test_dir = RUNS / "evaluation/test80"
    test_dir.mkdir(parents=True, exist_ok=True)
    shards = args.eval_shards

    # Run primary 3-seed comparison pairs first, then latency benchmark, then controls & mechanism ablations.
    for s in (17, 18, 19):
        eval_policy(
            f"test80_single_s{s}", ms_single[s], "single", 10, TEST_SEEDS,
            test_dir / f"single_s{s}_step10000.jsonl", parallel_shards=shards,
        )
        eval_policy(
            f"test80_haf_s{s}", ms_haf[s], "haf", 10, TEST_SEEDS,
            test_dir / f"haf_locked_s{s}_step10000.jsonl", parallel_shards=shards,
        )

    benchmark_latency(
        [
            ("single_steps10", ms_single[17], 10),
            ("single_steps30", ms_single[17], 30),
            ("haf_steps10", ms_haf[17], 10),
            ("haf_nocache_steps10", ms_nocache, 10),
        ],
        RUNS / "latency_a100.json",
    )

    # Materialize primary 3-seed test-80 and dev-20 summaries immediately before running Seed-17 test-40 controls/ablations.
    summary_dir = RUNS / "summary"
    for s in (17, 18, 19):
        run_aggregate(
            f"s{s}",
            test_dir / f"single_s{s}_step10000.jsonl",
            test_dir / f"haf_locked_s{s}_step10000.jsonl",
            TEST_SEEDS,
            summary_dir / f"paired_test80_s{s}.json",
        )
    run_aggregate(
        "dev20_winner_vs_single",
        RUNS / "evaluation/dev20/single_s17_step10000.jsonl",
        RUNS / f"evaluation/dev20/{winner_run}_step10000.jsonl",
        DEV_SEEDS,
        summary_dir / "paired_dev20_winner_vs_single_s17.json",
    )
    compute_pooled_3seed_summary(
        test_dir,
        (17, 18, 19),
        TEST_SEEDS,
        summary_dir / "pooled_3seed_test80.json",
    )

    test40_dir = RUNS / "evaluation/test40"
    test40_dir.mkdir(parents=True, exist_ok=True)
    s17_single_40 = slice_jsonl_seeds(
        test_dir / "single_s17_step10000.jsonl",
        TEST40_SEEDS,
        test40_dir / "single_s17_step10000.jsonl",
    )
    s17_haf_40 = slice_jsonl_seeds(
        test_dir / "haf_locked_s17_step10000.jsonl",
        TEST40_SEEDS,
        test40_dir / "haf_locked_s17_step10000.jsonl",
    )
    run_aggregate(
        "s17_reference_test40",
        s17_single_40,
        s17_haf_40,
        TEST40_SEEDS,
        summary_dir / "paired_test40_s17_reference.json",
    )

    eval_policy(
        "test40_haf_full_s17", ms_full, "haf_full", 10, TEST40_SEEDS,
        test40_dir / "haf_full_s17_step10000.jsonl", parallel_shards=shards,
    )
    run_aggregate(
        "s17_vs_full_test40",
        test40_dir / "haf_full_s17_step10000.jsonl",
        s17_haf_40,
        TEST40_SEEDS,
        summary_dir / "paired_test40_haf_vs_full.json",
    )

    eval_policy(
        "test40_haf_nocache_s17", ms_nocache, "haf_nocache", 10, TEST40_SEEDS,
        test40_dir / "haf_nocache_s17_step10000.jsonl", parallel_shards=shards,
    )
    run_aggregate(
        "s17_vs_nocache_test40",
        test40_dir / "haf_nocache_s17_step10000.jsonl",
        s17_haf_40,
        TEST40_SEEDS,
        summary_dir / "paired_test40_haf_vs_nocache.json",
    )

    eval_policy(
        "test40_single_s17_steps30", ms_single[17], "single", 30, TEST40_SEEDS,
        test40_dir / "single_s17_steps30.jsonl", parallel_shards=shards,
    )
    run_aggregate(
        "s17_vs_steps30_test40",
        test40_dir / "single_s17_steps30.jsonl",
        s17_haf_40,
        TEST40_SEEDS,
        summary_dir / "paired_test40_haf_vs_single30.json",
    )
    run_aggregate(
        "single10_vs_steps30_test40",
        s17_single_40,
        test40_dir / "single_s17_steps30.jsonl",
        TEST40_SEEDS,
        summary_dir / "paired_test40_single10_vs_single30.json",
    )

    ms_budget = find_budget_milestone(winner_run)
    eval_policy(
        "test40_haf_s17_budget", ms_budget, "haf", 10, TEST40_SEEDS,
        test40_dir / "haf_locked_s17_budget_matched.jsonl", parallel_shards=shards,
    )
    run_aggregate(
        "s17_budget_vs_single_test40",
        s17_single_40,
        test40_dir / "haf_locked_s17_budget_matched.jsonl",
        TEST40_SEEDS,
        summary_dir / "paired_test40_budget_vs_single.json",
    )
    run_aggregate(
        "s17_budget_vs_haf10k_test40",
        test40_dir / "haf_locked_s17_budget_matched.jsonl",
        s17_haf_40,
        TEST40_SEEDS,
        summary_dir / "paired_test40_budget_vs_haf10k.json",
    )
    log("=== ALL A100 STAGES COMPLETE ===")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-limit", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--eval-shards", type=int, default=1)
    parser.add_argument("--_shard", action="store_true")
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--ckpt-step", type=int)
    parser.add_argument("--arch", type=str)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sock", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args._shard:
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
        eval_shard(
            args.ckpt,
            args.ckpt_step,
            args.arch,
            args.num_steps,
            args.seeds,
            args.out,
            args.sock,
            args.out.with_suffix(".worker.log"),
            args.out.with_suffix(".sim.log"),
            shard_idx=args.shard_idx,
        )
        return
    main_suite(args)


if __name__ == "__main__":
    main()
