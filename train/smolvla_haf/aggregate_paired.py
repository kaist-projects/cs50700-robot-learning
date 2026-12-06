"""Aggregate two completed matched-seed shutter evaluations with paired bootstrap CI and McNemar test."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np


def numeric_summary(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "p95": float(np.percentile(arr, 95)),
    }


def rescore_trial(row: dict, max_aim_deg: float, max_roll_deg: float) -> dict:
    """Re-evaluate press validity under explicit aim and roll limits."""
    out = dict(row)
    stages = dict(row["stage_first_step"])
    out["stage_first_step"] = stages
    out["max_aim_deg"] = float(max_aim_deg)
    out["max_roll_deg"] = float(max_roll_deg)
    if out.get("shutter_pressed"):
        aim_ok = float(out["press_aim_error_deg"]) <= out["max_aim_deg"]
        roll_ok = abs(float(out["press_roll_deg"])) <= out["max_roll_deg"]
        outcome = ("success" if roll_ok else "tilted") if aim_ok else "off_aim"
        out["outcome"] = outcome
        out["success"] = outcome == "success"
        stages["success"] = out["steps"] if out["success"] else None
    return out


def read_trials(
    path: Path,
    seeds: list[int],
    checkpoint: int | None = None,
    expected_variant: str | None = None,
    max_aim_deg: float | None = None,
    max_roll_deg: float | None = None,
):
    trials = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        seed = row["seed"]
        if seed in trials:
            raise ValueError(f"{path}: repeated seed {seed}")
        if checkpoint is not None and row["checkpoint"] != checkpoint:
            raise ValueError(f"{path}: seed {seed} has checkpoint {row['checkpoint']} != {checkpoint}")
        if row.get("policy") == "scripted_expert":
            raise ValueError(f"{path}: seed {seed} is scripted_expert, not a learned policy")
        if Path(row["checkpoint_path"]).name != f"step-{row['checkpoint']:08d}":
            raise ValueError(f"{path}: seed {seed} has mismatched checkpoint_path {row['checkpoint_path']}")
        if expected_variant is not None and row.get("variant") != expected_variant:
            raise ValueError(f"{path}: seed {seed} has variant {row.get('variant')!r} != {expected_variant!r}")
        if row["policy_seed"] != seed:
            raise ValueError(f"{path}: seed {seed} has mismatched policy noise seed")
        validate_outcome(row)
        if max_aim_deg is not None or max_roll_deg is not None:
            row = rescore_trial(
                row,
                float(row.get("max_aim_deg", 5.0)) if max_aim_deg is None else float(max_aim_deg),
                float(row.get("max_roll_deg", 10.0)) if max_roll_deg is None else float(max_roll_deg),
            )
            validate_outcome(row)
        trials[seed] = row
    if set(trials) != set(seeds):
        raise ValueError(
            f"{path}: missing seeds {sorted(set(seeds) - trials.keys())}, "
            f"unexpected seeds {sorted(trials.keys() - set(seeds))}"
        )
    return trials


def validate_outcome(row):
    stages = row["stage_first_step"]
    outcome = row["outcome"]
    pressed = outcome in {"success", "tilted", "off_aim"}
    steps = row["steps"]
    valid = (
        outcome in {"success", "tilted", "off_aim", "dropped", "timeout"}
        and 1 <= steps <= row["max_steps"]
        and (outcome != "timeout" or steps == row["max_steps"])
        and row["success"] == (outcome == "success") == (stages["success"] is not None)
        and row["shutter_pressed"] == pressed == (stages["press"] is not None)
        and all(step is None or 1 <= step <= steps for step in stages.values())
        and all(
            (row[key] is not None) == pressed
            for key in ("press_aim_error_deg", "press_roll_deg", "press_latency_seconds")
        )
        and row["policy_requests"] == len(row["policy_request_round_trip_seconds"])
    )
    if pressed and valid:
        aim_lim = float(row.get("max_aim_deg", 5.0))
        roll_lim = float(row.get("max_roll_deg", 10.0))
        aim_ok = row["press_aim_error_deg"] <= aim_lim
        roll_ok = abs(row["press_roll_deg"]) <= roll_lim
        expected = ("success" if roll_ok else "tilted") if aim_ok else "off_aim"
        valid = (
            outcome == expected
            and stages["press"] == steps
            and math.isclose(row["press_latency_seconds"], row["sim_seconds"])
        )
    if not valid:
        raise ValueError(f"Seed {row['seed']} has inconsistent outcome fields")


def equivalent_pose(left, right, tolerance=1e-5):
    pos_error = max(abs(a - b) for a, b in zip(left[:3], right[:3], strict=True))
    quat_error = min(
        max(abs(a - sign * b) for a, b in zip(left[3:], right[3:], strict=True)) for sign in (1, -1)
    )
    return max(pos_error, quat_error) <= tolerance


def exact_mcnemar_pvalue(first_only: int, second_only: int) -> float:
    n = first_only + second_only
    if n == 0:
        return 1.0
    k = min(first_only, second_only)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * prob)


def paired_bootstrap_delta_pp(first_vals: np.ndarray, second_vals: np.ndarray, resamples: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(first_vals)
    diffs = (second_vals.astype(np.float64) - first_vals.astype(np.float64)) * 100.0
    idx = rng.integers(0, n, size=(resamples, n))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta_pp": float(diffs.mean()),
        "ci95_pp": [float(lo), float(hi)],
        "resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }


def summarize(trials):
    rows = list(trials.values())
    pressed = [row for row in rows if row["shutter_pressed"]]
    successful = [row for row in rows if row["success"]]
    first_row = rows[0]
    summary = {
        "checkpoint_path": first_row["checkpoint_path"],
        "arch": first_row.get("arch", first_row.get("policy", "smolvla")),
        "variant": first_row.get("variant"),
        "trainable_sha256": first_row.get("trainable_sha256"),
        "num_steps": first_row.get("num_steps"),
        "total_nfe": first_row.get("total_nfe"),
        "episodes": len(rows),
        "successes": len(successful),
        "success_rate": len(successful) / len(rows),
        "shutter_presses": len(pressed),
        "shutter_press_rate": len(pressed) / len(rows),
        "approaches_without_press": sum(row["approach_without_press"] for row in rows),
        "outcomes": {
            outcome: sum(row["outcome"] == outcome for row in rows)
            for outcome in ("success", "off_aim", "tilted", "dropped", "timeout")
        },
        "stage_counts": {
            stage: sum(row["stage_first_step"][stage] is not None for row in rows)
            for stage in first_row["stage_first_step"]
        },
        "press_aim_error_deg": numeric_summary(row["press_aim_error_deg"] for row in pressed),
        "press_roll_deg": numeric_summary(row["press_roll_deg"] for row in pressed),
        "press_absolute_roll_deg": numeric_summary(abs(row["press_roll_deg"]) for row in pressed),
        "successful_shot_latency_seconds": numeric_summary(row["press_latency_seconds"] for row in successful),
        "any_press_latency_seconds": numeric_summary(row["press_latency_seconds"] for row in pressed),
        "policy_request_round_trip_seconds": numeric_summary(
            duration for row in rows for duration in row["policy_request_round_trip_seconds"]
        ),
        "mean_metrics": {
            metric: numeric_summary(row[metric] for row in rows)
            for metric in (
                "min_left_grasp_distance_m",
                "min_right_shutter_distance_m",
                "max_lift_m",
                "min_lifted_aim_error_deg",
                "max_shutter_depth_m",
                "sim_seconds",
                "wall_seconds",
            )
        },
    }
    worker_secs = [d for row in rows for d in row.get("worker_inference_seconds", [])]
    if worker_secs:
        summary["worker_inference_seconds"] = numeric_summary(worker_secs)
    stage_revs = [rev for row in rows for rev in row.get("stage_revisions", [])]
    if stage_revs:
        summary["stage_revisions"] = {
            key: numeric_summary(rev[key] for rev in stage_revs)
            for key in ("pos_s1_s2_m", "pos_s2_s3_m", "rot_s2_s3_frob")
        }
    return summary


def paired_outcomes(first, second, metric, seeds, bootstrap_resamples, bootstrap_seed):
    by_outcome = {"both": [], "first_only": [], "second_only": [], "neither": []}
    f_arr = []
    s_arr = []
    for seed in seeds:
        left, right = bool(first[seed][metric]), bool(second[seed][metric])
        f_arr.append(left)
        s_arr.append(right)
        category = {
            (True, True): "both",
            (True, False): "first_only",
            (False, True): "second_only",
            (False, False): "neither",
        }[left, right]
        by_outcome[category].append(seed)
    out = {key: {"count": len(vals), "seeds": vals} for key, vals in by_outcome.items()}
    out["mcnemar_exact_p"] = exact_mcnemar_pvalue(len(by_outcome["first_only"]), len(by_outcome["second_only"]))
    out["paired_diff"] = paired_bootstrap_delta_pp(
        np.asarray(f_arr), np.asarray(s_arr), bootstrap_resamples, bootstrap_seed
    )
    return out


def aggregate(first, second, seeds, bootstrap_resamples=10_000, bootstrap_seed=20261205):
    planner = {
        (
            row["max_steps"],
            row["action_steps"],
            round(row["sim_seconds"] / row["steps"], 9),
            float(row.get("max_aim_deg", 5.0)),
            float(row.get("max_roll_deg", 10.0)),
        )
        for trials in (first, second)
        for row in trials.values()
    }
    if len(planner) != 1:
        raise ValueError("Evaluation protocol changed between trials")
    max_steps, action_steps, seconds_per_step, max_aim_deg, max_roll_deg = planner.pop()
    for seed in seeds:
        left = first[seed]["initial_camera_pose_xyzw"]
        right = second[seed]["initial_camera_pose_xyzw"]
        if not equivalent_pose(left, right):
            raise ValueError(f"Seed {seed} has different initial camera poses")
    return {
        "seed_order": seeds,
        "checkpoint_order": [first[seeds[0]]["checkpoint"], second[seeds[0]]["checkpoint"]],
        "variant_order": [first[seeds[0]].get("variant"), second[seeds[0]].get("variant")],
        "protocol": {
            "max_steps": max_steps,
            "action_steps": action_steps,
            "seconds_per_step": seconds_per_step,
            "max_aim_deg": max_aim_deg,
            "max_roll_deg": max_roll_deg,
            "initial_pose_pair_tolerance": 1e-5,
        },
        "first": summarize(first),
        "second": summarize(second),
        "paired_success": paired_outcomes(
            first, second, "success", seeds, bootstrap_resamples, bootstrap_seed
        ),
        "paired_shutter_press": paired_outcomes(
            first, second, "shutter_pressed", seeds, bootstrap_resamples, bootstrap_seed + 1
        ),
        "paired_outcomes": [
            {"first": pair[0], "second": pair[1], "count": count}
            for pair, count in sorted(
                Counter((first[seed]["outcome"], second[seed]["outcome"]) for seed in seeds).items()
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--first-checkpoint", type=int, default=None)
    parser.add_argument("--second-checkpoint", type=int, default=None)
    parser.add_argument("--first-variant", type=str, default=None)
    parser.add_argument("--second-variant", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261205)
    parser.add_argument("--max-aim-deg", type=float, default=None)
    parser.add_argument("--max-roll-deg", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected distinct seeds")
    first = read_trials(
        args.first,
        args.seeds,
        args.first_checkpoint,
        args.first_variant,
        args.max_aim_deg,
        args.max_roll_deg,
    )
    second = read_trials(
        args.second,
        args.seeds,
        args.second_checkpoint,
        args.second_variant,
        args.max_aim_deg,
        args.max_roll_deg,
    )
    result = aggregate(first, second, args.seeds, args.bootstrap_resamples, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
