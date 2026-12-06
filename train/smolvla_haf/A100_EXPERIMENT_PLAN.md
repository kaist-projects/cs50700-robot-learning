# A100 Experiment Plan: Proving HAF-VLA Improvements Over Naive SmolVLA Post-Training

**Objective:** Test on the two-Franka camera-shutter task (`Bimanual-CameraShutter-Franka`) whether HAF-style cumulative hierarchical action generation (`Position 6D -> +Orientation 18D -> +Gripper 20D` with cross-stage clean KV caching) improves closed-loop valid-photo success over naive single-stage SmolVLA post-training, and isolate *why* via multi-seed replication and causal ablations.

**Accelerator & Budget:** Dedicated NVIDIA A100 80GB PCIe (`25h` window, `bs=16, acc=1, 10,000 steps`). All training and Isaac Sim evaluations run on this same A100 for hardware consistency.

## Phase 1: Environment & Simulator Calibration Gate
1. Verify `a100-cs577` training `.venv` (`torch 2.11+cu128`, `lerobot 0.4.4`, `transformers 4.57.6`) passes GPU BF16 forward/backward smoke test.
2. Verify Isaac Sim 6.2.0 + Isaac Lab v3.0.0 headless camera rendering on A100 (`580.196.07` native Vulkan/EGL):
   - Scripted expert (`seeds 251201 251202`): must score `2/2` and match `initial_camera_pose_xyzw` in `runs/shutter/evaluation/paired-20/expert-control.jsonl` within `1e-5`.
   - Baseline `step-00010000` (`single`, 10 Euler steps) on `dev-20` (`251201–251220`): verify A100 closed-loop parity against local 3090 baseline (`12/20` valid photos).

## Phase 2: Profiling & `dev-20` Selection Gate (`251201–251220`, Before Touching `test-80`)
1. Profile `single` and `haf` at microbatches `4, 8, 16` (`--profile-warmup 5 --profile-steps 16`) on idle A100. Compute `T_BASE_A100` (10k single-stage optimizer wall-clock seconds).
2. Run **30-Step Single-Stage Inference Control** (`step-00010000`, `--num-steps 30`) on `dev-20`.
3. Train two Seed-17 HAF candidates for `10,000` steps (`milestones: 3500 5000 7500 10000` + `T_BASE_A100`):
   - `haf_vanilla_s17`: `--arch haf` (clean teacher cache, `3:2:1` natural cumulative loss, `--stage-loss-reduction mean`).
   - `haf_reg_s17`: `--arch haf --cache-noise-std 0.03 --cache-dropout 0.10 --channel-reweight` (cascaded conditioning regularization + `1:1:1` physical channel balance).
   - **Stage 2B SmolVLA-Adapted Fix (`haf_v2_s17`, and conditional `haf_v2_cnoise_s17`):** `--arch haf --stage-loss-reduction sum --cross-stage-attn causal --stage-heads` (plus optional `--cache-noise-std 0.015` if C1 does not already match/beat single). Stage 2A diagnostics showed both `haf_vanilla_s17` and `haf_reg_s17` scored `12/20` on `dev-20` vs `14/20` (`3090_steps10`) because non-causal cross-stage teacher caches exposed clamped episode-tail actions, `mean` stage reduction starved Stage-3 gripper supervision to `0.33x`, and a single shared `action_out_proj` + Layer-0-only `stage_emb` fought across odd VLM cross-attention layers up to Layer 15. Also train and evaluate A100 `single_s17` on `dev-20` as the same-hardware reference.
4. Evaluate all `dev-20` candidates (`251201–251220`), lock the winning configuration (`dev20_selection.json`), and never tune on `test-80`.

## Phase 3: Multi-Seed Replication & Causal Mechanism Ablations (10,000 Steps Each)
1. **Naive Single-Stage SmolVLA (3 seeds):** `single_s17`, `single_s18`, `single_s19` (`--arch single`).
2. **Locked HAF-SmolVLA (3 seeds):** `haf_locked_s17` (from Phase 2), `haf_locked_s18`, `haf_locked_s19` (`--milestone-seconds $T_BASE_A100`).
3. **Mechanism Ablation A (`haf_full_s17`):** `--arch haf_full --seed 17` (`20D -> 20D -> 20D` unmasked 3-stage, same 32 NFE & KV caches -> isolates spatial-to-contact **mask hierarchy**).
4. **Mechanism Ablation B (`haf_nocache_s17`):** `--arch haf_nocache --seed 17` (cumulative `[6D, 18D, 20D]` masks, cross-stage KV cache disabled -> isolates **cross-stage clean-plan conditioning**).

## Phase 4: Locked `test-80` / `test-40` Evaluation, Idle Latency Benchmark, & Statistical Proof
1. Evaluate locked primary 3-seed policies at `step-00010000` on full `test-80` (`252001–252080`):
   - `single_s{17,18,19}` (10 steps) vs `haf_locked_s{17,18,19}` (`3×10` steps + `2` clean encodes) -> **240 paired rollouts per method**.
2. Due to 8-core CPU physics saturation under 4-shard Isaac Sim (`>90s/seed` at `4` shards vs `~47–54 min / 80 seeds` at `2` shards) and the 25h A100 lease window, evaluate the Seed-17 mechanism ablations and compute/budget controls with `--eval-shards 2` in priority order on the **locked contiguous 40-seed prefix `test-40` (`252001–252040`)**, computing paired summaries immediately after each completed policy:
   - `haf_full_s17` and `haf_nocache_s17` (causal mechanism ablations).
   - `single_s17 --num-steps 30` (30-step inference control).
   - `haf_locked_s17` at `budget_matched` milestone (equal training wall-clock control).
2. Dedicated single-process idle-GPU latency benchmark (10 warmup + 100 timed chunks) comparing `single (10)`, `single (30)`, and `haf (3×10+2)` against the `0.800 s` 20 Hz chunk horizon.
3. Aggregate with `aggregate_paired.py`: per-seed & pooled paired bootstrap 95% CIs, exact two-sided McNemar p-values, seed-level mean ± SD, contact aim/roll errors, failure decomposition (`off_aim`, `tilted`, `timeout`, `dropped`), and cross-stage revision norms (`pos_s1_s2_m`, `pos_s2_s3_m`, `rot_s2_s3_frob`).
4. Sync all milestone weights (`trainable.safetensors`), metrics, and rollout JSONL logs via `./sync_backup.sh --push-git`.
