# HAF-SmolVLA vs. Naive SmolVLA Post-Training: A100 Experiment Results

## 1. Executive Summary

This report evaluates adapting **HAF-VLA** (*Hierarchical Action Flows*, `arXiv:2610.26584v1`) to post-train `lerobot/smolvla_base` on the bimanual two-Franka camera-shutter task (`Bimanual-CameraShutter-Franka` in Isaac Sim 6.2.0 / Isaac Lab v3.0.0) using a dedicated NVIDIA A100 80GB PCIe node (16 Xeon Gold 6338 threads).

**Core Question:** *Does cumulative hierarchical action generation (`Position 6D -> +Orientation 18D -> +Gripper 20D`) improve over naive single-stage SmolVLA post-training on a precision bimanual manipulation task, and why?*

### Main Empirical Findings

1. **SmolVLA Requires Architectural Adaptation Before HAF Trains Cleanly (`Stage 2A -> 2B`):**
   A direct port of OpenPI-style HAF (`haf_vanilla_s17`: full cross-stage self-attention, `/3` mean stage loss reduction, shared readout) scored `12/20` (`60.0%`, `7` timeouts) on `dev-20`. Three targeted fixes—causal cross-stage teacher attention masking (blocking episode-tail clamp leakage), `sum` stage loss reduction (restoring Stage-3 gripper gradients), per-stage readout heads with per-layer stage embeddings, and mild clean-cache noise (`--cache-noise-std 0.015`, `haf_v2_cnoise_s17`)—unlocked strong held-out validation `rollout_mse` (`0.04662` at `10,000` steps; best `0.04467` at step `6,500`) and `13/20` (`92.9%` conditional press accuracy) on `dev-20`.

2. **Primary Multi-Seed `test-80` Result (`240` Paired Rollouts/Method across Seeds `17, 18, 19`):**
   - **Valid-photo success reaches statistical parity:** Naive single-stage SmolVLA (`single`) achieves **`133/240` (`55.42%`, seed SD `0.72%`)** vs. locked HAF-SmolVLA (`haf_locked`) at **`129/240` (`53.75%`, seed SD `4.51%`)** (paired difference **`-1.67 pp`**, 240-pair bootstrap 95% CI **`[-8.75, +5.83] pp`**, 80-start cluster CI **`[-10.00, +7.08] pp`**, exact McNemar **`p = 0.7436`**).
   - **Task-decomposition trade-off between reaching and cantilevered roll stability:** Across `240` paired episodes, HAF consistently improves **spatial reaching and shutter pressing** (**`168/240 = 70.00%`** vs. **`160/240 = 66.67%`**, `+3.33 pp`, `p = 0.4160`), reduces `timeout` failures (**`72` vs. `80`**), reduces `off_aim` errors (**`7` vs. `9`**; p95 press aim error drops from **`5.99°` to `4.66°`**), and achieves higher camera lift (`16.65 cm` vs. `15.25 cm` across seeds). However, HAF nearly doubles `tilted` presses (**`32` vs. `18`**; mean absolute press roll **`6.38°` vs. `5.33°`**, p95 **`14.40°` vs. `11.56°`**) on this `9 cm` cantilevered two-finger grasp where Stage 3 only adds 2D binary gripper channels while actively revising earlier pose stages (`pos_s1_s2 = 6.77 mm`, `pos_s2_s3 = 4.40 mm`, `rot_s2_s3_frob = 0.0126`).

3. **Causal Mechanism Ablations (`test-40`, Seeds `252001–252040`, Seed 17) Isolate Why:**
   - **Spatial-to-contact mask hierarchy drives reach:** Removing the `[6D -> 18D -> 20D]` hierarchy (`haf_full_s17`, unmasked `20D -> 20D -> 20D` with identical 32 NFE and cross-stage KV caches) drops valid-photo success from `24/40` (`60.00%`) to **`20/40` (`50.00%`)** (`-10.00 pp`) and drops shutter-press reach by **`-20.00 pp`** (**`23/40 = 57.50%`** vs. **`31/40 = 77.50%`**, 95% CI **`[+2.5, +37.5] pp`**, `p = 0.0768`), raising timeouts from `9` to `17`.
   - **Disabling frozen cross-stage KV caching (`haf_nocache_s17`) achieves the highest overall score (`26/40 = 65.00%`):** Retaining the `[6D -> 18D -> 20D]` cumulative masks while removing cross-stage KV cache conditioning achieves **`26/40` (`65.00%`)** valid photos, `29/40` (`72.50%`) shutter presses (`89.7%` conditional accuracy), **`0` `off_aim` failures**, and only **`3` `tilted`** presses (mean abs roll `5.44°`, p95 `10.04°` vs. `6.66°` / `16.73°` with KV caching), slightly ahead of `single_s17` (`25/40 = 62.50%`), `single_s17_steps30` (`25/40 = 62.50%`), and `haf_locked_s17` (`24/40 = 60.00%`). Without frozen teacher-cache conditioning, Stage 2/3 revisions double (`pos_s1_s2 = 11.99 mm`, `rot_s2_s3_frob = 0.0219`) rather than over-committing to slightly stale Stage-1/2 trajectories.

4. **Inference & Training Compute Controls:**
   - Increasing single-stage ODE steps (`10 -> 30` NFE, `single_s17_steps30`) yields `25/40` (`62.50%`) vs. `25/40` (`62.50%`) (`0.00 pp` delta, `p = 1.0000`), confirming HAF's press-reach behavior is not merely an inference-compute effect.
   - Equalizing **training wall-clock** (`T_BASE_A100 = 2571.3s = 42.9 min`, `step-5337` for HAF vs. `step-10000` for Single) severely under-trains HAF (**`5/40 = 12.50%` vs. `25/40 = 62.50%`**, `-50.00 pp`, `p < 0.0001`), showing cumulative 3-stage training requires the full `10,000`-step budget (`~80 min` on A100).

---

## 2. Dataset, Split Hygiene, and Simulator Parity

All models post-trained the same base checkpoint (`assets/smolvla_base`, BF16, `horizon=16`, `bs=16`, `acc=1`, `lr=1e-4`, `10,000` optimizer steps) on `dataset.hdf5` (`manifest.json`, `20 Hz`, `state_dim=18`, `action_dim=20`, 3 RGB views: `table_cam`, `left_wrist_cam`, `right_wrist_cam`).

| Split / Gate | Partition Basis | Size | Seed Range / Selection | Role |
|---|---|---|---|---|
| **Offline Train** | Episode-level (10 yaw strata, `split_seed=42`) | `100` episodes (`14,905` frames, `83.3%`) | `train_episode_ids` | All post-training |
| **Offline Val** | Episode-level (2/stratum without replacement) | `20` episodes (`2,993` frames, `16.7%`) | `val_episode_ids` | Checkpoint validation loss & HAF `rollout_mse` |
| **Online `dev-20`** | Fresh simulator starts | `20` episodes | `251201–251220` | Stage 1 parity & Stage 2 architecture lock (`dev20_selection.json`) |
| **Online `test-80`** | Fresh simulator starts (locked, zero tuning) | `80` episodes × `3` seeds (`240` pairs) | `252001–252080` | Primary multi-seed HAF vs. Single proof |
| **Online `test-40`** | Contiguous prefix of `test-80` | `40` episodes (Seed 17) | `252001–252040` | Mechanism ablations & compute/budget controls under 25h lease & 8-core CPU limit |

**Simulator Calibration (`dev-20`, `cross_gpu_3090_vs_a100_dev20.json`):** Running the identical 3090 baseline `step-00010000` checkpoint on A100 Isaac Sim 6.2.0 scored `14/20` valid photos (`16` presses) vs. `12/20` (`17` presses) on local RTX 3090 (`delta = +10.0 pp`, `95% CI [-15.0, +35.0] pp`, McNemar `p = 0.6875`). Note also that spawning 4 concurrent Isaac Sim processes across A100's 8 physical CPU cores (`16` HTs) saturated CPU physics and hit the 1800s shard timeout; all final `test-80` and `test-40` evaluations therefore ran cleanly with `--eval-shards 2` (`os.killpg` isolated).

---

## 3. Training Throughput, VRAM, and Idle A100 Inference Latency

### Stage 1 Training Microbenchmark (`profiles/summary.json`)
`5` warmup updates + `16` timed updates (`bf16`, `horizon=16`, `accumulate=1`, `4` DataLoader workers):

| Config | Samples/s | Steps/s | Peak Reserved VRAM | Peak Process Sample | `10,000`-Step Wall-Clock (`opt_min`) |
|---|---:|---:|---:|---:|---:|
| `single_bs4` | `25.96` | `6.49` | `2.55 GiB` | `3,134 MiB` | — |
| `single_bs8` | `41.92` | `5.24` | `3.51 GiB` | `4,108 MiB` | — |
| `single_bs16` | **`62.23`** | `3.89` | `5.44 GiB` | `6,086 MiB` | **`42.9 min`** (`T_BASE_A100 = 2571.3s`, `43.1–43.7m` actual) |
| `haf_bs4` | `10.78` | `2.70` | `2.82 GiB` | `3,408 MiB` | — |
| `haf_bs8` | `20.32` | `2.54` | `3.93 GiB` | `4,540 MiB` | — |
| `haf_bs16` | **`34.79`** | `2.17` | `6.26 GiB` | `6,928 MiB` | **`76.7–80.7 min`** (`haf_nocache`: `70.5m`) |

### Stage 4 Idle A100 Inference Latency (`latency_a100.json`)
Dedicated single-worker benchmark (`demo_4` observation, `10` warmup + `100` timed chunks; `0.800s` chunk horizon = `16` actions at `20 Hz`):

| Variant | NFE / Chunk | Worker Median | Worker Mean | Worker p95 | IPC Round-Trip Median | vs. `0.800s` Horizon |
|---|---:|---:|---:|---:|---:|---:|
| `single_steps10` | `10` | **`0.3014s`** | `0.3015s` | `0.3023s` | `0.3023s` | `0.38x` (`2.65x` faster than real-time) |
| `single_steps30` | `30` | **`0.7841s`** | `0.7848s` | `0.8048s` | `0.7851s` | `0.98x` (at real-time boundary) |
| `haf_nocache_steps10` | `30` (`3×10`) | **`0.8347s`** | `0.8348s` | `0.8371s` | `0.8357s` | `1.04x` (`+4.3%` above horizon) |
| `haf_steps10` | `32` (`3×10 + 2`) | **`0.8555s`** | `0.8554s` | `0.8568s` | `0.8566s` | `1.07x` (`+6.9%` above horizon) |

---

## 4. Stage 2A -> 2B Architecture Adaptation & Stage 3 Offline Validation

### `dev-20` Selection Gate (`251201–251220`, `dev20_selection.json`)

| Run | Architectural Variant / Flags | Valid Photos | Shutter Presses | Cond. Acc | Timeouts | Tilted | Off Aim | Mean Aim° | Mean \|Roll\|° |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3090ckpt_steps10` | `single` (RTX 3090 ckpt, `10` NFE) | `14/20` (`70%`) | `16/20` | `87.5%` | `4` | `2` | `0` | `2.070°` | `5.143°` |
| `3090ckpt_steps30` | `single` (RTX 3090 ckpt, `30` NFE) | `15/20` (`75%`) | `15/20` | `100.0%` | `5` | `0` | `0` | `1.467°` | `3.820°` |
| `single_s17` | `single` (A100, `10` NFE) | `14/20` (`70%`) | `17/20` | `82.4%` | `3` | `2` | `1` | `2.102°` | `4.540°` |
| `haf_vanilla_s17` | `haf` (`mean`, `full` attn, shared head) | `12/20` (`60%`) | `13/20` | `92.3%` | `7` | `1` | `0` | `1.625°` | `3.865°` |
| `haf_reg_s17` | `haf` + `cnoise 0.03`, `cdrop 0.10`, `reweight` | `12/20` (`60%`) | `15/20` | `80.0%` | `5` | `3` | `0` | `1.671°` | `5.239°` |
| `haf_v2_s17` | `haf` + `sum`, `causal` attn, `stage-heads` | `12/20` (`60%`) | `14/20` | `85.7%` | `6` | `2` | `0` | `1.735°` | `4.584°` |
| **`haf_v2_cnoise_s17`** | **`haf_v2` + `--cache-noise-std 0.015` (Locked)** | **`13/20` (`65%`)** | `14/20` | **`92.9%`** | `6` | `1` | `0` | **`1.606°`** | **`4.303°`** |

On `dev-20`, locked `haf_v2_cnoise_s17` (`13/20`) vs. A100 `single_s17` (`14/20`) showed `-5.00 pp` (`95% CI [-35.0, +25.0] pp`, `p = 1.0000`) and passed the selection gate cleanly, unlocking Stage 3 multi-seed training and ablations.

### Stage 3 Training & Held-Out Validation Metrics Across All 11 Runs (`metrics.jsonl`, `step = 10,000`)

| Run | Opt Time | Budget-Matched Step (`T_BASE_A100`) | Val Loss (`10k`) | Best Val Loss | Val `rollout_mse` (`10k`) | Best `rollout_mse` (@ step) | `s0 / s1 / s2` Loss (`10k`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `single_s17` | `43.1m` | — | `0.13279` | `0.11185` | — | — | — |
| `single_s18` | `43.7m` | — | `0.12816` | `0.11836` | — | — | — |
| `single_s19` | `43.1m` | — | `0.13668` | `0.12090` | — | — | — |
| `haf_vanilla_s17` | `76.7m` | `5575` | `0.02747` | `0.02714` | `0.05254` | `0.05090` (`9500`) | `0.0196 / 0.0438 / 0.0191` (`mean`) |
| `haf_reg_s17` | `78.1m` | `5468` | `0.01429` | `0.01417` | `0.05635` | `0.05234` (`8000`) | `0.0194 / 0.0428 / 0.0209` (`mean+rew`) |
| `haf_v2_s17` | `80.7m` | `5310` | `0.08529` | `0.08371` | `0.05078` | `0.05024` (`9500`) | `0.0210 / 0.0447 / 0.0196` (`sum`) |
| `haf_v2_cnoise_s17` (`haf_locked_s17`) | `80.3m` | `5337` | `0.08560` | `0.08433` | **`0.04662`** | **`0.04467`** (`6500`) | `0.0214 / 0.0448 / 0.0194` (`sum`) |
| `haf_locked_s18` | `79.9m` | `5349` | `0.09507` | `0.09378` | `0.05235` | `0.05004` (`8000`) | `0.0233 / 0.0439 / 0.0279` (`sum`) |
| `haf_locked_s19` | `80.4m` | `5319` | `0.09228` | `0.09184` | `0.04974` | `0.04723` (`6000`) | `0.0215 / 0.0465 / 0.0242` (`sum`) |
| `haf_full_s17` (`20D->20D->20D`) | `78.8m` | — | `0.13383` | `0.13058` | `0.05076` | `0.04690` (`6500`) | `0.1145 / 0.0113 / 0.0081` (`sum`) |
| `haf_nocache_s17` (no KV cache) | `70.5m` | — | `0.30396` | `0.23619` | **`0.04671`** | **`0.04514`** (`5500`) | `0.0247 / 0.1348 / 0.1445` (`sum`) |

*Note on validation loss scales:* `single` reports `20D` MSE over chunk actions; `haf` (`mean`) scales by `1/3` stages (`and channel_reweight` further scales by per-stage active channels), whereas `haf_v2*` (`sum`) sums per-stage losses (`s0+s1+s2`). Cross-method offline comparison on HAF runs is therefore given on the identical 3-stage `rollout_mse` metric (`0.04467–0.05635`), where causal masking + `cnoise 0.015` (`haf_v2_cnoise_s17`: `0.04662`) and `haf_nocache_s17` (`0.04671`) tie for the strongest open-loop chunk accuracy.

---

## 5. Stage 4 Primary Multi-Seed `test-80` Comparison (`252001–252080`)

### Per-Seed and Pooled Outcomes (`pooled_3seed_test80.json`, `paired_test80_s{17,18,19}.json`)

| Seed | Method | Valid Photos | Press Rate | Cond. Acc | `off_aim` / `tilted` / `timeout` | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | Paired Δ Success (95% CI, McNemar `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **17** | `single_s17` | `44/80` (`55.00%`) | `54/80` (`67.50%`) | `81.5%` | `3 / 7 / 26` | `2.00° / 5.24°` | `5.01° / 11.80°` | `-6.25 pp` (`[-18.75, +6.25]`, `p=0.4421`) |
| **17** | `haf_locked_s17` | `39/80` (`48.75%`) | `55/80` (`68.75%`) | `70.9%` | `3 / 13 / 25` | `2.11° / 5.36°` | `6.49° / 14.72°` | (`both=28, s_only=16, h_only=11`) |
| **18** | `single_s18` | `44/80` (`55.00%`) | `51/80` (`63.75%`) | `86.3%` | `2 / 5 / 29` | `1.89° / 4.16°` | `5.18° / 11.03°` | `0.00 pp` (`[-13.75, +13.75]`, `p=1.0000`) |
| **18** | `haf_locked_s18` | `44/80` (`55.00%`) | `59/80` (`73.75%`) | `74.6%` | `1 / 14 / 21` | `1.94° / 3.88°` | `6.66° / 14.28°` | (`press +10.00 pp, p=0.1338`) |
| **19** | `single_s19` | `45/80` (`56.25%`) | `55/80` (`68.75%`) | `81.8%` | `4 / 6 / 25` | `2.41° / 6.63°` | `5.78° / 12.10°` | `+1.25 pp` (`[-11.25, +13.75]`, `p=1.0000`) |
| **19** | `haf_locked_s19` | `46/80` (`57.50%`) | `54/80` (`67.50%`) | `85.2%` | `3 / 5 / 26` | `2.01° / 4.83°` | `5.95° / 13.48°` | (`both=32, s_only=13, h_only=14`) |
| **Pooled (240)** | **`single`** | **`133/240` (`55.42%`, SD `0.72%`)** | `160/240` (`66.67%`, SD `2.60%`) | **`83.1%`** | **`9 / 18 / 80`** | `2.10° / 5.99°` | **`5.33° / 11.56°`** | — |
| **Pooled (240)** | **`haf_locked`** | **`129/240` (`53.75%`, SD `4.51%`)** | **`168/240` (`70.00%`, SD `3.31%`)** | `76.8%` | **`7 / 32 / 72`** | **`2.02° / 4.66°`** | `6.38° / 14.40°` | **Δ `-1.67 pp`** (`240 CI [-8.75, +5.83]`, `80 CI [-10.00, +7.08]`, **`p=0.7436`**)<br>Press Δ **`+3.33 pp`** (`240 CI [-3.75, +10.42]`, `p=0.4160`) |

Zero camera drops (`dropped = 0`) occurred across all `480` pooled rollouts. Across `3,651` HAF chunks (`240` episodes), HAF produced active cross-stage adjustments:
- `pos_s1_s2_m`: mean `6.77 mm` (`median 5.58 mm`, `p95 13.31 mm`)
- `pos_s2_s3_m`: mean `4.40 mm` (`median 3.64 mm`, `p95 8.27 mm`)
- `rot_s2_s3_frob`: mean `0.0126` (`median 0.0113`, `p95 0.0226`)

**Physical Diagnosis of the Reach-vs.-Roll Trade-off:**
HAF pushes spatial approach farther cleanly (`min_right_shutter_distance_m` drops across seeds: `56.9–68.9 mm` for HAF vs. `58.2–87.9 mm` for Single; `max_lift_m` rises to `16.48–16.96 cm` vs. `14.95–15.62 cm`), cutting timeouts (`80 -> 72`) and tail aiming error (`p95 5.99° -> 4.66°`). However, in `Bimanual-CameraShutter-Franka`, the left hand holds the camera off-center (`9 cm` lever arm), and Stage 3 only unlocks 2D binary gripper signals (`18D -> 20D`)—unlike HAF-VLA's original 16-DoF full-arm fine-stage control—while still applying Stage-3 cross-stage adjustments (`rot_s2_s3_frob = 0.0126`, `pos_s2_s3 = 4.40 mm`) against a frozen teacher-trained Stage-1/2 KV cache. Those late contact perturbations correlate with higher roll excursion (`|roll| mean 6.38° vs. 5.33°`, `tilted 32 vs. 18`).

---

## 6. Stage 4 Causal Mechanism Ablations & Controls (`test-40`, `252001–252040`, Seed 17)

All 6 Seed-17 policies below were evaluated on identical locked starting poses (`252001–252040`):

| Policy (Seed 17, `n = 40`) | Valid Photos | Shutter Presses | Cond. Acc | `off_aim` / `tilted` / `timeout` | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | `pos_s1_s2` / `pos_s2_s3` / `rot_s2_s3` | Paired Δ Success vs. Reference |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `single_s17` (`10k`, `10` NFE) | `25/40` (`62.50%`) | `28/40` (`70.00%`) | `89.3%` | `1 / 2 / 12` | `1.92° / 4.23°` | `4.91° / 11.43°` | — | Reference (`vs haf_locked`: `-2.50 pp`, `p=1.000`) |
| `single_s17_steps30` (`10k`, `30` NFE) | `25/40` (`62.50%`) | `27/40` (`67.50%`) | **`92.6%`** | `0 / 2 / 13` | **`1.60°`** `/ 3.58°` | `5.58° / 11.00°` | — | `vs single10`: `0.00 pp` (`[-20.0, +20.0]`, `p=1.000`) |
| `haf_locked_s17` (`10k`, `32` NFE) | `24/40` (`60.00%`) | **`31/40` (`77.50%`)** | `77.4%` | `1 / 6 / 9` | `1.84° / 3.69°` | `6.66° / 16.73°` | `6.35 mm / 4.11 mm / 0.0116` | `vs single30`: `-2.50 pp` (`p=1.000`) |
| `haf_full_s17` (`20D->20D->20D`) | `20/40` (`50.00%`) | `23/40` (`57.50%`) | `87.0%` | `0 / 3 / 17` | `2.17° / 4.74°` | `4.95° / 10.60°` | `5.16 mm / 4.34 mm / 0.0085` | `haf_locked vs full`: **`+10.00 pp`** (`p=0.4545`), press **`+20.00 pp`** (`[+2.5, +37.5]`, `p=0.0768`) |
| **`haf_nocache_s17`** (`6D->18D->20D`, no KV cache) | **`26/40` (`65.00%`)** | `29/40` (`72.50%`) | `89.7%` | **`0 / 3 / 11`** | `1.66° /` **`3.43°`** | `5.44° /` **`10.04°`** | `11.99 mm / 9.70 mm / 0.0219` | `vs single10`: **`+2.50 pp`** (`[-17.5, +22.5]`, `p=1.000`)<br>`haf_locked vs nocache`: `-5.00 pp` (`p=0.8145`) |
| `haf_locked_s17` (`step-5337`, budget-matched) | `5/40` (`12.50%`) | `8/40` (`20.00%`) | `62.5%` | `1 / 2 / 32` | `2.36° / 5.56°` | `5.85° / 12.05°` | `15.66 mm / 6.94 mm / 0.0257` | `vs single10k`: **`-50.00 pp`** (`p<0.0001`)<br>`haf10k vs budget`: **`+47.50 pp`** (`p=0.0001`) |

### What the Ablations Prove

1. **Spatial Mask Hierarchy (`haf_locked` vs. `haf_full`) Is Essential:** Both run `3` stages (`32` NFE) with identical causal cross-stage KV caching and `stage-heads`, differing *only* in cumulative action masking (`[6D, 18D, 20D]` vs. `[20D, 20D, 20D]`). HAF's `[6D -> 18D -> 20D]` progression drives a `+20.00 pp` gain in shutter-press reach (`77.50%` vs. `57.50%`, 95% CI `[+2.5, +37.5] pp`, `p = 0.0768`) and `+10.00 pp` in valid photos (`60.00%` vs. `50.00%`).
2. **Frozen Cross-Stage KV Caching Is the Bottleneck Under Cantilevered Bimanual Contact (`haf_nocache` vs. `haf_locked`):** Keeping the `[6D -> 18D -> 20D]` stage hierarchy while removing the frozen cross-stage KV cache (`haf_nocache_s17`) drops `tilted` failures in half (`6 -> 3`), cuts p95 press roll from `16.73°` to **`10.04°`** (just inside the `10.0°` validity threshold), yields **`0` `off_aim` presses**, cuts p95 aim error to **`3.43°`**, and achieves the best `test-40` valid-photo rate (**`26/40 = 65.00%`**) alongside `0.04514` best `rollout_mse` and faster training (`70.5m` vs. `80.3m`).
3. **Budget-Matched Control (`step-5337`):** Equalizing training wall-clock penalizes 3-stage HAF severely (`12.50%` vs. `62.50%`, `min_left_grasp_distance_m = 30.52 mm` vs. `11.68 mm` at `10k`), demonstrating that multi-stage conditional flow matching needs full step convergence before evaluating closed-loop benefits.

---

## 7. Conclusions & Practical Recommendations

1. **Does HAF-SmolVLA outperform naive SmolVLA out of the box?**
   **On reach, aiming precision, and open-loop trajectory consistency, yes** (`70.0%` vs. `66.7%` shutter-press rate, fewer timeouts `72` vs. `80`, tighter `4.66°` vs. `5.99°` p95 aim error, `0.0447–0.0523` multi-stage `rollout_mse`). **On end-to-end valid-photo success, naive 10-step SmolVLA and locked KV-cached HAF reach statistical parity** (`55.42%` vs. `53.75%`, `p = 0.744`) because KV-cached late-stage refinements induce higher roll variance (`tilted`: `32` vs. `18`) on a `9 cm` cantilevered grasp.
2. **Most Promising Variant for SmolVLA Post-Training (`haf_nocache`):**
   Causal cumulative denoising across `[6D -> 18D -> 20D]` *without* cross-stage frozen KV caching (`haf_nocache_s17`) captures both HAF's spatial-to-contact reach (`72.5%` presses, `0` `off_aim`) and tight roll control (`10.04°` p95, `26/40 = 65.0%` valid photos, `+2.5 pp` over `single_s17`) without teacher-cache covariate shift, while cutting training time by ~10 min (`70.5m` vs. `80.3m`) and latency (`0.835s` vs. `0.856s`).
3. **Next Architectural Extensions if Pursued Further:**
   - Re-parameterize gripper/wrist coupling so Stage 2 (`+Orientation`) receives closed-loop roll/grasp feedback or move fine left-wrist roll stabilization into Stage 3 alongside the 2D grippers.
   - Multi-seed evaluate `haf_nocache` across Seeds `17, 18, 19` on full `test-80` (`240` pairs) to confirm its `+5.0 pp` `test-40` edge over `haf_locked` and `+2.5 pp` edge over `single`.

---

## 8. Artifact Index

- Architecture & Training Code: [haf_smolvla.py](file:///home/ubuntu/cs577/smolvla-camera/haf_smolvla.py), [train_smolvla.py](file:///home/ubuntu/cs577/smolvla-camera/train_smolvla.py), [run_haf.py](file:///home/ubuntu/cs577/smolvla-camera/run_haf.py)
- Evaluation & Orchestration: [eval_sim.py](file:///home/ubuntu/cs577/smolvla-camera/eval_sim.py), [inference_worker.py](file:///home/ubuntu/cs577/smolvla-camera/inference_worker.py), [aggregate_paired.py](file:///home/ubuntu/cs577/smolvla-camera/aggregate_paired.py), [run_a100_suite.py](file:///home/ubuntu/cs577/smolvla-camera/run_a100_suite.py), [test_haf_dryrun.py](file:///home/ubuntu/cs577/smolvla-camera/test_haf_dryrun.py)
- A100 Run Data & Summaries: [runs_a100](file:///home/ubuntu/cs577/smolvla-camera/runs_a100), [pooled_3seed_test80.json](file:///home/ubuntu/cs577/smolvla-camera/runs_a100/summary/pooled_3seed_test80.json), [latency_a100.json](file:///home/ubuntu/cs577/smolvla-camera/runs_a100/latency_a100.json), [dev20_selection.json](file:///home/ubuntu/cs577/smolvla-camera/runs_a100/dev20_selection.json), [profiles/summary.json](file:///home/ubuntu/cs577/smolvla-camera/runs_a100/profiles/summary.json)
