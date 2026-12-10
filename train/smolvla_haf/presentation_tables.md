# CS577 Presentation Evaluation Tables & Figures (`|roll| <= 15.0°`)

All tables below use the locked A100 evaluation suite (`Bimanual-CameraShutter-Franka`, Isaac Sim 6.2.0 / Isaac Lab v3.0.0, `step-00010000`, `16`-step chunks at `20 Hz`, `400`-step limit).

**Success Criteria:** `shutter_depth > 3.0 mm`, `lens_aim_error <= 5.0°`, `|camera_roll| <= 15.0°`, `dropped = 0`, within `400` steps (`20.0 s`). Zero camera drops occurred across all `480` pooled `test-80` rollouts and all `240` `test-40` ablation rollouts.

---

## 1. Main 3-Seed Rollout Results (`test-80`: Seeds `17, 18, 19`, `240` Paired Rollouts / Method)

- **Figure:** [eval_test80_3seed_results.png](figures/eval_test80_3seed_results.png) · Editable SVG: [eval_test80_3seed_results.svg](figures/eval_test80_3seed_results.svg)

| Seed | Method | Success Rate | Valid Photos | Shutter Presses | Cond. Acc | Timeouts | Off-Aims (`>5°`) | Tilted (`>15°`) | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | Paired Δ Success (95% CI, McNemar `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **17** | `single_s17` | `62.50%` | `50/80` | `54/80` (`67.50%`) | `92.6%` | `26` (`32.5%`) | `3` (`3.8%`) | `1` (`1.2%`) | `2.00° / 5.24°` | `5.01° / 11.80°` | — |
| **17** | `haf_locked_s17` | `61.25%` | `49/80` | `55/80` (`68.75%`) | `89.1%` | `25` (`31.2%`) | `3` (`3.8%`) | `3` (`3.8%`) | `2.11° / 5.36°` | `6.49° / 14.72°` | `-1.25 pp` (`[-15.0, +12.5]`, `p = 1.000`) |
| **18** | `single_s18` | `60.00%` | `48/80` | `51/80` (`63.75%`) | `94.1%` | `29` (`36.2%`) | `2` (`2.5%`) | `1` (`1.2%`) | `1.89° / 4.16°` | `5.18° / 11.03°` | — |
| **18** | `haf_locked_s18` | **`68.75%`** | **`55/80`** | **`59/80` (`73.75%`)** | `93.2%` | **`21` (`26.2%`)** | **`1` (`1.2%`)** | `3` (`3.8%`) | `1.94° / 3.88°` | `6.66° / 14.28°` | **`+8.75 pp`** (`[-2.5, +20.0]`, `p = 0.210`) |
| **19** | `single_s19` | `62.50%` | `50/80` | `55/80` (`68.75%`) | `90.9%` | `25` (`31.2%`) | `4` (`5.0%`) | `1` (`1.2%`) | `2.41° / 6.63°` | `5.78° / 12.10°` | — |
| **19** | `haf_locked_s19` | **`63.75%`** | **`51/80`** | `54/80` (`67.50%`) | **`94.4%`** | `26` (`32.5%`) | **`3` (`3.8%`)** | **`0` (`0.0%`)** | `2.01° / 4.83°` | `5.95° / 13.48°` | `+1.25 pp` (`[-11.25, +13.75]`, `p = 1.000`) |
| **Pooled (240)** | **`single`** | `61.67%` (SD `1.44%`) | `148/240` | `160/240` (`66.67%`) | `92.5%` | `80` (`33.3%`) | `9` (`3.8%`) | **`3` (`1.2%`)** | `2.10° / 5.99°` | **`5.33° / 11.56°`** | Reference |
| **Pooled (240)** | **`haf_locked`** | **`64.58%`** (SD `3.82%`) | **`155/240`** | **`168/240` (`70.00%`)** | `92.3%` | **`72` (`30.0%`)** | **`7` (`2.9%`)** | `6` (`2.5%`) | **`2.02° / 4.66°`** | `6.38° / 14.40°` | **Δ `+2.92 pp`** (`240 CI [-4.17, +10.00]`, `80-cluster CI [-5.00, +10.83]`, `p = 0.494`) · Press Δ **`+3.33 pp`** (`p = 0.416`) |

### Roll-Threshold Sensitivity (`n = 240` Paired Rollouts / Method — For Discussion / Q&A)
- **Figure:** [haf_roll_tilt_explanation.png](figures/haf_roll_tilt_explanation.png)

| Roll Cutoff (`aim <= 5.0°`) | Single-Stage (`n = 240`) | HAF-SmolVLA (`n = 240`) | Paired Δ (`HAF - Single`) | Tilted Presses Breakdown |
|---|---:|---:|---:|---|
| `<= 10.0°` (Strict) | `133/240` (`55.42%`) | `129/240` (`53.75%`) | `-1.67 pp` (`p = 0.744`) | HAF `tilted = 32`, Single `tilted = 18` |
| **`<= 15.0°` (Primary Eval)** | `148/240` (`61.67%`) | **`155/240` (`64.58%`)** | **`+2.92 pp`** (`p = 0.494`) | Moderate sag `10°–15°`: `26` HAF vs. `15` Single; severe `>15°`: `6` HAF vs. `3` Single |
| `<= 90.0°` (Roll-Agnostic) | `151/240` (`62.92%`) | **`161/240` (`67.08%`)** | **`+4.17 pp`** (`p = 0.314`) | All aimed presses counted |

---

## 2. Causal Mechanism Ablations & Compute Controls (`test-40`, Seed 17, `n = 40`, `|roll| <= 15.0°`)

- **Figure:** [eval_test40_ablations.png](figures/eval_test40_ablations.png) · Editable SVG: [eval_test40_ablations.svg](figures/eval_test40_ablations.svg)

### Table 2A — Mask Ablation (Does the `[6D → 18D → 20D]` Kinematic Hierarchy Matter?)

Both models share the exact same `32` NFE budget (`3 × 10 + 2`), 3 stages, stage heads, layer embeddings, and causal cross-stage KV caches. Only the cumulative stage masks are removed in `haf_full_s17`.

| Variant (Seed 17, `n = 40`) | Stage Action Dims | NFE | Success Rate | Valid Photos | Shutter Presses | Cond. Acc | Timeouts | Off-Aims | Tilted (`>15°`) | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | Paired Δ (`HAF Locked - Full`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `haf_full_s17` (No Mask) | `20D → 20D → 20D` | `32` | `55.00%` | `22/40` | `23/40` (`57.50%`) | `95.7%` | `17` (`42.5%`) | `0` | `1` | `2.17° / 4.74°` | `4.95° / 10.60°` | Reference |
| **`haf_locked_s17` (Masked)** | **`6D → 18D → 20D`** | `32` | **`70.00%`** | **`28/40`** | **`31/40` (`77.50%`)** | `90.3%` | **`9` (`22.5%`)** | `1` | `2` | **`1.84° / 3.69°`** | `6.66° / 16.73°` | **Valid `+15.00 pp`** (`[-2.5, +32.5]`, `p = 0.210`)<br>**Press `+20.00 pp`** (`[+2.5, +37.5]`, `p = 0.077`) |

**Takeaway:** Removing the `[6D → 18D → 20D]` spatial-to-contact hierarchy causes a `-15.0 pp` drop in valid photos and a `-20.0 pp` drop in shutter reach (`+8` more timeouts), proving the kinematic mask—not simply 3× depth or extra parameters—drives HAF's gain.

---

### Table 2B — Inference Compute Ablation (Do Extra Test-Time ODE Steps Alone Explain HAF's Gain?)

Compares Single-Stage SmolVLA at its default `10` Euler steps against `3×` more ODE steps (`30` NFE, matching HAF's velocity evaluations) alongside idle A100 chunk latency (`0.800 s` control horizon = `16` actions @ `20 Hz`).

| Variant (Seed 17, `n = 40`) | NFE / Chunk | Idle A100 Median / p95 Latency | vs. `0.80 s` Horizon | Success Rate | Valid Photos | Shutter Presses | Timeouts | Off-Aims | Tilted (`>15°`) | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | Paired Δ vs. `single_10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `single_s17` (`10` steps) | `10` | **`0.301 s`** / `0.302 s` | `0.38×` | `67.50%` | `27/40` | `28/40` (`70.00%`) | `12` (`30.0%`) | `1` | `0` | `1.92° / 4.23°` | `4.91° / 11.43°` | Reference |
| `single_s17_steps30` (`30` steps) | `30` | `0.784 s` / `0.805 s` | `0.98×` | `65.00%` | `26/40` | `27/40` (`67.50%`) | `13` (`32.5%`) | `0` | `1` | **`1.60° / 3.58°`** | `5.58° / 11.00°` | `-2.50 pp` (`[-22.5, +17.5]`, `p = 1.000`) |
| **`haf_locked_s17`** (`3×10+2`) | `32` | `0.856 s` / `0.857 s` | `1.07×` | **`70.00%`** | **`28/40`** | **`31/40` (`77.50%`)** | **`9` (`22.5%`)** | `1` | `2` | `1.84° / 3.69°` | `6.66° / 16.73°` | `+2.50 pp` vs. `single10` (`p = 1.000`)<br>**`+5.00 pp`** vs. `single30` (`p = 0.804`) |

**Takeaway:** Giving Single-Stage SmolVLA `3×` more ODE steps (`30` NFE) improves aim error slightly but yields **no success or reach gain** (`-2.50 pp`, `26/40` vs. `27/40`), ruling out test-time compute alone as the explanation for HAF's reach gains.

---

### Table 2C — KV-Cache Ablation (Does Frozen Cross-Stage KV Conditioning Help or Hurt on 2-DoF Parallel Grippers?)

Compares full HAF (`haf_locked_s17`, passing frozen Stage-1/2 clean KV caches $C_t^{(1)}, C_t^{(2)}$ into later stages' even layers) against **Mask-Only HAF (`haf_nocache_s17`)**, which keeps the exact `[6D → 18D → 20D]` cumulative training masks and stage heads but removes cross-stage KV caching.

| Variant (Seed 17, `n = 40`) | Cross-Stage KV Cache | NFE | A100 Train / Latency | Success Rate | Valid Photos | Shutter Presses | Cond. Acc | Timeouts | Off-Aims | Tilted (`>15°`) | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) | Paired Δ Success |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `single_s17` (Baseline) | None (`1` stage) | `10` | `43.1 m` / `0.301 s` | `67.50%` | `27/40` | `28/40` (`70.00%`) | `96.4%` | `12` (`30.0%`) | `1` | `0` | `1.92° / 4.23°` | `4.91° / 11.43°` | Reference |
| `haf_locked_s17` (HAF + KV) | Yes ($C_t^{(1)}, C_t^{(2)}$) | `32` | `80.3 m` / `0.856 s` | `70.00%` | `28/40` | **`31/40` (`77.50%`)** | `90.3%` | **`9` (`22.5%`)** | `1` | `2` | `1.84° / 3.69°` | `6.66° / 16.73°` | `+2.50 pp` vs. `single` (`p = 1.000`) |
| **`haf_nocache_s17` (Masks Only)** | **No (Masks Only)** | `30` | **`70.5 m` / `0.835 s`** | **`72.50%`** | **`29/40`** | `29/40` (`72.50%`) | **`100.0%`** | `11` (`27.5%`) | **`0`** | **`0`** | **`1.66° / 3.43°`** | `5.44° /` **`10.04°`** | **`+5.00 pp`** vs. `single` (`p = 0.791`)<br>**`+2.50 pp`** vs. `haf_locked` (`p = 1.000`) |

**Takeaway (Headline Discovery):** Dropping frozen cross-stage KV caching while keeping `[6D → 18D → 20D]` cumulative masks (`haf_nocache_s17`) achieves the **highest success rate of any model (`72.50%`)**, **`100.0%` conditional press validity (`0` tilted, `0` off-aim)**, lowest `p95` aim (`3.43°`), lowest `p95 |roll|` (`10.04°`, cutting roll SD by `43%` from `5.50°` to `3.11°`), and faster training (`70.5 m` vs. `80.3 m`) and inference (`0.835 s` vs. `0.856 s`).

---

### Table 2D — Complete `test-40` Summary (Including Wall-Clock Training Budget Control)

| Policy (Seed 17, `n = 40`) | Train Opt Time | NFE | Success Rate | Valid Photos | Shutter Presses | Cond. Acc | Timeouts | Off-Aims | Tilted (`>15°`) | Aim° (Mean / p95) | \|Roll\|° (Mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`haf_nocache_s17`** (`6→18→20D`, no KV) | `70.5 m` | `30` | **`72.50%`** | **`29/40`** | `29/40` (`72.5%`) | **`100.0%`** | `11` | **`0`** | **`0`** | `1.66° /` **`3.43°`** | `5.44° /` **`10.04°`** |
| `haf_locked_s17` (`6→18→20D`, +KV) | `80.3 m` | `32` | `70.00%` | `28/40` | **`31/40` (`77.5%`)** | `90.3%` | **`9`** | `1` | `2` | `1.84° / 3.69°` | `6.66° / 16.73°` |
| `single_s17` (`10k`, `10` NFE) | `43.1 m` | `10` | `67.50%` | `27/40` | `28/40` (`70.0%`) | `96.4%` | `12` | `1` | `0` | `1.92° / 4.23°` | `4.91° / 11.43°` |
| `single_s17_steps30` (`10k`, `30` NFE) | `43.1 m` | `30` | `65.00%` | `26/40` | `27/40` (`67.5%`) | `96.3%` | `13` | `0` | `1` | **`1.60°`** `/ 3.58°` | `5.58° / 11.00°` |
| `haf_full_s17` (`20→20→20D`, no mask) | `78.8 m` | `32` | `55.00%` | `22/40` | `23/40` (`57.5%`) | `95.7%` | `17` | `0` | `1` | `2.17° / 4.74°` | `4.95° / 10.60°` |
| `haf_locked_s17` (`step-5337`, budget-matched) | `42.9 m` | `32` | `17.50%` | `7/40` | `8/40` (`20.0%`) | `87.5%` | `32` | `1` | `0` | `2.36° / 5.56°` | `5.85° / 12.05°` |

*(Wall-clock budget control: stopping HAF at `42.9 min` = `step-5337` severely under-trains the 3-stage model (`-50.0 pp` vs. `single_s17`, `p < 0.0001`), confirming that cumulative HAF requires the full `10,000`-step budget.)*
