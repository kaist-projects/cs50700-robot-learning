# Closed-Loop HAF-SmolVLA Rollout Demonstrations (`10` Success + `10` Failure)

Policy: `haf_locked_s17` (`step-00010000`, `10` Euler flow steps, `16`-step chunks at `20 Hz`).
Criteria: `shutter_depth > 3.0 mm`, `lens_aim_error <= 5.0°`, `|camera_roll| <= 15.0°`, within `400` steps.

Open [`index.html`](index.html) locally in a browser for an interactive side-by-side player with `0.25× / 0.5× / 1×` speed controls and jump-to-final-1.5s buttons, or click any `.mp4` below.

## 10 Successful Rollouts

| # | Seed | Steps | Max Depth | Press Aim | Press Roll | Video | Terminal Frame |
|---:|---:|---:|---:|---:|---:|---|---|
| 01 | `252053` | 145 | `3.21 mm` | `2.48°` | `+8.72°` | [success_01_seed252053_success.mp4](success_01_seed252053_success.mp4) | [success_01_seed252053_success_poster.jpg](success_01_seed252053_success_poster.jpg) |
| 02 | `252014` | 151 | `3.76 mm` | `1.26°` | `+1.77°` | [success_02_seed252014_success.mp4](success_02_seed252014_success.mp4) | [success_02_seed252014_success_poster.jpg](success_02_seed252014_success_poster.jpg) |
| 03 | `252016` | 183 | `3.68 mm` | `1.90°` | `+1.38°` | [success_03_seed252016_success.mp4](success_03_seed252016_success.mp4) | [success_03_seed252016_success_poster.jpg](success_03_seed252016_success_poster.jpg) |
| 04 | `252042` | 153 | `3.04 mm` | `1.26°` | `+10.48°` | [success_04_seed252042_success.mp4](success_04_seed252042_success.mp4) | [success_04_seed252042_success_poster.jpg](success_04_seed252042_success_poster.jpg) |
| 05 | `252024` | 166 | `3.16 mm` | `1.06°` | `+6.57°` | [success_05_seed252024_success.mp4](success_05_seed252024_success.mp4) | [success_05_seed252024_success_poster.jpg](success_05_seed252024_success_poster.jpg) |
| 06 | `252026` | 168 | `3.08 mm` | `1.95°` | `+6.75°` | [success_06_seed252026_success.mp4](success_06_seed252026_success.mp4) | [success_06_seed252026_success_poster.jpg](success_06_seed252026_success_poster.jpg) |
| 07 | `252079` | 164 | `3.07 mm` | `3.38°` | `+8.86°` | [success_07_seed252079_success.mp4](success_07_seed252079_success.mp4) | [success_07_seed252079_success_poster.jpg](success_07_seed252079_success_poster.jpg) |
| 08 | `252006` | 150 | `3.08 mm` | `0.54°` | `+6.50°` | [success_08_seed252006_success.mp4](success_08_seed252006_success.mp4) | [success_08_seed252006_success_poster.jpg](success_08_seed252006_success_poster.jpg) |
| 09 | `252077` | 218 | `3.63 mm` | `2.30°` | `+5.20°` | [success_09_seed252077_success.mp4](success_09_seed252077_success.mp4) | [success_09_seed252077_success_poster.jpg](success_09_seed252077_success_poster.jpg) |
| 10 | `252002` | 155 | `3.68 mm` | `1.96°` | `+4.87°` | [success_10_seed252002_success.mp4](success_10_seed252002_success.mp4) | [success_10_seed252002_success_poster.jpg](success_10_seed252002_success_poster.jpg) |

## 10 Failure Rollouts (`2` Tilted + `8` Timeout)

| # | Seed | Outcome | Steps | Max Depth | Press Aim | Press Roll | Video | Terminal Frame |
|---:|---:|---|---:|---:|---:|---:|---|---|
| 01 | `252020` | `timeout` | 400 | `0.20 mm` | n/a | n/a | [failure_01_seed252020_timeout.mp4](failure_01_seed252020_timeout.mp4) | [failure_01_seed252020_timeout_poster.jpg](failure_01_seed252020_timeout_poster.jpg) |
| 02 | `252045` | `timeout` | 400 | `0.23 mm` | n/a | n/a | [failure_02_seed252045_timeout.mp4](failure_02_seed252045_timeout.mp4) | [failure_02_seed252045_timeout_poster.jpg](failure_02_seed252045_timeout_poster.jpg) |
| 03 | `252011` | `timeout` | 400 | `0.21 mm` | n/a | n/a | [failure_03_seed252011_timeout.mp4](failure_03_seed252011_timeout.mp4) | [failure_03_seed252011_timeout_poster.jpg](failure_03_seed252011_timeout_poster.jpg) |
| 04 | `252007` | `tilted` | 156 | `3.04 mm` | `1.53°` | `+15.02°` | [failure_04_seed252007_tilted.mp4](failure_04_seed252007_tilted.mp4) | [failure_04_seed252007_tilted_poster.jpg](failure_04_seed252007_tilted_poster.jpg) |
| 05 | `252032` | `timeout` | 400 | `0.20 mm` | n/a | n/a | [failure_05_seed252032_timeout.mp4](failure_05_seed252032_timeout.mp4) | [failure_05_seed252032_timeout_poster.jpg](failure_05_seed252032_timeout_poster.jpg) |
| 06 | `252029` | `tilted` | 221 | `4.09 mm` | `2.83°` | `+17.94°` | [failure_06_seed252029_tilted.mp4](failure_06_seed252029_tilted.mp4) | [failure_06_seed252029_tilted_poster.jpg](failure_06_seed252029_tilted_poster.jpg) |
| 07 | `252021` | `timeout` | 400 | `0.39 mm` | n/a | n/a | [failure_07_seed252021_timeout.mp4](failure_07_seed252021_timeout.mp4) | [failure_07_seed252021_timeout_poster.jpg](failure_07_seed252021_timeout_poster.jpg) |
| 08 | `252043` | `timeout` | 400 | `2.86 mm` | n/a | n/a | [failure_08_seed252043_timeout.mp4](failure_08_seed252043_timeout.mp4) | [failure_08_seed252043_timeout_poster.jpg](failure_08_seed252043_timeout_poster.jpg) |
| 09 | `252044` | `timeout` | 400 | `1.94 mm` | n/a | n/a | [failure_09_seed252044_timeout.mp4](failure_09_seed252044_timeout.mp4) | [failure_09_seed252044_timeout_poster.jpg](failure_09_seed252044_timeout_poster.jpg) |
| 10 | `252046` | `timeout` | 400 | `0.23 mm` | n/a | n/a | [failure_10_seed252046_timeout.mp4](failure_10_seed252046_timeout.mp4) | [failure_10_seed252046_timeout_poster.jpg](failure_10_seed252046_timeout_poster.jpg) |
