# scene7

- clip: `2021.07.16.21.17.55_veh-26_03772_03842`
- start timestamp: 1626474267522457 us = 3.60 s after the first lidar frame of the log (doPlan frame 18.0)
- moments found: 25 (every 0.5 s); max |dt| to the nominal moment 5 ms

## Instructions whose window covers the scene start

| annotation | window (s after log start) | instruction | rule intent |
|---|---|---|---|
| guide_scene7_01 | 1.4 to 6.2 | Take a right at the stop sign. | turn_right |

## Original vs re-ranked top-1 path

Re-ranking changed the top-1 on 7 of 25 (moment, instruction) rows (7 of 25 moments). The changed top-1 is closer to the recorded path (lower ADE) on 6 rows and farther on 1.

Features are in the ego frame at the prediction time: lat = endpoint lateral offset (m, + is left), dpsi = final heading change (deg, + is left), path = length (m) over 6 s.

| t (s) | annotation | intent | mode orig -> new | original top-1 (lat, dpsi, path) | re-ranked top-1 (lat, dpsi, path) | recorded future (lat, dpsi, path) | lane labels orig -> new (recorded) | ADE orig -> new (m) | FDE orig -> new (m) | closer? |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.0 | guide_scene7_02 | stop | 0 -> 3 | -10.5, -20, 31 | -6.0, -80, 16 | -10.2, -19, 33 | straight -> straight (straight) | 0.73 -> 5.24 | 2.21 -> 17.93 | no |
| 8.0 | guide_scene7_02 | stop | 0 -> 3 | -0.2, -1, 35 | -0.0, -6, 25 | -0.0, -1, 20 | straight -> straight (straight) | 4.55 -> 1.89 | 15.22 -> 3.00 | yes |
| 8.5 | guide_scene7_02 | stop | 0 -> 3 | -0.4, -1, 35 | -0.3, -176, 23 | -0.0, -1, 17 | straight -> straight (straight) | 5.29 -> 2.20 | 17.25 -> 3.21 | yes |
| 9.0 | guide_scene7_02 | stop | 0 -> 1 | -0.6, -1, 34 | -0.5, -1, 27 | -0.0, -0, 15 | straight -> straight (straight) | 7.65 -> 5.62 | 19.12 -> 10.48 | yes |
| 9.5 | guide_scene7_03 | stop | 0 -> 3 | -0.5, -0, 29 | -0.2, +2, 18 | +0.0, +3, 13 | straight -> straight (straight) | 5.71 -> 2.58 | 15.88 -> 4.16 | yes |
| 10.0 | guide_scene7_03 | stop | 0 -> 4 | -0.4, -1, 28 | -0.1, +2, 12 | +0.0, -0, 12 | straight -> straight (straight) | 6.39 -> 1.50 | 16.82 -> 0.58 | yes |
| 10.5 | guide_scene7_03 | stop | 0 -> 4 | -0.4, -1, 28 | -0.1, +1, 13 | -0.0, -1, 11 | straight -> straight (straight) | 6.90 -> 2.18 | 17.26 -> 0.85 | yes |

![scene7_paths](scene7_paths.png)
![scene7_changed](scene7_changed.png)

## Moments

| t (s) | annotation | intent | gate | MTR scores | fused scores | top-1 MTR -> fused | labels MTR top-1 / fused / recorded | ADE top-1 MTR / fused (m) | minADE |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | guide_scene7_01 | turn_right | open | 0.55 0.19 0.18 0.07 0.01 | 0.56 0.19 0.18 0.07 0.00 | 0 -> 0 | turn_right / turn_right / turn_right | 2.05 / 2.05 | 1.36 |
| 0.5 | guide_scene7_01 | turn_right | open | 0.51 0.22 0.11 0.09 0.06 | 0.55 0.23 0.12 0.10 0.00 | 0 -> 0 | turn_right / turn_right / turn_right | 1.13 / 1.13 | 1.13 |
| 1.0 | guide_scene7_01 | turn_right | open | 0.37 0.36 0.21 0.04 0.02 | 0.38 0.37 0.21 0.04 0.00 | 0 -> 0 | turn_right / turn_right / turn_right | 1.17 / 1.17 | 1.17 |
| 1.5 | guide_scene7_01 | turn_right | open | 0.37 0.31 0.16 0.12 0.05 | 0.39 0.32 0.17 0.12 0.00 | 0 -> 0 | turn_right / turn_right / turn_right | 0.94 / 0.94 | 0.94 |
| 2.0 | guide_scene7_01 | turn_right | open | 0.46 0.39 0.07 0.06 0.02 | 0.49 0.42 0.07 0.00 0.02 | 0 -> 0 | turn_right / turn_right / turn_right | 1.22 / 1.22 | 1.22 |
| 2.5 | guide_scene7_01 | turn_right | open | 0.45 0.20 0.19 0.09 0.06 | 0.45 0.20 0.19 0.09 0.06 | 0 -> 0 | straight / straight / straight | 3.10 / 3.10 | 1.65 |
| 3.0 | guide_scene7_02 | stop | open | 0.66 0.19 0.13 0.02 0.01 | 0.28 0.08 0.05 0.46 0.13 | 0 -> 3 | straight / straight+stop / straight | 0.73 / 5.24 | 0.73 |
| 3.5 | guide_scene7_02 | stop | open | 0.48 0.21 0.20 0.07 0.04 | 0.48 0.21 0.20 0.07 0.04 | 0 -> 0 | straight / straight / straight | 0.63 / 0.63 | 0.63 |
| 4.0 | guide_scene7_02 | stop | open | 0.46 0.43 0.10 0.01 0.01 | 0.46 0.43 0.10 0.01 0.01 | 0 -> 0 | lane_left / lane_left / straight | 1.25 / 1.25 | 1.25 |
| 4.5 | guide_scene7_02 | stop | open | 0.56 0.33 0.10 0.01 0.01 | 0.56 0.33 0.10 0.01 0.01 | 0 -> 0 | straight / straight / straight | 0.79 / 0.79 | 0.79 |
| 5.0 | guide_scene7_02 | stop | open | 0.46 0.45 0.07 0.02 0.01 | 0.46 0.45 0.07 0.02 0.01 | 0 -> 0 | lane_left / lane_left / straight | 1.88 / 1.88 | 0.99 |
| 5.5 | guide_scene7_02 | stop | open | 0.67 0.21 0.06 0.04 0.01 | 0.42 0.13 0.04 0.03 0.39 | 0 -> 0 | lane_left / lane_left / straight | 2.42 / 2.42 | 0.73 |
| 6.0 | guide_scene7_02 | stop | open | 0.71 0.23 0.04 0.02 0.00 | 0.71 0.23 0.04 0.02 0.00 | 0 -> 0 | lane_left / lane_left / straight | 2.35 / 2.35 | 0.78 |
| 6.5 | guide_scene7_02 | stop | open | 0.83 0.11 0.05 0.01 0.00 | 0.77 0.10 0.05 0.01 0.07 | 0 -> 0 | straight / straight / straight | 2.94 / 2.94 | 0.38 |
| 7.0 | guide_scene7_02 | stop | open | 0.86 0.11 0.02 0.01 0.00 | 0.77 0.10 0.02 0.01 0.11 | 0 -> 0 | straight / straight / straight+stop | 3.80 / 3.80 | 0.83 |
| 7.5 | guide_scene7_02 | stop | closed | 0.78 0.20 0.01 0.00 0.00 | 0.78 0.20 0.01 0.00 0.00 | 0 -> 0 | straight / straight / straight+stop | 4.52 / 4.52 | 0.16 |
| 8.0 | guide_scene7_02 | stop | open | 0.55 0.38 0.05 0.01 0.01 | 0.28 0.19 0.03 0.33 0.18 | 0 -> 3 | straight / straight+stop / straight+stop | 4.55 / 1.89 | 0.77 |
| 8.5 | guide_scene7_02 | stop | open | 0.70 0.15 0.08 0.04 0.03 | 0.25 0.05 0.03 0.65 0.01 | 0 -> 3 | straight / straight+stop / straight | 5.29 / 2.20 | 2.20 |
| 9.0 | guide_scene7_02 | stop | open | 0.26 0.25 0.22 0.19 0.08 | 0.01 0.48 0.01 0.35 0.15 | 0 -> 1 | straight / straight+stop / straight | 7.65 / 5.62 | 2.07 |
| 9.5 | guide_scene7_03 | stop | open | 0.32 0.31 0.18 0.12 0.07 | 0.03 0.03 0.02 0.59 0.32 | 0 -> 3 | straight / straight+stop / straight | 5.71 / 2.58 | 0.59 |
| 10.0 | guide_scene7_03 | stop | open | 0.42 0.35 0.12 0.11 0.02 | 0.25 0.21 0.07 0.06 0.42 | 0 -> 4 | straight / straight+stop / straight | 6.39 / 1.50 | 1.50 |
| 10.5 | guide_scene7_03 | stop | open | 0.54 0.29 0.10 0.07 0.01 | 0.34 0.18 0.06 0.04 0.37 | 0 -> 4 | straight / straight+stop / straight | 6.90 / 2.18 | 2.18 |
| 11.0 | guide_scene7_03 | stop | open | 0.40 0.21 0.15 0.15 0.09 | 0.71 0.01 0.27 0.01 0.00 | 0 -> 0 | straight+stop / straight+stop / straight | 2.22 / 2.22 | 1.17 |
| 11.5 | guide_scene7_03 | stop | open | 0.46 0.24 0.12 0.11 0.08 | 0.84 0.01 0.00 0.00 0.14 | 0 -> 0 | straight+stop / straight+stop / straight | 2.23 / 2.23 | 1.66 |
| 12.0 | guide_scene7_03 | stop | open | 0.81 0.07 0.05 0.04 0.02 | 0.99 0.00 0.00 0.00 0.00 | 0 -> 0 | straight+stop / straight+stop / straight | 2.89 / 2.89 | 2.89 |

## Plots

![scene7_t000.0s_guide_scene7_01](scene7_t000.0s_guide_scene7_01.png)
![scene7_t002.0s_guide_scene7_01](scene7_t002.0s_guide_scene7_01.png)
![scene7_t004.0s_guide_scene7_02](scene7_t004.0s_guide_scene7_02.png)
![scene7_t006.0s_guide_scene7_02](scene7_t006.0s_guide_scene7_02.png)
![scene7_t008.0s_guide_scene7_02](scene7_t008.0s_guide_scene7_02.png)
![scene7_t010.0s_guide_scene7_03](scene7_t010.0s_guide_scene7_03.png)
![scene7_t012.0s_guide_scene7_03](scene7_t012.0s_guide_scene7_03.png)
