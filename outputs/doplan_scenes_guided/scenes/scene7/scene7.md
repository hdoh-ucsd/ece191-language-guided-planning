# scene7

- clip: `2021.07.16.21.17.55_veh-26_03772_03842`
- start timestamp: 1626474267522457 us = 3.60 s after the first lidar frame of the log (doPlan frame 18.0)
- moments found: 25 (every 0.5 s); max |dt| to the nominal moment 5 ms

## Instructions whose window covers the scene start

| annotation | window (s after log start) | instruction | rule intent |
|---|---|---|---|
| guide_scene7_01 | 1.4 to 6.6 | Take a right at the stop sign. | turn_right |

## Original vs re-ranked top-1 path

Re-ranking changed the top-1 on 7 of 25 (moment, instruction) rows (7 of 25 moments). The changed top-1 is closer to the recorded path (lower ADE) on 6 rows and farther on 1.

Features are in the ego frame at the prediction time: lat = endpoint lateral offset (m, + is left), dpsi = final heading change (deg, + is left), path = length (m) over 6 s.

| t (s) | annotation | intent | mode orig -> new | original top-1 (lat, dpsi, path) | re-ranked top-1 (lat, dpsi, path) | recorded future (lat, dpsi, path) | lane labels orig -> new (recorded) | ADE orig -> new (m) | FDE orig -> new (m) | closer? |
|---|---|---|---|---|---|---|---|---|---|---|
| 4.0 | guide_scene7_02 | straight | 0 -> 2 | +1.7, -1, 39 | +0.2, -3, 28 | -0.9, -1, 34 | lane_left -> straight (straight) | 2.30 -> 2.48 | 5.92 -> 5.79 | no |
| 5.0 | guide_scene7_02 | straight | 0 -> 1 | +2.1, +1, 39 | +0.6, -1, 34 | -0.2, +0, 33 | lane_left -> straight (straight) | 1.91 -> 0.99 | 6.23 -> 0.93 | yes |
| 5.5 | guide_scene7_02 | straight | 0 -> 1 | +2.0, +1, 40 | +0.2, -1, 34 | -0.2, -1, 32 | lane_left -> straight (straight) | 2.42 -> 0.71 | 7.69 -> 2.32 | yes |
| 8.5 | guide_scene7_03 | stop | 0 -> 3 | -0.5, -1, 35 | -0.4, -1, 26 | -0.0, -1, 17 | straight -> straight (straight) | 5.74 -> 3.54 | 17.44 -> 6.93 | yes |
| 9.5 | guide_scene7_03 | stop | 0 -> 1 | -0.5, -0, 29 | -0.2, -1, 12 | +0.0, +3, 13 | straight -> straight (straight) | 5.37 -> 0.46 | 15.55 -> 1.32 | yes |
| 10.0 | guide_scene7_03 | stop | 0 -> 4 | -0.3, -1, 23 | -0.1, +2, 12 | +0.0, -0, 12 | straight -> straight (straight) | 4.81 -> 1.44 | 11.63 -> 0.62 | yes |
| 10.5 | guide_scene7_03 | stop | 0 -> 4 | -0.4, -1, 28 | -0.1, +5, 12 | -0.0, -1, 11 | straight -> straight (straight) | 6.61 -> 1.99 | 16.93 -> 1.16 | yes |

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
| 3.0 | guide_scene7_01 | turn_right | open | 0.67 0.18 0.13 0.02 0.01 | 0.67 0.18 0.13 0.02 0.01 | 0 -> 0 | straight / straight / straight | 0.73 / 0.73 | 0.73 |
| 3.5 | guide_scene7_02 | straight | open | 0.50 0.30 0.10 0.07 0.03 | 0.50 0.30 0.10 0.07 0.03 | 0 -> 0 | straight / straight / straight | 0.65 / 0.65 | 0.65 |
| 4.0 | guide_scene7_02 | straight | open | 0.49 0.42 0.08 0.01 0.01 | 0.09 0.08 0.75 0.07 0.00 | 0 -> 2 | lane_left / straight / straight | 2.30 / 2.48 | 1.21 |
| 4.5 | guide_scene7_02 | straight | open | 0.57 0.33 0.08 0.01 0.01 | 0.86 0.01 0.12 0.01 0.00 | 0 -> 0 | straight / straight / straight | 0.73 / 0.73 | 0.73 |
| 5.0 | guide_scene7_02 | straight | open | 0.47 0.43 0.07 0.02 0.01 | 0.02 0.84 0.13 0.00 0.02 | 0 -> 1 | lane_left / straight / straight | 1.91 / 0.99 | 0.99 |
| 5.5 | guide_scene7_02 | straight | open | 0.63 0.24 0.07 0.05 0.01 | 0.04 0.77 0.00 0.15 0.04 | 0 -> 1 | lane_left / straight / straight | 2.42 / 0.71 | 0.71 |
| 6.0 | guide_scene7_02 | straight | open | 0.73 0.22 0.04 0.02 0.00 | 0.75 0.23 0.00 0.02 0.00 | 0 -> 0 | straight / straight / straight | 2.37 / 2.37 | 0.79 |
| 6.5 | guide_scene7_02 | straight | open | 0.89 0.07 0.03 0.00 0.00 | 0.89 0.07 0.03 0.00 0.00 | 0 -> 0 | straight / straight / straight | 3.00 / 3.00 | 0.41 |
| 7.0 | - | - | closed | 0.85 0.11 0.02 0.01 0.00 | 0.85 0.11 0.02 0.01 0.00 | 0 -> 0 | straight / straight / straight+stop | 3.92 / 3.92 | 0.81 |
| 7.5 | guide_scene7_03 | stop | closed | 0.87 0.11 0.01 0.01 0.00 | 0.87 0.11 0.01 0.01 0.00 | 0 -> 0 | straight / straight / straight+stop | 4.86 / 4.86 | 1.20 |
| 8.0 | guide_scene7_03 | stop | open | 0.73 0.20 0.04 0.03 0.01 | 0.52 0.14 0.03 0.02 0.29 | 0 -> 0 | straight / straight / straight+stop | 6.18 / 6.18 | 3.33 |
| 8.5 | guide_scene7_03 | stop | open | 0.50 0.22 0.13 0.08 0.07 | 0.06 0.03 0.02 0.48 0.41 | 0 -> 3 | straight / straight+stop / straight | 5.74 / 3.54 | 1.79 |
| 9.0 | guide_scene7_03 | stop | open | 0.28 0.23 0.20 0.18 0.11 | 0.45 0.36 0.01 0.01 0.17 | 0 -> 0 | straight+stop / straight+stop / straight | 5.54 / 5.54 | 2.00 |
| 9.5 | guide_scene7_03 | stop | open | 0.26 0.19 0.19 0.19 0.17 | 0.03 0.92 0.02 0.02 0.02 | 0 -> 1 | straight / straight+stop / straight | 5.37 / 0.46 | 0.46 |
| 10.0 | guide_scene7_03 | stop | open | 0.35 0.29 0.27 0.05 0.04 | 0.14 0.11 0.11 0.02 0.62 | 0 -> 4 | straight / straight+stop / straight | 4.81 / 1.44 | 1.44 |
| 10.5 | guide_scene7_03 | stop | open | 0.41 0.36 0.13 0.06 0.04 | 0.14 0.13 0.04 0.02 0.66 | 0 -> 4 | straight / straight+stop / straight | 6.61 / 1.99 | 1.99 |
| 11.0 | guide_scene7_03 | stop | open | 0.37 0.37 0.18 0.06 0.02 | 0.50 0.49 0.01 0.00 0.00 | 0 -> 0 | straight+stop / straight+stop / straight | 2.23 / 2.23 | 1.14 |
| 11.5 | guide_scene7_03 | stop | open | 0.45 0.26 0.13 0.10 0.06 | 0.53 0.31 0.15 0.00 0.00 | 0 -> 0 | straight+stop / straight+stop / straight | 2.29 / 2.29 | 1.93 |
| 12.0 | guide_scene7_03 | stop | closed | 0.90 0.04 0.03 0.02 0.02 | 0.90 0.04 0.03 0.02 0.02 | 0 -> 0 | straight+stop / straight+stop / straight | 2.93 / 2.93 | 1.58 |

## Plots

![scene7_t000.0s_guide_scene7_01](scene7_t000.0s_guide_scene7_01.png)
![scene7_t002.0s_guide_scene7_01](scene7_t002.0s_guide_scene7_01.png)
![scene7_t004.0s_guide_scene7_02](scene7_t004.0s_guide_scene7_02.png)
![scene7_t006.0s_guide_scene7_02](scene7_t006.0s_guide_scene7_02.png)
![scene7_t008.0s_guide_scene7_03](scene7_t008.0s_guide_scene7_03.png)
![scene7_t010.0s_guide_scene7_03](scene7_t010.0s_guide_scene7_03.png)
![scene7_t012.0s_guide_scene7_03](scene7_t012.0s_guide_scene7_03.png)
