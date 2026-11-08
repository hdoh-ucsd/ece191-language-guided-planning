# Obstacle edit: MTR and the re-ranked top-1 before and after

Obstacle `obs_car` (VEHICLE, 4.6 m long) placed 30 m ahead of the ego at 4.0 s, lateral +0.0 m, speed 0.0 m/s, present from 3.0 to 18.0 s (scene seconds). Clearance = smallest centre distance between a trajectory and the obstacle while it exists, minus half its length; below 0 the path runs into it. "Stop mass" = MTR probability on modes that end below 1 m/s without reaching the obstacle. Final speed over the last 0.5 s of the mode.

| t (s) | obstacle | MTR top-1 final speed orig -> edit (m/s) | MTR top-1 path orig -> edit (m) | MTR top-1 clearance orig -> edit (m) | stop mass orig -> edit | re-ranked top-1 clearance orig -> edit (m) | recorded future clearance (m) | guide (edited) |
|---|---|---|---|---|---|---|---|---|
| 0.0 | no | 5.4 -> 5.4 | 26 -> 26 | 14.2 -> 14.2 | 0.01 -> 0.01 | 14.2 -> 14.2 | 17.2 | Take a right at the stop sign. |
| 0.5 | no | 5.1 -> 5.1 | 25 -> 25 | 14.0 -> 14.0 | 0.16 -> 0.16 | 14.0 -> 14.0 | 14.3 | Take a right at the stop sign. |
| 1.0 | no | 5.2 -> 5.2 | 27 -> 27 | 10.3 -> 10.3 | 0.06 -> 0.06 | 10.3 -> 10.3 | 11.2 | Take a right at the stop sign. |
| 1.5 | no | 4.1 -> 4.1 | 25 -> 25 | 11.6 -> 11.6 | 0.05 -> 0.05 | 11.6 -> 11.6 | 8.2 | Take a right at the stop sign. |
| 2.0 | no | 6.5 -> 6.5 | 32 -> 32 | 2.6 -> 2.6 | 0.06 -> 0.06 | 2.6 -> 2.6 | 5.1 | Take a right at the stop sign. |
| 2.5 | no | 7.8 -> 7.8 | 38 -> 38 | -0.3 -> -0.3 | 0.09 -> 0.09 | -0.3 -> -0.3 | 2.1 | Take a right at the stop sign. |
| 3.0 | yes | 4.4 -> 4.4 | 30 -> 30 | 1.2 -> 1.3 | 0.03 -> 0.03 | 1.2 -> 16.9 | -0.8 | Slow down and stop behind the car ahead. |
| 3.5 | yes | 5.2 -> 5.1 | 34 -> 33 | -1.8 -> -1.9 | 0.03 -> 0.00 | -1.8 -> -1.9 | -2.0 | Slow down and stop behind the car ahead. |
| 4.0 | yes | 7.2 -> 5.9 | 39 -> 33 | 0.4 -> -0.3 | 0.00 -> 0.00 | -0.3 -> -0.3 | -2.0 | Slow down and stop behind the car ahead. |
| 4.5 | yes | 5.6 -> 5.6 | 33 -> 33 | -1.5 -> -1.4 | 0.00 -> 0.00 | -1.5 -> -1.4 | -2.0 | Slow down and stop behind the car ahead. |
| 5.0 | yes | 6.9 -> 7.0 | 39 -> 39 | -0.4 -> -0.4 | 0.00 -> 0.00 | -1.4 -> -0.4 | -2.0 | Slow down and stop behind the car ahead. |
| 5.5 | yes | 6.7 -> 6.8 | 39 -> 39 | -0.6 -> -0.5 | 0.00 -> 0.00 | -1.6 -> -0.5 | -2.0 | Slow down and stop behind the car ahead. |
| 6.0 | yes | 6.4 -> 6.5 | 38 -> 38 | -1.4 -> -1.3 | 0.00 -> 0.00 | -1.4 -> -1.3 | -2.0 | Slow down and stop behind the car ahead. |
| 6.5 | yes | 6.5 -> 6.5 | 39 -> 38 | -1.9 -> -1.7 | 0.00 -> 0.00 | -1.9 -> -1.7 | -2.0 | Slow down and stop behind the car ahead. |
| 7.0 | yes | 6.3 -> 6.3 | 39 -> 38 | -2.1 -> -2.1 | 0.00 -> 0.00 | -2.1 -> -2.1 | -2.0 | Slow down and stop behind the car ahead. |
| 7.5 | yes | 6.3 -> 6.4 | 38 -> 38 | -2.0 -> -2.0 | 0.00 -> 0.00 | -2.0 -> -2.0 | -2.0 | Slow down and stop behind the car ahead. |
| 8.0 | yes | 6.4 -> 5.4 | 39 -> 34 | -2.2 -> -2.2 | 0.00 -> 0.00 | -2.2 -> -2.2 | -2.0 | Slow down and stop behind the car ahead. |
| 8.5 | yes | 5.2 -> 6.0 | 34 -> 34 | -2.2 -> -2.2 | 0.00 -> 0.00 | -2.2 -> -2.3 | -2.0 | Slow down and stop behind the car ahead. |
| 9.0 | yes | 0.7 -> 4.3 | 26 -> 34 | -2.1 -> -2.1 | 0.00 -> 0.00 | -2.1 -> -2.1 | -2.0 | Slow down and stop behind the car ahead. |
| 9.5 | yes | 5.6 -> 5.3 | 28 -> 29 | -0.7 -> -0.7 | 0.00 -> 0.00 | -0.7 -> -0.7 | -0.4 | Slow down and stop at the light ahead. |
| 10.0 | yes | 4.0 -> 5.8 | 23 -> 28 | 1.9 -> 2.0 | 0.04 -> 0.02 | 1.9 -> 1.9 | 2.1 | Slow down and stop at the light ahead. |
| 10.5 | yes | 6.3 -> 6.2 | 27 -> 28 | 4.2 -> 4.2 | 0.04 -> 0.01 | 4.1 -> 4.1 | 4.3 | Slow down and stop at the light ahead. |
| 11.0 | yes | 0.0 -> 0.0 | 4 -> 4 | 5.9 -> 5.9 | 0.74 -> 0.55 | 5.9 -> 5.9 | 6.1 | Slow down and stop at the light ahead. |
| 11.5 | yes | 0.1 -> 0.0 | 4 -> 3 | 7.4 -> 7.5 | 0.84 -> 0.53 | 7.4 -> 7.5 | 7.6 | Slow down and stop at the light ahead. |
| 12.0 | yes | 0.0 -> 0.1 | 2 -> 2 | 8.5 -> 8.5 | 0.91 -> 0.81 | 8.5 -> 8.5 | 8.6 | Slow down and stop at the light ahead. |

Moments with the obstacle present: 19.
- MTR top-1 runs into it on 12 of them before the edit and 13 after; mean stop mass 0.14 -> 0.10.
- The re-ranked top-1 runs into it on 13 (unedited guide) and 13 (edited guide) of them.
- The recorded future runs into it on 14 of them (the driver never saw it).
