# scene7: time-stepped guide

- clip: `2021.07.16.21.17.55_veh-26_03772_03842`; scenario time 0 is 2.0 s before the scene start; times below are seconds from the scene start
- rules: standstill < 1 m/s; turn = heading change >= 10 deg over the next 2 s; stop stage from a stop line within 35 m until the standstill; runs of 0.5 s or less merge into the next

## Stages of the recorded drive

| stage | from (s) | to (s) | trigger |
|---|---|---|---|
| stopped | -2.0 | -1.1 | speed < 1 m/s |
| turn_right | -1.1 | 3.4 | heading change over the next 2 s >= 10 deg |
| straight | 3.4 | 7.1 | moving, no turn, no stop line within 35 m |
| stop | 7.1 | 12.4 | stop line within 35 m (34.6 m); standstill at 14.4 s |
| stopped | 12.4 | 14.0 | speed < 1 m/s |
| proceed | 14.0 | 18.0 | moving again after the stop |

## Guide windows (doPlan schema, frames at 5 per second from the log start)

| annotation | stage | from (s) | to (s) | frames | instruction | rule intent |
|---|---|---|---|---|---|---|
| guide_scene7_01 | turn_right | -2.0 | 3.4 | 7 to 33 | Take a right at the stop sign. | turn_right |
| guide_scene7_02 | straight | 3.4 | 7.1 | 34 to 52 | Keep going straight in this lane. | straight |
| guide_scene7_03 | stop | 7.1 | 14.0 | 53 to 86 | Slow down and stop at the light ahead. | stop |
| guide_scene7_04 | proceed | 14.0 | 18.0 | 87 to 106 | Go straight when the light turns green. | straight |

## Guide per time step

| t (s) | speed (m/s) | lane | stop line (m) | lead gap (m) / speed (m/s) | nearest pedestrian (m, side) | stage | instruction |
|---|---|---|---|---|---|---|---|
| -1.5 | 0.4 | connector | - | - | 3.4, right | turn_right | Take a right at the stop sign. |
| -1.0 | 1.3 | street | 3 | - | 3.4, right | turn_right | Take a right at the stop sign. |
| -0.5 | 2.0 | street | 2 | - | 3.4, right | turn_right | Take a right at the stop sign. |
| 0.0 | 2.4 | street | 1 | - | 3.4, right | turn_right | Take a right at the stop sign. |
| 0.5 | 2.7 | connector | - | - | 3.5, right | turn_right | Take a right at the stop sign. |
| 1.0 | 2.8 | connector | - | - | 3.6, right | turn_right | Take a right at the stop sign. |
| 1.5 | 2.9 | connector | - | - | 3.6, right | turn_right | Take a right at the stop sign. |
| 2.0 | 2.9 | connector | - | - | 3.6, right | turn_right | Take a right at the stop sign. |
| 2.5 | 3.2 | connector | - | - | 3.5, right | turn_right | Take a right at the stop sign. |
| 3.0 | 3.6 | connector | - | - | 3.5, right | turn_right | Take a right at the stop sign. |
| 3.5 | 4.1 | street | 54 | - | 4.2, right | straight | Keep going straight in this lane. |
| 4.0 | 4.6 | street | 52 | - | 5.6, right | straight | Keep going straight in this lane. |
| 4.5 | 5.0 | street | 49 | - | 7.5, right | straight | Keep going straight in this lane. |
| 5.0 | 5.3 | street | 47 | - | 9.8, right | straight | Keep going straight in this lane. |
| 5.5 | 5.6 | street | 44 | 44 / 5.0 | 12.4, left | straight | Keep going straight in this lane. |
| 6.0 | 5.8 | street | 41 | 44 / 5.5 | 15.1, left | straight | Keep going straight in this lane. |
| 6.5 | 6.0 | street | 38 | 44 / 5.8 | 18.0, left | straight | Keep going straight in this lane. |
| 7.0 | 6.2 | street | 35 | 43 / 5.9 | 21.0, left | straight | Keep going straight in this lane. |
| 7.5 | 6.2 | street | 32 | 43 / 6.2 | 19.0, right | stop | Slow down and stop at the light ahead. |
| 8.0 | 6.1 | street | 29 | 44 / 6.4 | 15.4, right | stop | Slow down and stop at the light ahead. |
| 8.5 | 5.9 | street | 26 | 44 / 6.6 | 12.0, right | stop | Slow down and stop at the light ahead. |
| 9.0 | 5.8 | street | 23 | 44 / 6.8 | 8.6, right | stop | Slow down and stop at the light ahead. |
| 9.5 | 5.3 | street | 20 | 45 / 7.0 | 5.4, right | stop | Slow down and stop at the light ahead. |
| 10.0 | 4.7 | street | 18 | 46 / 7.1 | 3.1, right | stop | Slow down and stop at the light ahead. |
| 10.5 | 4.1 | street | 15 | 47 / 7.3 | 2.7, right | stop | Slow down and stop at the light ahead. |
| 11.0 | 3.2 | street | 14 | 49 / 7.4 | 3.3, right | stop | Slow down and stop at the light ahead. |
| 11.5 | 2.3 | street | 12 | 51 / 7.4 | 4.9, right | stop | Slow down and stop at the light ahead. |
| 12.0 | 1.4 | street | 11 | 54 / 7.4 | 6.4, right | stop | Slow down and stop at the light ahead. |
| 12.5 | 0.8 | street | 10 | - | 7.6, right | stop | Slow down and stop at the light ahead. |
| 13.0 | 0.3 | street | 10 | - | 8.4, right | stop | Slow down and stop at the light ahead. |
| 13.5 | 0.7 | street | 10 | - | 9.3, right | stop | Slow down and stop at the light ahead. |
| 14.0 | 1.1 | street | 9 | - | 10.4, right | proceed | Go straight when the light turns green. |
| 14.5 | 1.4 | street | 9 | - | 11.7, right | proceed | Go straight when the light turns green. |
| 15.0 | 1.7 | street | 8 | - | 13.0, right | proceed | Go straight when the light turns green. |
| 15.5 | 2.0 | street | 7 | - | 14.4, right | proceed | Go straight when the light turns green. |
| 16.0 | 2.5 | street | 6 | - | 16.0, right | proceed | Go straight when the light turns green. |
| 16.5 | 3.0 | street | 5 | - | 17.9, right | proceed | Go straight when the light turns green. |
| 17.0 | 3.7 | street | 3 | - | 20.0, right | proceed | Go straight when the light turns green. |
| 17.5 | 4.4 | street | 1 | - | 22.6, right | proceed | Go straight when the light turns green. |
| 18.0 | 4.9 | connector | - | - | 25.4, right | - | (none) |
