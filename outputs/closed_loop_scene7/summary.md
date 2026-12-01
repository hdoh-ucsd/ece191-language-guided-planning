# Closed-loop re-prediction: the ego drives its own forecasts

Every 0.5 s the simulator executes the mode the guide picks (fused argmax when the gate is open, else MTR's top-1), the executed states replace the ego's history, and MTR predicts again from that database. `loop`: the chosen mode as it is. `guard`: under a safety speed cap that stops the ego 3 m behind a stopped object in its path (2 m/s^2). Stop mass = MTR probability on modes that end below 1 m/s without reaching the obstacle. Gap = ego front to obstacle rear along the heading. ADE against the recorded future is not reported: the loop leaves the recorded path by design.

| | loop | guard | open loop (2026-11-07) |
|---|---|---|---|
| decisions with MTR | 22 | 25 | 19 |
| collision | True | False | - |
| collision at (s) | 10.50 | - | - |
| stopped at the end | False | True | - |
| final speed (m/s) | 1.83 | 0.00 | - |
| final gap to the obstacle (m) | -0.06 | 2.99 | - |
| smallest gap (m) | -0.06 | 2.99 | - |
| first decision with stop mass > 0.5 (s) | 10.50 | 9.00 | - |
| mean stop mass, obstacle present, ego moving | 0.15 | 0.17 | 0.10 |
| largest stop mass | 0.91 | 0.99 | 0.81 |
| decisions where the guide changed the top-1 | 13 | 11 | - |
| decisions whose chosen mode stops | 15 | 17 | - |
| decisions whose MTR top-1 stops | 2 | 6 | - |

Open loop: MTR top-1 runs into the obstacle at 13 of 19 moments, the re-ranked top-1 at 13.

## loop: decision by decision

| t (s) | instruction | gate | MTR scores | fused | top-1 MTR -> chosen (label) | stop mass | ego speed (m/s) | gap (m) | cap (m/s) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | Take a right at the stop sign. | open | 0.61 0.17 0.15 0.06 0.02 | 0.62 0.17 0.15 0.06 0.00 | 0 -> 0 (turn_right) | 0.07 | 2.4 | - | - |  |
| 0.5 | Take a right at the stop sign. | open | 0.63 0.31 0.03 0.02 0.01 | 0.63 0.31 0.03 0.02 0.01 | 0 -> 0 (turn_right) | 0.02 | 2.8 | - | - |  |
| 1.0 | Take a right at the stop sign. | open | 0.40 0.31 0.19 0.07 0.02 | 0.44 0.34 0.21 0.00 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.9 | - | - |  |
| 1.5 | Take a right at the stop sign. | open | 0.39 0.26 0.19 0.14 0.02 | 0.46 0.31 0.22 0.00 0.00 | 0 -> 0 (turn_right) | 0.16 | 2.9 | - | - |  |
| 2.0 | Take a right at the stop sign. | open | 0.52 0.27 0.17 0.03 0.02 | 0.53 0.28 0.17 0.00 0.02 | 0 -> 0 (turn_right) | 0.32 | 2.8 | - | - |  |
| 2.5 | Take a right at the stop sign. | open | 0.58 0.28 0.06 0.05 0.04 | 0.58 0.28 0.06 0.05 0.04 | 0 -> 0 (straight) | 0.10 | 3.1 | - | - |  |
| 3.0 | Slow down and stop behind the car ahead. | open | 0.74 0.09 0.06 0.06 0.05 | 0.12 0.01 0.47 0.01 0.39 | 0 -> 2 (straight+stop) | 0.11 | 3.6 | 27.8 | - |  |
| 3.5 | Slow down and stop behind the car ahead. | open | 0.54 0.23 0.20 0.03 0.01 | 0.23 0.10 0.08 0.59 0.00 | 0 -> 3 (straight+stop) | 0.03 | 3.9 | 26.4 | - |  |
| 4.0 | Slow down and stop behind the car ahead. | open | 0.39 0.24 0.14 0.12 0.12 | 0.03 0.02 0.01 0.47 0.47 | 0 -> 3 (-+stop) | 0.24 | 4.0 | 24.5 | - |  |
| 4.5 | Slow down and stop behind the car ahead. | open | 0.45 0.24 0.21 0.06 0.05 | 0.07 0.04 0.03 0.51 0.36 | 0 -> 3 (straight+stop) | 0.11 | 4.0 | 22.5 | - |  |
| 5.0 | Slow down and stop behind the car ahead. | open | 0.41 0.32 0.11 0.11 0.06 | 0.04 0.03 0.58 0.01 0.33 | 0 -> 2 (straight+stop) | 0.17 | 4.1 | 20.4 | - |  |
| 5.5 | Slow down and stop behind the car ahead. | open | 0.46 0.36 0.09 0.05 0.04 | 0.06 0.05 0.59 0.30 0.00 | 0 -> 2 (straight+stop) | 0.14 | 4.1 | 18.3 | - |  |
| 6.0 | Slow down and stop behind the car ahead. | open | 0.45 0.43 0.06 0.05 0.01 | 0.27 0.25 0.03 0.03 0.42 | 0 -> 4 (straight+stop) | 0.01 | 4.1 | 16.2 | - |  |
| 6.5 | Slow down and stop behind the car ahead. | closed | 0.52 0.41 0.03 0.03 0.01 | 0.52 0.41 0.03 0.03 0.01 | 0 -> 0 (straight) | 0.01 | 4.0 | 14.2 | - |  |
| 7.0 | Slow down and stop behind the car ahead. | open | 0.63 0.21 0.11 0.03 0.02 | 0.19 0.06 0.03 0.38 0.33 | 0 -> 3 (straight+stop) | 0.02 | 4.2 | 12.1 | - |  |
| 7.5 | Slow down and stop behind the car ahead. | open | 0.59 0.25 0.13 0.02 0.02 | 0.34 0.14 0.08 0.01 0.43 | 0 -> 4 (straight+stop) | 0.02 | 4.1 | 10.1 | - |  |
| 8.0 | Slow down and stop behind the car ahead. | open | 0.57 0.29 0.07 0.04 0.02 | 0.29 0.14 0.04 0.02 0.51 | 0 -> 4 (straight+stop) | 0.00 | 3.8 | 8.1 | - |  |
| 8.5 | Slow down and stop behind the car ahead. | open | 0.63 0.21 0.10 0.05 0.01 | 0.37 0.12 0.06 0.03 0.43 | 0 -> 4 (straight+stop) | 0.01 | 3.7 | 6.3 | - |  |
| 9.0 | Slow down and stop behind the car ahead. | open | 0.37 0.28 0.14 0.13 0.08 | 0.03 0.03 0.01 0.59 0.34 | 0 -> 3 (straight+stop) | 0.21 | 3.5 | 4.5 | - |  |
| 9.5 | Slow down and stop at the light ahead. | open | 0.42 0.40 0.07 0.06 0.04 | 0.11 0.11 0.02 0.75 0.01 | 0 -> 3 (straight+stop) | 0.06 | 3.4 | 2.8 | - |  |
| 10.0 | Slow down and stop at the light ahead. | open | 0.41 0.23 0.21 0.09 0.06 | 0.81 0.01 0.01 0.18 0.00 | 0 -> 0 (straight+stop) | 0.41 | 2.6 | 1.3 | - |  |
| 10.5 | Slow down and stop at the light ahead. | closed | 0.91 0.03 0.02 0.02 0.02 | 0.91 0.03 0.02 0.02 0.02 | 0 -> 0 (straight+stop) | 0.91 | 1.9 | 0.3 | - | collision |

## guard: decision by decision

| t (s) | instruction | gate | MTR scores | fused | top-1 MTR -> chosen (label) | stop mass | ego speed (m/s) | gap (m) | cap (m/s) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | Take a right at the stop sign. | open | 0.61 0.17 0.15 0.06 0.02 | 0.62 0.17 0.15 0.06 0.00 | 0 -> 0 (turn_right) | 0.07 | 2.4 | - | - |  |
| 0.5 | Take a right at the stop sign. | open | 0.63 0.31 0.03 0.02 0.01 | 0.63 0.31 0.03 0.02 0.01 | 0 -> 0 (turn_right) | 0.02 | 2.8 | - | 8.9 |  |
| 1.0 | Take a right at the stop sign. | open | 0.40 0.31 0.19 0.07 0.02 | 0.44 0.34 0.21 0.00 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.9 | - | 9.4 |  |
| 1.5 | Take a right at the stop sign. | open | 0.39 0.26 0.19 0.14 0.02 | 0.46 0.31 0.22 0.00 0.00 | 0 -> 0 (turn_right) | 0.16 | 2.9 | - | 10.1 |  |
| 2.0 | Take a right at the stop sign. | open | 0.52 0.27 0.17 0.03 0.02 | 0.53 0.28 0.17 0.00 0.02 | 0 -> 0 (turn_right) | 0.32 | 2.8 | - | 11.8 |  |
| 2.5 | Take a right at the stop sign. | open | 0.58 0.28 0.06 0.05 0.04 | 0.58 0.28 0.06 0.05 0.04 | 0 -> 0 (straight) | 0.10 | 3.1 | - | 14.3 |  |
| 3.0 | Slow down and stop behind the car ahead. | open | 0.74 0.09 0.06 0.06 0.05 | 0.12 0.01 0.47 0.01 0.39 | 0 -> 2 (straight+stop) | 0.11 | 3.6 | 27.8 | - |  |
| 3.5 | Slow down and stop behind the car ahead. | open | 0.54 0.23 0.20 0.03 0.01 | 0.23 0.10 0.08 0.59 0.00 | 0 -> 3 (straight+stop) | 0.03 | 3.9 | 26.4 | - |  |
| 4.0 | Slow down and stop behind the car ahead. | open | 0.39 0.24 0.14 0.12 0.12 | 0.03 0.02 0.01 0.47 0.47 | 0 -> 3 (-+stop) | 0.24 | 4.0 | 24.5 | 9.3 |  |
| 4.5 | Slow down and stop behind the car ahead. | open | 0.45 0.24 0.21 0.06 0.05 | 0.07 0.04 0.03 0.51 0.36 | 0 -> 3 (straight+stop) | 0.11 | 4.0 | 22.5 | 8.8 |  |
| 5.0 | Slow down and stop behind the car ahead. | open | 0.41 0.32 0.11 0.11 0.06 | 0.04 0.03 0.58 0.01 0.33 | 0 -> 2 (straight+stop) | 0.17 | 4.1 | 20.4 | 8.3 |  |
| 5.5 | Slow down and stop behind the car ahead. | open | 0.46 0.36 0.09 0.05 0.04 | 0.06 0.05 0.59 0.30 0.00 | 0 -> 2 (straight+stop) | 0.14 | 4.1 | 18.3 | 7.8 |  |
| 6.0 | Slow down and stop behind the car ahead. | open | 0.45 0.43 0.06 0.05 0.01 | 0.27 0.25 0.03 0.03 0.42 | 0 -> 4 (straight+stop) | 0.01 | 4.1 | 16.2 | 7.3 |  |
| 6.5 | Slow down and stop behind the car ahead. | closed | 0.52 0.41 0.03 0.03 0.01 | 0.52 0.41 0.03 0.03 0.01 | 0 -> 0 (straight) | 0.01 | 4.0 | 14.2 | 6.7 |  |
| 7.0 | Slow down and stop behind the car ahead. | open | 0.63 0.21 0.11 0.03 0.02 | 0.19 0.06 0.03 0.38 0.33 | 0 -> 3 (straight+stop) | 0.02 | 4.2 | 12.1 | 6.0 |  |
| 7.5 | Slow down and stop behind the car ahead. | open | 0.59 0.25 0.13 0.02 0.02 | 0.34 0.14 0.08 0.01 0.43 | 0 -> 4 (straight+stop) | 0.02 | 4.1 | 10.1 | 5.3 |  |
| 8.0 | Slow down and stop behind the car ahead. | open | 0.57 0.29 0.07 0.04 0.02 | 0.29 0.14 0.04 0.02 0.51 | 0 -> 4 (straight+stop) | 0.00 | 3.8 | 8.1 | 4.5 |  |
| 8.5 | Slow down and stop behind the car ahead. | open | 0.63 0.21 0.10 0.05 0.01 | 0.37 0.12 0.06 0.03 0.43 | 0 -> 4 (straight+stop) | 0.01 | 3.7 | 6.3 | 3.6 |  |
| 9.0 | Slow down and stop behind the car ahead. | open | 0.43 0.20 0.18 0.12 0.07 | 0.69 0.01 0.29 0.00 0.00 | 0 -> 0 (straight+stop) | 0.60 | 2.8 | 4.7 | 2.6 |  |
| 9.5 | Slow down and stop at the light ahead. | open | 0.86 0.05 0.05 0.02 0.02 | 1.00 0.00 0.00 0.00 0.00 | 0 -> 0 (straight+stop) | 0.86 | 1.8 | 3.6 | 1.5 | stopped |
| 10.0 | Slow down and stop at the light ahead. | closed | 0.99 0.01 0.00 0.00 0.00 | 0.99 0.01 0.00 0.00 0.00 | 0 -> 0 (straight+stop) | 0.99 | 0.7 | 3.1 | 0.5 | stopped |
| 10.5 | Slow down and stop at the light ahead. | closed | 0.97 0.02 0.01 0.00 0.00 | 0.97 0.02 0.01 0.00 0.00 | 0 -> 0 (straight+stop) | 0.97 | 0.0 | 3.0 | 0.0 | stopped |
| 11.0 | Slow down and stop at the light ahead. | closed | 0.99 0.01 0.00 0.00 0.00 | 0.99 0.01 0.00 0.00 0.00 | 0 -> 0 (straight+stop) | 0.99 | 0.0 | 3.0 | 0.0 | stopped |
| 11.5 | Slow down and stop at the light ahead. | closed | 0.96 0.03 0.01 0.01 0.00 | 0.96 0.03 0.01 0.01 0.00 | 0 -> 0 (straight+stop) | 0.96 | 0.0 | 3.0 | 0.0 | stopped |
| 12.0 | Slow down and stop at the light ahead. | open | 0.64 0.12 0.12 0.12 0.01 | 0.64 0.12 0.12 0.12 0.01 | 0 -> 0 (straight) | 0.00 | 0.0 | 3.0 | 0.0 | stopped |
