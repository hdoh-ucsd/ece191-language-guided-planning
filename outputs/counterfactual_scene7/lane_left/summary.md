# Closed-loop re-prediction: the ego drives its own forecasts

Every 0.5 s the simulator executes the mode the guide picks (fused argmax when the gate is open, else MTR's top-1), the executed states replace the ego's history, and MTR predicts again from that database. `loop`: the chosen mode as it is. `guard`: under a safety speed cap that stops the ego 3 m behind a stopped object in its path (2 m/s^2). Stop mass = MTR probability on modes that end below 1 m/s without reaching the obstacle. Gap = ego front to obstacle rear along the heading. ADE against the recorded future is not reported: the loop leaves the recorded path by design.

| | loop |
|---|---|
| decisions with MTR | 25 |
| collision | False |
| collision at (s) | - |
| stopped at the end | False |
| final speed (m/s) | 5.92 |
| final gap to the obstacle (m) | - |
| smallest gap (m) | - |
| first decision with stop mass > 0.5 (s) | 4.50 |
| mean stop mass, obstacle present, ego moving | - |
| largest stop mass | 0.58 |
| decisions where the guide changed the top-1 | 2 |
| decisions whose chosen mode stops | 0 |
| decisions whose MTR top-1 stops | 0 |

## loop: decision by decision

| t (s) | instruction | gate | MTR scores | fused | top-1 MTR -> chosen (label) | stop mass | ego speed (m/s) | gap (m) | cap (m/s) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | Change to the left lane. | open | 0.61 0.17 0.15 0.06 0.02 | 0.61 0.17 0.15 0.06 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.4 | - | - |  |
| 0.5 | Change to the left lane. | open | 0.63 0.31 0.03 0.02 0.01 | 0.63 0.31 0.03 0.02 0.01 | 0 -> 0 (turn_right) | 0.02 | 2.8 | - | - |  |
| 1.0 | Change to the left lane. | open | 0.40 0.31 0.19 0.07 0.02 | 0.40 0.31 0.19 0.07 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.9 | - | - |  |
| 1.5 | Change to the left lane. | open | 0.39 0.26 0.19 0.14 0.02 | 0.39 0.26 0.19 0.14 0.02 | 0 -> 0 (turn_right) | 0.16 | 2.9 | - | - |  |
| 2.0 | Change to the left lane. | open | 0.52 0.27 0.17 0.03 0.02 | 0.52 0.27 0.17 0.03 0.02 | 0 -> 0 (turn_right) | 0.32 | 2.8 | - | - |  |
| 2.5 | Change to the left lane. | open | 0.58 0.28 0.06 0.05 0.04 | 0.58 0.28 0.06 0.05 0.04 | 0 -> 0 (straight) | 0.10 | 3.1 | - | - |  |
| 3.0 | Change to the left lane. | open | 0.75 0.08 0.06 0.06 0.05 | 0.75 0.08 0.06 0.06 0.05 | 0 -> 0 (straight) | 0.11 | 3.6 | - | - |  |
| 3.5 | Change to the left lane. | open | 0.55 0.24 0.15 0.05 0.01 | 0.55 0.24 0.15 0.05 0.01 | 0 -> 0 (straight) | 0.01 | 4.1 | - | - |  |
| 4.0 | Change to the left lane. | open | 0.39 0.28 0.12 0.11 0.09 | 0.06 0.04 0.02 0.86 0.01 | 0 -> 3 (lane_left) | 0.09 | 4.4 | - | - |  |
| 4.5 | Change to the left lane. | open | 0.23 0.22 0.22 0.18 0.14 | 0.23 0.22 0.22 0.18 0.14 | 0 -> 0 (straight) | 0.55 | 4.9 | - | - |  |
| 5.0 | Change to the left lane. | open | 0.31 0.29 0.18 0.13 0.10 | 0.31 0.29 0.18 0.13 0.10 | 0 -> 0 (straight) | 0.40 | 5.1 | - | - |  |
| 5.5 | Change to the left lane. | open | 0.35 0.32 0.15 0.10 0.08 | 0.06 0.05 0.03 0.85 0.01 | 0 -> 3 (lane_left) | 0.23 | 5.3 | - | - |  |
| 6.0 | Change to the left lane. | open | 0.38 0.36 0.15 0.07 0.04 | 0.38 0.36 0.15 0.07 0.04 | 0 -> 0 (straight) | 0.11 | 5.6 | - | - |  |
| 6.5 | Change to the left lane. | open | 0.31 0.28 0.17 0.13 0.11 | 0.31 0.28 0.17 0.13 0.11 | 0 -> 0 (straight) | 0.23 | 5.8 | - | - |  |
| 7.0 | Change to the left lane. | open | 0.23 0.22 0.19 0.19 0.17 | 0.23 0.22 0.19 0.19 0.17 | 0 -> 0 (straight) | 0.58 | 6.0 | - | - |  |
| 7.5 | Change to the left lane. | open | 0.45 0.31 0.13 0.07 0.04 | 0.45 0.31 0.13 0.07 0.04 | 0 -> 0 (straight) | 0.07 | 6.0 | - | - |  |
| 8.0 | Change to the left lane. | open | 0.32 0.24 0.16 0.15 0.13 | 0.32 0.24 0.16 0.15 0.13 | 0 -> 0 (straight) | 0.28 | 6.2 | - | - |  |
| 8.5 | Change to the left lane. | open | 0.25 0.23 0.21 0.19 0.12 | 0.25 0.23 0.21 0.19 0.12 | 0 -> 0 (straight) | 0.33 | 6.3 | - | - |  |
| 9.0 | Change to the left lane. | open | 0.35 0.31 0.21 0.10 0.03 | 0.35 0.31 0.21 0.10 0.03 | 0 -> 0 (straight) | 0.13 | 6.3 | - | - |  |
| 9.5 | Change to the left lane. | open | 0.49 0.33 0.11 0.05 0.03 | 0.49 0.33 0.11 0.05 0.03 | 0 -> 0 (straight) | 0.03 | 6.3 | - | - |  |
| 10.0 | Change to the left lane. | open | 0.45 0.23 0.19 0.13 0.01 | 0.45 0.23 0.19 0.13 0.01 | 0 -> 0 (straight) | 0.14 | 6.3 | - | - |  |
| 10.5 | Change to the left lane. | open | 0.42 0.35 0.14 0.07 0.02 | 0.42 0.35 0.14 0.07 0.02 | 0 -> 0 (straight) | 0.17 | 6.1 | - | - |  |
| 11.0 | Change to the left lane. | open | 0.35 0.33 0.17 0.14 0.02 | 0.35 0.33 0.17 0.14 0.02 | 0 -> 0 (straight) | 0.16 | 6.0 | - | - |  |
| 11.5 | Change to the left lane. | open | 0.61 0.22 0.07 0.06 0.04 | 0.61 0.22 0.07 0.06 0.04 | 0 -> 0 (straight) | 0.04 | 6.0 | - | - |  |
| 12.0 | Change to the left lane. | closed | 0.58 0.32 0.05 0.02 0.02 | 0.58 0.32 0.05 0.02 0.02 | 0 -> 0 (straight) | 0.02 | 5.9 | - | - |  |
