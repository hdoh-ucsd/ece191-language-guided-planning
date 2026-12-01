# Closed-loop re-prediction: the ego drives its own forecasts

Every 0.5 s the simulator executes the mode the guide picks (fused argmax when the gate is open, else MTR's top-1), the executed states replace the ego's history, and MTR predicts again from that database. `loop`: the chosen mode as it is. `guard`: under a safety speed cap that stops the ego 3 m behind a stopped object in its path (2 m/s^2). Stop mass = MTR probability on modes that end below 1 m/s without reaching the obstacle. Gap = ego front to obstacle rear along the heading. ADE against the recorded future is not reported: the loop leaves the recorded path by design.

| | loop |
|---|---|
| decisions with MTR | 25 |
| collision | False |
| collision at (s) | - |
| stopped at the end | False |
| final speed (m/s) | 5.59 |
| final gap to the obstacle (m) | - |
| smallest gap (m) | - |
| first decision with stop mass > 0.5 (s) | - |
| mean stop mass, obstacle present, ego moving | - |
| largest stop mass | 0.38 |
| decisions where the guide changed the top-1 | 1 |
| decisions whose chosen mode stops | 1 |
| decisions whose MTR top-1 stops | 0 |

## loop: decision by decision

| t (s) | instruction | gate | MTR scores | fused | top-1 MTR -> chosen (label) | stop mass | ego speed (m/s) | gap (m) | cap (m/s) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | Keep going straight in this lane. | open | 0.61 0.17 0.15 0.06 0.02 | 0.61 0.17 0.15 0.06 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.4 | - | - |  |
| 0.5 | Keep going straight in this lane. | open | 0.63 0.31 0.03 0.02 0.01 | 0.63 0.31 0.03 0.02 0.01 | 0 -> 0 (turn_right) | 0.02 | 2.8 | - | - |  |
| 1.0 | Keep going straight in this lane. | open | 0.40 0.31 0.19 0.07 0.02 | 0.40 0.31 0.19 0.07 0.02 | 0 -> 0 (turn_right) | 0.07 | 2.9 | - | - |  |
| 1.5 | Keep going straight in this lane. | open | 0.39 0.26 0.19 0.14 0.02 | 0.39 0.26 0.19 0.14 0.02 | 0 -> 0 (turn_right) | 0.16 | 2.9 | - | - |  |
| 2.0 | Keep going straight in this lane. | open | 0.52 0.27 0.17 0.03 0.02 | 0.21 0.11 0.07 0.61 0.01 | 0 -> 3 (straight+stop) | 0.32 | 2.8 | - | - |  |
| 2.5 | Keep going straight in this lane. | open | 0.37 0.35 0.14 0.08 0.06 | 0.39 0.37 0.15 0.08 0.00 | 0 -> 0 (straight) | 0.28 | 2.6 | - | - |  |
| 3.0 | Keep going straight in this lane. | open | 0.78 0.08 0.07 0.04 0.03 | 0.80 0.09 0.07 0.04 0.00 | 0 -> 0 (straight) | 0.07 | 3.3 | - | - |  |
| 3.5 | Keep going straight in this lane. | open | 0.58 0.26 0.11 0.04 0.01 | 0.58 0.26 0.11 0.05 0.00 | 0 -> 0 (straight) | 0.01 | 3.9 | - | - |  |
| 4.0 | Keep going straight in this lane. | open | 0.36 0.26 0.13 0.13 0.12 | 0.41 0.29 0.15 0.00 0.13 | 0 -> 0 (straight) | 0.38 | 4.4 | - | - |  |
| 4.5 | Keep going straight in this lane. | open | 0.37 0.30 0.14 0.11 0.08 | 0.41 0.32 0.15 0.12 0.00 | 0 -> 0 (straight) | 0.22 | 4.7 | - | - |  |
| 5.0 | Keep going straight in this lane. | open | 0.38 0.27 0.22 0.09 0.04 | 0.52 0.01 0.29 0.13 0.06 | 0 -> 0 (straight) | 0.13 | 5.0 | - | - |  |
| 5.5 | Keep going straight in this lane. | open | 0.35 0.25 0.19 0.13 0.08 | 0.48 0.34 0.01 0.18 0.00 | 0 -> 0 (straight) | 0.21 | 5.3 | - | - |  |
| 6.0 | Keep going straight in this lane. | open | 0.47 0.22 0.22 0.06 0.02 | 0.62 0.01 0.29 0.08 0.00 | 0 -> 0 (straight) | 0.09 | 5.5 | - | - |  |
| 6.5 | Keep going straight in this lane. | open | 0.80 0.14 0.03 0.02 0.01 | 0.83 0.14 0.00 0.02 0.01 | 0 -> 0 (straight) | 0.01 | 5.6 | - | - |  |
| 7.0 | Keep going straight in this lane. | open | 0.27 0.23 0.18 0.18 0.14 | 0.27 0.23 0.18 0.18 0.14 | 0 -> 0 (straight) | 0.32 | 5.9 | - | - |  |
| 7.5 | Keep going straight in this lane. | open | 0.38 0.35 0.16 0.08 0.02 | 0.38 0.35 0.16 0.08 0.02 | 0 -> 0 (straight) | 0.10 | 5.9 | - | - |  |
| 8.0 | Keep going straight in this lane. | open | 0.30 0.26 0.17 0.15 0.12 | 0.30 0.26 0.17 0.15 0.12 | 0 -> 0 (straight) | 0.27 | 6.1 | - | - |  |
| 8.5 | Keep going straight in this lane. | open | 0.40 0.28 0.16 0.11 0.05 | 0.40 0.28 0.16 0.11 0.05 | 0 -> 0 (straight) | 0.16 | 6.2 | - | - |  |
| 9.0 | Keep going straight in this lane. | open | 0.30 0.24 0.24 0.16 0.06 | 0.30 0.24 0.24 0.16 0.06 | 0 -> 0 (straight) | 0.22 | 6.2 | - | - |  |
| 9.5 | Keep going straight in this lane. | open | 0.53 0.35 0.09 0.02 0.02 | 0.53 0.35 0.09 0.02 0.02 | 0 -> 0 (straight) | 0.02 | 6.2 | - | - |  |
| 10.0 | Keep going straight in this lane. | open | 0.52 0.20 0.20 0.08 0.01 | 0.52 0.20 0.20 0.08 0.01 | 0 -> 0 (straight) | 0.09 | 6.2 | - | - |  |
| 10.5 | Keep going straight in this lane. | open | 0.46 0.30 0.16 0.08 0.01 | 0.46 0.30 0.16 0.08 0.01 | 0 -> 0 (straight) | 0.08 | 6.1 | - | - |  |
| 11.0 | Keep going straight in this lane. | open | 0.46 0.22 0.21 0.09 0.01 | 0.47 0.22 0.22 0.09 0.00 | 0 -> 0 (straight) | 0.10 | 5.9 | - | - |  |
| 11.5 | Keep going straight in this lane. | open | 0.48 0.22 0.17 0.10 0.02 | 0.49 0.23 0.18 0.10 0.00 | 0 -> 0 (straight) | 0.12 | 5.8 | - | - |  |
| 12.0 | Keep going straight in this lane. | open | 0.54 0.17 0.12 0.12 0.06 | 0.65 0.00 0.15 0.14 0.07 | 0 -> 0 (straight) | 0.06 | 5.7 | - | - |  |
