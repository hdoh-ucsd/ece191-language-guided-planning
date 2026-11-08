# Per-moment top-1 ADE: MTR, doPlan windows, time-stepped guide

Fused ADE is the mean over the instructions active at the moment; where a run has no active instruction the system keeps MTR's order (the "as output" row uses the MTR value there).

| t (s) | MTR top-1 | doPlan windows (rows, changed) | time-stepped guide (rows, changed) |
|---|---|---|---|
| 0.0 | 2.05 | 2.05 (4, 0) | 2.05 (1, 0) |
| 0.5 | 1.13 | 1.65 (4, 1) | 1.13 (1, 0) |
| 1.0 | 1.17 | 2.24 (4, 1) | 1.17 (1, 0) |
| 1.5 | 0.94 | 2.02 (4, 1) | 0.94 (1, 0) |
| 2.0 | 1.22 | 2.40 (4, 1) | 1.22 (1, 0) |
| 2.5 | 3.10 | 3.26 (4, 1) | 3.10 (1, 0) |
| 3.0 | 0.73 | 0.73 (4, 0) | 0.73 (1, 0) |
| 3.5 | 0.65 | 1.13 (4, 1) | 0.65 (1, 0) |
| 4.0 | 2.30 | 2.30 (5, 0) | 2.48 (1, 1) |
| 4.5 | 0.73 | 0.97 (5, 1) | 0.73 (1, 0) |
| 5.0 | 1.91 | 1.73 (5, 1) | 0.99 (1, 1) |
| 5.5 | 2.42 | 2.42 (5, 0) | 0.71 (1, 1) |
| 6.0 | 2.37 | 2.81 (5, 1) | 2.37 (1, 0) |
| 6.5 | 3.00 | 3.00 (5, 0) | 3.00 (1, 0) |
| 7.0 | 3.92 | 3.92 (5, 0) | 3.92 (1, 0) |
| 7.5 | 4.86 | 4.86 (5, 0) | 4.86 (1, 0) |
| 8.0 | 6.18 | 6.18 (5, 0) | 6.18 (1, 0) |
| 8.5 | 5.74 | 5.30 (5, 1) | 3.54 (1, 1) |
| 9.0 | 5.54 | 5.54 (5, 0) | 5.54 (1, 0) |
| 9.5 | 5.37 | 4.39 (5, 1) | 0.46 (1, 1) |
| 10.0 | 4.81 | 4.25 (6, 1) | 1.44 (1, 1) |
| 10.5 | 6.61 | 5.84 (6, 1) | 1.99 (1, 1) |
| 11.0 | 2.23 | 2.23 (6, 0) | 2.23 (1, 0) |
| 11.5 | 2.29 | 2.29 (6, 0) | 2.29 (1, 0) |
| 12.0 | 2.93 | 2.93 (6, 0) | 2.93 (1, 0) |

| mean over moments | MTR top-1 | doPlan windows | time-stepped guide |
|---|---|---|---|
| as output (MTR where no instruction) | 2.968 | 3.057 | 2.266 |
| over moments with an active instruction | 2.968 | 3.057 | 2.266 |
| moments where the top-1 changed | - | 13 of 25 | 7 of 25 |
