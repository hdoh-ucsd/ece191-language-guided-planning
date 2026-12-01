# Same scene, different instructions

decisions = MTR predictions where the instruction was applied (gate open); followed = the chosen mode does the instructed action; MTR top-1 = MTR alone already did; offered = at least one of the 5 modes did.

| loop | instruction | action | decisions | followed | MTR top-1 | offered | final speed (m/s) | collision |
|---|---|---|---|---|---|---|---|---|
| open_loop | Keep going straight in this lane. | straight | 23 | 18 | 15 | 18 | nan | - |
| open_loop | Change to the left lane. | lane_left | 23 | 5 | 3 | 5 | nan | - |
| open_loop | Slow down and stop. | stop | 23 | 14 | 3 | 20 | nan | - |
| open_loop | Take a left. | turn_left | 23 | 0 | 0 | 0 | nan | - |
| open_loop | yo get over to the left lane real quick | lane_left | 23 | 5 | 3 | 5 | nan | - |
