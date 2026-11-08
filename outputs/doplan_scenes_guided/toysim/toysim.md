# Toy simulator: outcome of the selected trajectories

Pure pursuit on a kinematic bicycle (dt 0.1 s, |a| <= 4.0 m/s^2, |kappa| <= 0.2 1/m), agents replayed from the log (not reactive: collisions after the ego leaves the recorded path are pessimistic). Completion: the executed path performs the instructed manoeuvre by the lane graph (stop: final speed < 1.0 m/s); undefined for "other". Off-lane: any step outside every lane polygon and more than 2.0 m from every lane centreline (riding a lane edge is not off-lane). The recorded execution is the reference: the recorded future through the same tracker.

| subset | execution | n | completion (n) | collision | off-lane | tracking RMS (m) | lat accel p95 (m/s^2) |
|---|---|---|---|---|---|---|---|
| gated | mtr_top1 | 36 | 0.667 (36) | 0.000 | 0.000 | 0.128 | 2.265 |
| gated | reranked_top1 | 36 | 0.889 (36) | 0.028 | 0.000 | 0.155 | 2.265 |
| gated | recorded | 26 | 0.654 (26) | 0.000 | 0.000 | 0.077 | 2.359 |
| all | mtr_top1 | 39 | 0.667 (39) | 0.000 | 0.000 | 0.130 | 2.194 |
| all | reranked_top1 | 39 | 0.872 (39) | 0.026 | 0.000 | 0.154 | 2.194 |
| all | recorded | 28 | 0.643 (28) | 0.000 | 0.000 | 0.073 | 2.339 |

| subset | metric | reranked - MTR [95% CI] |
|---|---|---|
| gated | completion | 0.222 [0.111, 0.361] |
| gated | collision | 0.028 [0.000, 0.083] |
| gated | offlane | 0.000 [0.000, 0.000] |
| all | completion | 0.205 [0.103, 0.359] |
| all | collision | 0.026 [0.000, 0.077] |
| all | offlane | 0.000 [0.000, 0.000] |

106 executions over 39 pairs; CIs resample moments.
