# Toy simulator: outcome of the selected trajectories

Pure pursuit on a kinematic bicycle (dt 0.1 s, |a| <= 4.0 m/s^2, |kappa| <= 0.2 1/m), agents replayed from the log (not reactive: collisions after the ego leaves the recorded path are pessimistic). Completion: the executed path performs the instructed manoeuvre by the lane graph (stop: final speed < 1.0 m/s); undefined for "other". Off-lane: any step outside every lane polygon and more than 2.0 m from every lane centreline (riding a lane edge is not off-lane). The recorded execution is the reference: the recorded future through the same tracker.

| subset | execution | n | completion (n) | collision | off-lane | tracking RMS (m) | lat accel p95 (m/s^2) |
|---|---|---|---|---|---|---|---|
| gated | mtr_top1 | 37 | 0.514 (37) | 0.405 | 0.000 | 0.105 | 2.240 |
| gated | reranked_top1 | 37 | 0.757 (37) | 0.405 | 0.000 | 0.185 | 2.378 |
| gated | recorded | 28 | 0.393 (28) | 0.536 | 0.000 | 0.073 | 2.339 |
| all | mtr_top1 | 40 | 0.525 (40) | 0.400 | 0.000 | 0.108 | 2.170 |
| all | reranked_top1 | 40 | 0.750 (40) | 0.400 | 0.000 | 0.181 | 2.278 |
| all | recorded | 29 | 0.414 (29) | 0.552 | 0.000 | 0.072 | 2.330 |

| subset | metric | reranked - MTR [95% CI] |
|---|---|---|
| gated | completion | 0.243 [0.134, 0.378] |
| gated | collision | 0.000 [-0.081, 0.081] |
| gated | offlane | 0.000 [0.000, 0.000] |
| all | completion | 0.225 [0.100, 0.350] |
| all | collision | 0.000 [-0.075, 0.075] |
| all | offlane | 0.000 [0.000, 0.000] |

109 executions over 40 pairs; CIs resample moments.
