# Tests and validation

What the test suite checks, area by area, and the facts about the pipeline that were verified on
real data. It follows the sections of the main [README](../README.md): the language side, the
scenario and its clock, re-ranking, scenes, the simulator.

## Running the tests

```bash
./l-mtr test                            # every area: 153 tests, about 20 s on the host
./l-mtr test scenes rerank              # areas (directory names under tests/)
./l-mtr test tests/scenario/test_align.py -k window     # a module, pytest options pass through
python3 -m pytest -q                    # without the dispatcher: pyproject.toml puts src/ and tests/ on the path
```

- **Layout.** `tests/` mirrors `src/`: `tests/<package>/test_<module>.py`. `tests/_fixtures.py` holds
  what several areas share (a fake MTR prediction file with three known modes, a synthetic lane map
  with three lanes and two connectors, a synthetic scenario with an ego, a lead car and a
  pedestrian); `tests/conftest.py` puts `src/` on `sys.path` and provides the `fake_pred_dir`
  fixture.
- **References.** Tests check against constructed answers (a left arc mirrored into a right arc, a
  box that overlaps by construction, a drive whose stages are known) or against the same quantity
  computed another way (the devkit's inclusive scenario query reproduced from the lidar table),
  never against earlier outputs.
- **Real data.** Two tests run only when the data is present and are skipped otherwise:
  `tests/rerank/test_pipeline.py` (the whole chain on the toy Pittsburgh log, 58 predictions, two
  fabricated annotations) and `recorded_future_of_scene7_is_clean` in `tests/sim/test_toysim.py`
  (the recorded drive of Scene 7 executed in the simulator has no collision and stays on the lanes).

## Areas

| Area | Tests | What is checked |
|---|---|---|
| `core` | 4 | `Config` is frozen with its defaults, the intent order is fixed (the compatibility table stacks columns in it), six evaluation logs, the v2 knobs exist. |
| `language` | 19 | `text`: normalisation, tokens, clause splitting on punctuation and connectors (not on "next"), the first action clause skips conditions, the keyword rules label every intent, left/right swapping, the doPlan CSV loader filters and names a bad row. `word2vec`: evaluation logs are excluded, a small corpus trains deterministically and reports coverage, an empty corpus raises. `intent`: mean vectors (zero for out-of-vocabulary), the classifier recovers the rules, cross-validation needs two classes. |
| `scenario` | 17 | `align`: the devkit's inclusive scenario query reproduced, frame and time of a prediction, unknown tokens raise, window frames to microseconds, prediction file names parsed, the pairs table with inclusive windows and other logs ignored, coverage, moments shared by predictions in one frame bucket, the alignment check passes on a consistent track and fails otherwise (vehicle centres, not rear axles). `lanes`: the graph filters and links lanes, assignment uses the polygon then the tail, routes and labels, stop on a creeping tail, turn and lane-change labels. |
| `rerank` | 25 | `geometry`: ego-frame transform, arc features and their mirror, stationary modes, valid rows only, the compatibility table prefers the matching intent and mixes by probability, the label table. `fusion`: identity cases, a compatible mode rises, the gate opens only when plausible modes fork, re-ranking moves the top-1 and writes the .pt copies, `other` and a closed gate leave the ranking, two annotations on one prediction share features, lane-graph labels. `evaluate`: ADE/FDE with invalid rows, paired bootstrap that drops NaN and resamples moments, errors and compliance, markdown and plots, the compliance population, lane compliance. `pipeline`: the chain on the toy log (needs data). |
| `scenes` | 26 | `report`: nearest moment within tolerance, the scene table and markdown, the scene frame against `ego_pose`, the map loader, `scenes.csv`. `guide`: the stage rules on hand-built drives (stop from the stop line or from the braking onset, left turn, rolling stop, runs of exactly the minimum length merge, standstills absorbed), half-open instruction windows, doPlan rows with exclusive windows, the release CSV merge replaces only the clip's rows, default texts label as their stage, the timeline reports lane end, lead vehicle and pedestrian, per-moment comparison, a stopped lead within range opens a `stop_obstacle` stage. `edit`: a parked car ahead on the ego path, a moving obstacle with a lateral offset, extrapolation beyond the path's end, tracks appended and summaries updated, the database layout and numpy 1 pickle paths, clearance, spec defaults. |
| `sim` | 16 | `toysim`: the tracker follows a straight line and an arc and does not reverse on a creeping tail, a speed cap bounds the target speed, oriented box overlap, scoring on the synthetic map, completion per pair, the summary, Scene 7's recorded future (needs data). `closed_loop`: the spliced ego track (executed states, then a constant-speed extrapolation, the ego as the only target, the source untouched), gaps ahead and the safety speed cap (a parked car in the corridor caps the speed, a car beside the lane or a moving one does not), one decision under a stop instruction picks the stopping mode and under none keeps MTR's top-1, the `loop` arm drives into a parked car where the `guard` arm stops about 3 m short, a stop instruction stops the `loop` arm before the car, the summary and its markdown, the open-loop reference table, the file protocol of the persistent predictor (a fake server answers one request and fails the next), and a GIF of an arm renders. |

## Verified on real data

- **Alignment.** doPlan frames (5 per second from the log start), nuPlan `lidar_pc` timestamps and
  MTR's prediction times agree to 3 mm on all 411 scenarios of the six evaluation logs, and to
  0.000 m on the two Las Vegas scenes, comparing vehicle centres (nuPlan's `ego_pose` is the rear
  axle, 1.461 m behind). The scene frame of a converted scenario matches `ego_pose` to under 1 mm.
- **Checkpoint and ops.** The pretrained Valeo4Cast MTR checkpoint loads with zero missing,
  unexpected or mismatched tensors; the KNN and local-attention CUDA kernels compiled for `sm_120`
  match a pure-PyTorch reference (`l-mtr check`, `src/mtr/check_ops.py`).
- **Forecasts.** On the toy Pittsburgh log, two scenarios give 1049 prediction files over 59 agents;
  median minADE against the recorded futures about 0.5 m.
- **Determinism.** MTR's predictions on the edited Scene 7 database are identical to the unedited
  run before the obstacle appears (3.0 s) and differ after.
- **Timings.** The six doPlan logs convert in about 1.5 min with four workers; MTR on them takes
  about 50 min on the RTX 5070 Ti (12,688 ego predictions, 222k in total); one scene's scenario
  takes about a minute including its cache; `l-mtr rerank` on the two-scene database a few seconds.
