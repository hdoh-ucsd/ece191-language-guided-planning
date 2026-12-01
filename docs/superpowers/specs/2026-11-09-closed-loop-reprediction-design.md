# Closed-loop re-prediction on a scene with an obstacle (design, 2026-11-09)

## 1. Goal

The obstacle run of 2026-11-07 showed that MTR, fed a parked car 30 m ahead, offers no mode that
stops behind it (stop mass 0.00 from 3.5 to 9.0 s on Scene 7), so the guide's correctly timed
"stop behind the car ahead" has nothing to pick. Every prediction in that run was made from the
*recorded* history, in which the driver never braked. MTR conditions on history: this design closes
the loop so that the ego's own driving becomes its history. The toy simulator executes the chosen
mode for one decision period, the executed states replace the ego's track up to "now", MTR
predicts again from that database, the guide re-ranks, and so on along the scene.

The question the run answers: once the ego is braking, do MTR's five modes come to include a
stop, and does the language guide pick it? The deliverables are a per-decision table, a summary,
a figure and a video of the environment running with the trajectory changing under the guide.

## 2. Arms

Executing MTR's top-1 never starts braking, so a pure loop drives into the car and the history
never contains a braking onset. Two arms run on the same scene, obstacle and guide:

| arm | what the simulator executes | what it shows |
|---|---|---|
| `loop` | the chosen mode exactly | what the frozen model does on its own when it drives its own forecasts |
| `guard` | the chosen mode under a safety speed cap that stops the ego about 3 m behind any stopped object in its path | whether MTR's modes follow a braking history, and whether the guide then picks the stop |

The open-loop run of 2026-11-07 (`outputs/doplan_scenes_edit/obstacle_compare.csv`) is the third
column of every comparison; it is not re-run.

## 3. The loop (`src/sim/closed_loop.py`)

Per arm, from scenario step `t0 = 20` (the first step with 2 s of history, scene time 0.0 s) to the
horizon (scene time 12.0 s, step 140), every `period` steps (5 steps = 0.5 s, MTR's own grid):

1. **Splice.** A copy of the edited scenario in which the ego's track is: recorded for steps
   `<= t0`, executed for `t0 < k <= t`, and a constant-speed, constant-heading extrapolation of
   the state at `t` for `k > t` (valid everywhere; velocity = speed x (cos, sin) heading).
   `tracks_to_predict` holds the ego only (one target instead of 96, so a container run is short).
   The extrapolated future is only there so UniTraj builds a complete sample; nothing downstream
   reads it as a reference.
2. **Predict.** `scenes.edit.write_database` writes the spliced scenario as
   `data/scenarionet/closed_loop_<arm>/` (nested layout, numpy 1 pickle). A persistent predictor
   in one mtr container (`src/mtr/closed_loop_server.py`, mounted into the container at run time,
   started once per run) loads the model and the checkpoint once and then serves requests through
   files on the shared mount: `closed_loop_server/requests/<id>.json` names the database, the
   scenario file, the object and the step; the server runs UniTraj's own preprocessing on that
   scenario (`preprocess`, `process`, `postprocess` of the dataset class, no cache), keeps the
   samples of the object at the step, calls the model's `predict_step`, and writes
   `results/<id>.pt` with predict.py's fields (or `<id>.error`). The host copies the answer into the
   run directory as `<sid>___ego___<t>___.pt`. Measured on Scene 7: model ready in 5 s, 0.4 to 0.9 s
   per prediction, and the predictions equal the batch pipeline's to 3 cm (a full `l-mtr mtr` run
   of the same database takes about 280 s, nearly all of it Lightning, DDP and preprocessing-pool
   start-up; it remains available as `--predictor container`). The predictor is an injectable
   callable `predict(scenario, step) -> pred`, so the loop runs in tests with a fake.
3. **Re-rank.** Instruction at scenario time `t/10` from the scene's guide
   (`scene7_guide.json`: stages and texts; `scenes.guide.instruction_at`). Intent = the rule
   intent of the instruction's first action clause, as a one-hot distribution. Features, lane
   labels and stop flags from `rerank.geometry.mode_features` and `scenario.lanes.mode_manoeuvres`
   on the prediction (whose `gt_trajs` history is now the executed one), gate from
   `rerank.fusion.gate_open`, fused scores from `compat` and `fuse` with the default `Config`.
   Chosen mode = argmax of the fused scores when the gate is open, else MTR's top-1 (the rule of
   `rerank_pairs`). No instruction active: MTR's top-1.
4. **Execute.** `sim.toysim.simulate` runs the chosen mode's 60 waypoints from the ego's current
   state; the first `period` outputs become the executed states of steps `t+1 .. t+period`. In the
   `guard` arm the simulator's target speed is capped by `obstacle_guard` (section 4).
5. **Check.** Oriented-box overlap of the executed ego against the replayed agents (`boxes_overlap`)
   at each executed step: a collision ends the arm. Otherwise continue until the horizon.

Per decision the table `steps.csv` records: arm, step, scene time, instruction, intent, gate,
MTR scores and fused scores per mode, lane label, stop flag, final speed and clearance to the
obstacle per mode (`scenes.edit.obstacle_clearance`), MTR's top-1, the chosen mode, the stop mass
(MTR probability on modes that stop short of the obstacle, as `edit.mode_summary`), the ego's
speed and its gap to the obstacle, the prediction file, and after execution the collision flag.
`ego.csv` holds the ego's track step by step with its source (recorded, executed). `summary.json`
and `summary.md` hold the per-arm outcome (section 5).

## 4. The safety speed cap (`guard` arm)

`toysim.simulate` gets an optional `speed_cap(xy, heading, i) -> float`; when given, the target
speed of each simulator step is `min(plan speed, cap)`. Everything else in the tracker is
unchanged, so the `loop` arm and every existing caller behave as before.

`obstacle_guard(agents, step0, cfg)` returns such a function: among the agents valid at the
executed step whose centre lies ahead of the ego within `guard_corridor_m` (1.8 m, the guide's lead
corridor) of the ego's heading line and whose speed is below `stop_speed_mps`, take the nearest;
with `gap` = distance along the heading minus half the agent's length minus half the ego's length,
cap = `sqrt(2 * guard_decel * max(0, gap - guard_stop_m))` with `guard_decel` 2.0 m/s^2 (a comfortable brake, so that the braking phase is long enough to enter the 2 s history) and
`guard_stop_m` 3.0 m. No such agent: no cap. The three numbers live in `core.config.Config`.

## 5. What is measured

Per arm: collision (and at which step), the ego's final gap to the obstacle (stop distance when it
stopped), the minimum gap, the first decision at which the stop mass exceeds 0.5, the mean stop mass
over decisions with the obstacle present and the ego moving, the number of decisions where the
guide changed the top-1, and the number of decisions where the chosen mode stops. The open-loop
column uses the same quantities from `obstacle_compare.csv` where they exist (stop mass, top-1
clearance). ADE against the recorded future is not reported: the driver never saw the car and the
loop leaves the recorded path by design.

Figure `closed_loop.png`: ego speed, gap to the obstacle and stop mass against scene time for
both arms, the open-loop stop mass as the reference line, the guide's stages as bands.

## 6. Video (`src/sim/closed_loop_video.py`)

One video per arm (`outputs/videos/scene7_closed_loop_<arm>.mp4`, 10 frames per second of scene
time), in the layout of the earlier language video: the map and the replayed agents, the obstacle
in red, the ego at its *executed* pose with its executed trail, at the latest decision the five
modes (MTR top-1 blue, chosen crimson, others faint), the active instruction, intent and gate in
the title; beside it the MTR and fused scores of the five modes with their labels; below, the
guide's stages on a timeline with a cursor. The script is a module with a command, not a
scratchpad file.

## 7. Commands and files

- `./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes_edit --guide
  outputs/doplan_scenes_edit/scene7_guide.json --obstacle obs_car --arm loop --arm guard
  --out outputs/closed_loop_scene7` (also `--period-s`, `--horizon-s`, `--open-loop
  outputs/doplan_scenes_edit/obstacle_compare.csv` for the reference column).
- `./l-mtr closed-loop video --scenarionet ... --run outputs/closed_loop_scene7 --arm guard
  --out outputs/videos/scene7_closed_loop_guard.mp4`.
- `src/sim/closed_loop.py`, `src/sim/closed_loop_video.py`, `src/commands/closed_loop.py`; the
  `speed_cap` parameter in `src/sim/toysim.py`; three guard numbers in `src/core/config.py`.
- Tests `tests/sim/test_closed_loop.py` (splice, guard, one loop with a fake predictor that
  offers a stopping mode, collision ends the arm, summary) and a `speed_cap` test in
  `tests/sim/test_toysim.py`. No test needs Docker.
- Outputs `outputs/closed_loop_scene7/<arm>/` (steps.csv, ego.csv, pt/), `summary.md/.json`,
  `closed_loop.png`; videos in `outputs/videos/`. README: a results section and the command block.

## 8. Limits

The guide's stage times still come from the recorded drive except the obstacle trigger. Replayed
agents do not react to the ego. Decisions sit on MTR's 5-step grid. The persistent predictor is a
plain script mounted into the container; it is also copied into the image at the next build
(`docker/Dockerfile` copies `src/mtr/`). The speed cap is a
safety layer of the simulator, not of the planner: in the `guard` arm the question is whether MTR
and the guide follow the braking, not whether they start it.

## 9. Outcome (2026-11-09)

Built and run on Scene 7 with the parked car (`outputs/closed_loop_scene7/`, videos in
`outputs/videos/`). The per-decision container run of section 3 turned out to cost about 280 s,
nearly all Lightning, DDP and preprocessing-pool start-up, so the design gained the persistent
predictor (`src/mtr/closed_loop_server.py`, 5 s to load, 0.4 to 0.9 s per prediction, equal to the
batch pipeline to 3 cm); both arms then ran in under a minute.

- **MTR follows a braking history within one decision.** In the `guard` arm the cap begins to
  bind at 8.5 s; at 9.0 s, with 0.5 s of braking in the history, the stop mass jumps from 0.01 to
  0.60, then 0.86 and 0.99, and MTR's own top-1 is a stopping mode with 4 to 5 m of clearance. The
  ego stops at 10.3 s, 3.0 m behind the car.
- **MTR does not start braking on its own.** In the `loop` arm the stop mass stays at or below
  0.24 until the car is 1.3 m away (10.0 s: 0.41, 10.5 s: 0.91 with the ego still at 1.9 m/s); the
  ego hits the car at 10.7 s at 1.8 m/s, where the recorded driver passed at 6.0 m/s.
- **The guide's picks brake too late.** It moves the top-1 at 13 of 22 decisions, always to a
  mode whose last 0.5 s is below 1 m/s, but those modes roll on at about 4 m/s and stop at the end
  of the horizon, from 6.5 s inside or beyond the car (chosen clearance -2.1 m at 7.0 s). The
  label table has no clearance term; that is the next addition.
- **After the stop MTR expects the ego to go.** From 10.5 to 11.5 s it predicts staying put (0.96
  to 0.99); at 12.0 s, after 1.7 s at rest, the top-1 creeps 2.8 m and three modes at 0.12 drive
  through the parked car. The stationary car in the input does not change that prior.

Spec deviations: the predictor is a server, not a per-decision run (section 3.2 updated);
`guard_decel` is 2.0 m/s^2, not 3.0, so that the braking phase lasts long enough to enter the 2 s
history. Details in README, results section of 2026-11-09.
