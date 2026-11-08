# Scene editing: obstacles at a chosen time and place (design, 2026-11-07)

## 1. Goal

A pipeline "video input -> environment -> encoder input": the scene (clip id and start timestamp,
i.e. what the video shows) selects the environment; the user adds obstacles at a time and place
given in video terms (seconds from the scene start, metres ahead of and beside the car); the
modified environment is fed to MTR's encoder, and the guide, re-ranker and simulator are re-run
to show the difference the obstacle makes.

## 2. Where the environment comes from

The video itself carries no geometry. The environment is the ScenarioNet scenario converted from
the nuPlan log the clip was recorded in: `tracks` (every agent's position, heading, velocity,
size and validity per 0.1 s step), `map_features` (lanes, connectors, crosswalks, edges) and
`metadata`. The scenario pickles are plain Python dicts with numpy arrays (no MetaDrive classes),
so a copy edited on the host loads in the MTR container unchanged. UniTraj feeds every track of
type VEHICLE, PEDESTRIAN, CYCLIST or OTHER within the agent cap to the encoder, nearest first.

## 3. Components (`scripts/doplan_lang/scene_edit.py`)

### 3.1 Obstacle specification (JSON list)

| field | meaning |
|---|---|
| `id` | track id, e.g. `obs_car` |
| `kind` | `VEHICLE`, `PEDESTRIAN` or `TRAFFIC_CONE` (sizes default per kind) |
| `t_on`, `t_off` | seconds from the scene start during which the obstacle exists (valid flag) |
| `anchor_t` | the video time at which the placement is measured from the ego (default `t_on`) |
| `ahead_m` | arc length along the ego's recorded path from the ego's position at `anchor_t` |
| `lateral_m` | offset from that path, positive to the left |
| `speed_mps` | 0 for a parked obstacle; otherwise it moves forward along the ego's path at that speed |

Heading is the path heading at the obstacle's position. Beyond the end of the recorded path the
last heading extrapolates.

### 3.2 Functions

- `place_obstacle(scenario, spec, scene_offset_s)`: a track dict in the native layout (state
  arrays of the scenario's length, `valid` 1.0 inside the window and 0.0 outside, metadata with
  `nuplan_type` per kind).
- `add_obstacles(scenario, specs, scene_offset_s)`: deep copy with the tracks appended at the end
  (existing `track_index` values in `tracks_to_predict` stay valid) and `object_summary` /
  `number_summary` updated.
- `write_database(scenario, dst_dir, filename)`: a flat ScenarioNet database (`dataset_summary.pkl`,
  `dataset_mapping.pkl`, the pickle), the layout `scripts/subset_scenarionet.py` already writes.
- `obstacle_clearance(traj_xy, obstacle_track, step0)`: smallest distance between a predicted
  trajectory and the obstacle's box over the horizon (centre distance minus half the obstacle's
  length), used to say whether a mode runs into it.
- `compare` command: per moment, for the unedited and the edited run, the MTR top-1's final speed,
  path length and clearance to the obstacle, the MTR probability mass on modes that stop short of
  it, and the re-ranked top-1's clearance; plus a figure of the five modes before and after the
  edit at chosen moments with the obstacle drawn.

### 3.3 Guide integration (`scene_guide.py`)

`segment_motion` takes an optional `blocked_m` array: the gap to a lead object whose speed is
below the standstill threshold. Steps where `blocked_m <= stop_trigger_m` are labelled
`stop_obstacle`, which takes precedence over turn and straight labels and needs no standstill of
the recorded ego (the recording cannot know about an added obstacle). `build` derives `blocked_m`
from the timeline's lead vehicle columns. New stage text: "Slow down and stop behind the car
ahead." (intent stop under both the rules and the classifier).

## 4. Experiment on Scene 7

One parked vehicle, placed 30 m ahead of the ego's position at 4.0 s (just after the right turn),
in the ego's lane, present from 3.0 s to the end of the scenario. The recorded driver passes that
point at about 9.3 s, so from 4 s on MTR's encoder sees a stopped car 30 m ahead closing at the
ego's speed.

Steps: `scene_edit` writes `scenarionet_data/nuplan_scenes_edit/`; `mtr` runs on it (new cache,
one scenario); `scene_guide build` on the edited database (the obstacle enters the timeline as a
stopped lead vehicle and opens a `stop_obstacle` stage); `run_all` with the merged guide CSV and the
copied models; `scene_report` at 12 s; `toysim` (the obstacle is replayed as a static box, so the
MTR top-1, the re-ranked top-1 and the recorded future are all checked against it);
`scene_edit compare` against the unedited guided run.

What counts as "a difference": MTR's probability mass moving to braking modes once the obstacle
is in range; the re-ranked top-1 stopping short of the obstacle where MTR's top-1 or the recorded
future runs into it; the guide's stop stage starting from the obstacle, not from the recorded
standstill.

## 5. Limits

ADE against the recorded future is not a valid score after the edit (the driver never saw the
obstacle). Replayed agents do not react to the obstacle either. The map cannot be edited this way.
Obstacles are boxes with a constant heading along the ego's path; a crossing pedestrian would need
a path of its own (not in this version).

## 6. Files

- `scripts/doplan_lang/scene_edit.py`, tests in `scripts/doplan_lang/tests/test_scene_edit.py`,
  additions to `scene_guide.py` and its tests
- `outputs/doplan_scenes/scenes/scene7/scene7_obstacles.json` (the specification)
- `scenarionet_data/nuplan_scenes_edit/` (edited database, MTR cache and predictions; not in git)
- `outputs/doplan_scenes_edit/` (guide, run_all, scene report, toysim, `compare.md`, figures)
- README sections 4.5 and 5.10

## 7. Outcome (2026-11-07)

Pipeline built and run on Scene 7 with one parked car. Two things learned on the way: the host's
numpy 2 pickles do not load in the MTR container (numpy 1), so the editor writes numpy 1 module
paths; and the project's loaders glob one level of subdirectories, so the editor writes the
converter's nested layout. The obstacle reaches the encoder (confirmed in the UniTraj cache) and
MTR's output changes from 3.0 s on, but no mode stops behind the car: stop mass 0.00 from 3.5 to
9.0 s, MTR top-1 runs into it at 13 of 19 moments, as does the re-ranked top-1 (the guide's
`stop_obstacle` stage opens correctly at 3.0 s but has no safe mode to pick except at 3.0 s).
Simulator collisions 0.40 (MTR), 0.40 (re-ranked), 0.55 (recorded). Next step: a stop-short
candidate or a clearance term in the compatibility table. Details in README 4.5.
