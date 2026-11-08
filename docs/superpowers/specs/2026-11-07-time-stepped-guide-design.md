# Time-stepped language guide for a scene (design, 2026-11-07)

## 1. Problem

The re-ranking runs of 2026-10-24 and 2026-10-26 apply a doPlan instruction to every MTR
prediction inside its annotation window. The windows are long (Scene 7: 42 to 67 s) and say
nothing about *when* the obstacle or landmark the instruction refers to is actually in front of
the car. On Scene 7, "get behind the black suv at the stoplight" therefore picks a stopping mode
while the driver is still in the right turn at the stop sign (0.5 to 3.5 s: top-1 ADE 1.1 -> 3.2 m
up to 0.9 -> 5.3 m) and only helps once the car is braking for the light (8.5 to 10 s). The
experiment is not aware of the obstacle in time.

## 2. Goal

Build an experiment setting from the given scene video (Scene 7 of the teammate's list) in which
the language guide is given **per time step**, aligned to what is in front of the car at that
step, and measure the re-ranker with that guide against the two existing arms (MTR alone,
doPlan windows).

## 3. What "the video" is here

The camera video of the clip is not in the repository. The scene exists as the converted
ScenarioNet scenario `3e1942159626505c` (log `2021.07.16.21.17.55_veh-26_03772_03842`, 201 steps
at 10 Hz, 95 tracked objects, 1281 map features), which starts 2 s before the teammate's start
timestamp. Everything a passenger would see is reconstructed from that scenario: the ego motion,
the other vehicles and pedestrians, the lane graph (lane ends at intersections, crosswalks). The
log's `traffic_light_status` table is empty for these frames, so the traffic light itself is
inferred from the ego stopping 10 m before the end of its lane at an intersection.

## 4. Components (`scripts/doplan_lang/scene_guide.py`)

### 4.1 Timeline

`timeline(scenario, graph, cfg)` returns one row per scenario step with the observable state:
ego position, heading, speed, distance travelled; the ego's lane and whether it is a street lane
or a connector; `stop_line_m`, the remaining length of the current street lane when its exits are
connectors (an intersection ahead), else NaN; the lead vehicle (nearest vehicle ahead along the
ego's own path within 1.8 m lateral and 80 m) with its gap and speed; the nearest pedestrian with
its distance and side.

### 4.2 Stages

`segment_motion(ts, speed, heading, stop_line_m, cfg)` labels every step and merges runs into
stages. Rules, with thresholds fixed before looking at the result:

| stage | rule |
|---|---|
| `stopped` | speed < 1 m/s (the lane module's `stop_speed_mps`) |
| `turn_left` / `turn_right` | heading change over the next 2 s >= 10 deg (sign gives the side) |
| `stop` | straight steps that precede a standstill while `stop_line_m` <= 35 m (fallback when the lane gives no stop line: from the last speed maximum before the standstill) |
| `proceed` | straight steps after a standstill that followed a `stop` stage |
| `straight` | everything else while moving |

Runs of 0.5 s or less are merged into the following stage (adjacent runs of one kind are then
coalesced), so pulling away from the stop sign into the turn belongs to the turn.

Revision after the first pass on Scene 7: the first thresholds were 0.5 m/s and 1 s. The recorded
driver never fully stops at the light (minimum 0.29 m/s for 0.3 s), so no standstill and no stop
stage were found. The standstill threshold was moved to the project's existing stop definition
(1 m/s, `Config.stop_speed_mps`) and the minimum run to 0.5 s; both changes were made after seeing
that result and are recorded here for that reason.

### 4.3 Guide

Each stage carries one instruction. Default texts: "Take a right." / "Take a left." / "Keep going
straight in this lane." / "Slow down and stop ahead." / "Go straight." A per-scene texts CSV
(`stage,instruction`) supplies the landmark words; for Scene 7: "Take a right at the stop sign.",
"Slow down and stop at the light ahead.", "Go straight when the light turns green." All texts were
checked to label as turn_right / straight / stop / straight under both the keyword rules and the
trained classifier.

`guide_rows(stages, ...)` writes the stages as doPlan-schema rows (`annotation_id, clip_id,
start_frame, end_frame, window_duration_sec, passenger_instruction, referential_label, is_blank,
annotator_id`) with frames at 5 per second from the log start; consecutive windows do not
overlap (`end_frame = next start_frame - 1`), because the pair builder treats both ends as
inclusive. `merge_release(release_csv, rows, clip_id)` replaces the clip's doPlan rows with the
guide rows and leaves every other clip untouched, so the word2vec and classifier training set is
unchanged.

### 4.4 Comparison

`compare(scene_csvs)` reads the per-scene moment tables of several runs and gives, per moment,
the MTR top-1 ADE, each run's fused top-1 ADE (mean over the instructions active at that
moment) and how many rows changed; plus means over the horizon. `plot_guide` draws the timeline
(speed, stop-line distance, lead gap, pedestrian distance, stage bands) over the per-moment ADE
of the three arms.

## 5. Experiment arms

| arm | instruction table | models |
|---|---|---|
| MTR | none | pretrained MTR |
| doPlan windows | `release_annotationsV1.csv` (existing run `outputs/doplan_scenes`) | word2vec + classifier trained with both scene logs held out |
| time-stepped guide | release CSV with the Scene 7 rows replaced by the guide rows | the same `word2vec.kv` and `intent_clf.joblib` copied from the existing run |

Same lambda (1.0), same gate, same lane-grounded compatibility. Horizon 12 s from the scene
start (25 moments, every full 6 s future lies inside the 20 s scenario). Metrics: per-moment
top-1 ADE and FDE, lane compliance, and the toy simulator's completion / collision / off-lane on
the guided pairs.

## 6. Caveat stated up front

The stage boundaries come from the recorded drive (the turn's heading change, the standstill at
the light), so the guide has oracle timing. The triggers are nevertheless observable quantities
(stop-line distance, heading change), and the result is the headroom of a time-aware guide, not a
deployable trigger. The same script produces the timeline for any converted scene.

## 7. Files

- `scripts/doplan_lang/scene_guide.py`, tests in `scripts/doplan_lang/tests/test_scene_guide.py`
- `outputs/doplan_scenes/scenes/scene7/scene7_timeline.csv`, `scene7_guide.csv`, `scene7_guide.json`,
  `scene7_guide.md`, `scene7_texts.csv`, `scene7_guide.png`
- `outputs/doplan_scenes_guided/`: `guide_scene7.csv` (merged release CSV), run_all outputs, `scenes/scene7/`
  (guided report at 12 s), `baseline_h12/scene7/` (doPlan windows at 12 s), `toysim/`, `compare.md`,
  `compare.csv`, `scene7_guide_compare.png`
- README sections 4.4 (results) and 5.9 (commands)

## 8. Outcome (2026-11-07)

Over the 25 moments from 0 to 12 s: mean top-1 ADE 2.97 m (MTR), 3.06 m (doPlan windows), 2.27 m
(guide); the guide changes 7 moments, 6 of them closer to the recorded path. Details in README 4.4.
