# Language-Guided Planning for Self-Driving Cars

Motion forecasting with MTR on nuPlan driving logs, and re-ranking of the predicted ego
trajectories with the passenger instructions of the doPlan dataset. A passenger says "make a left
turn at the next stop sign"; a frozen forecaster offers five scored futures for the next 6 s; the
instruction, timed to what is in front of the car, picks among them.

UCSD ECE 191 team project, Fall 2026. Team: Hyungjun Doh and Yushan Xian (lead).
Advisor: Prof. Mohan Trivedi. Everything in this repository was built and verified on one machine:
Windows with WSL2 and Docker Desktop, NVIDIA RTX 5070 Ti.

![What the system does](assets/media/system_overview.png)

Contents: [Setup](#setup) · [Commands](#commands) · [Configuration](#configuration) ·
[What the system does](#what-the-system-does) · [Results](#results) ·
[Reproducing the pipeline](#reproducing-the-pipeline) · [Tests](#tests) · [Code map](#code-map) ·
[Known issues](#known-issues) · [Next steps](#next-steps) · [References](#references)

## Setup

Requirements: Windows with WSL2 (Ubuntu) and Docker Desktop with GPU passthrough (Compose 2.30 or
newer, for `gpus: all`); an NVIDIA RTX 50-series GPU (the images target `sm_120`, CUDA 12.8 and
PyTorch 2.7.1 live inside them, only the Windows display driver is on the host); Python 3.10 or
newer on the host for the language side, which needs no GPU.

```bash
git clone <this repository> && cd ece191-language-guided-planning
python3 -m pip install -r requirements.txt       # host side: gensim, scikit-learn, pandas, matplotlib; torch only reads the .pt files
./docker/run-docker.sh setup                     # docker/.env from .env.example; data/ and outputs/
./docker/run-docker.sh build gpu && ./docker/run-docker.sh run gpu    # CUDA check: GPU name, capability (12, 0), SUCCESS
./docker/run-docker.sh build mtr                 # Valeo4Cast MTR, its KNN and attention CUDA ops compiled for sm_120 (~10 min)
./docker/run-docker.sh build nuplan-convert      # nuplan-devkit (Python 3.9) and the ScenarioNet converter, CPU only
./l-mtr test                                     # 144 tests
```

Docker Desktop: Settings > General, "Use the WSL 2 based engine"; Settings > Resources > WSL
Integration, enable the Ubuntu distro; then `docker version && docker compose version` from WSL. If
`run gpu` fails, fix Docker Desktop's WSL 2 integration, not the MTR code. If the `mtr` build fails
to compile, keep the log and fix the indicated C++/CUDA API rather than downgrading PyTorch to the
CUDA 11.8 wheel, which does not support `sm_120`. The `mtr` image fetches Valeo4Cast at commit
`dce207347c140ed5cdaeac6c217eb00ee0634e71` and patches its loader for nuPlan (`src/mtr/`).

**Weights.** Download `pretrained_weights.zip` from
https://drive.google.com/drive/folders/1qzHdi6wIexiyrF03pZHPzz5h1LssqeX4 and extract it into
`data/weights/` (it contains `checkpoint_for_val_test.ckpt`), or point `HOST_WEIGHTS_DIR` in
`docker/.env` at a folder that holds it. `./l-mtr check` loads it against the model: missing,
unexpected and mismatched tensors must all be zero.

**Data.** `./l-mtr fetch` pulls single nuPlan logs and city maps out of the official archives with
HTTP range requests into `data/nuplan/`, so neither the 8.5 GB mini split nor the 150 GB train
archives are downloaded whole; the doPlan CSV goes to `data/nuplan/doplan/`. Converted databases,
MTR's cache and its predictions live in `data/scenarionet/<name>/`. The commands for each data set
are under [Reproducing the pipeline](#reproducing-the-pipeline).

Not in the repository because of size, with the size on the development machine and how to get
each back:

| Path | Size | How to regenerate |
|---|---|---|
| `data/weights/` | 2.8 GB | Download from the Google Drive link above. |
| `data/nuplan/` | 1.5 GB | `l-mtr fetch` and the doPlan CSV download (Reproducing the pipeline; the Las Vegas map is 0.5 GB of it). |
| `data/scenarionet/` | 8.5 GB | `l-mtr convert` then `l-mtr mtr` (Reproducing the pipeline); `nuplan_scenes/` is 3.1 GB of it. |
| `outputs/**/reranked_pt/`, `pairs.csv`, `reranked*.csv`, `word2vec.kv`, `intent_clf.joblib` | 1.8 GB | `l-mtr rerank` on the run's database. |
| `outputs/logs/` | 6 MB | Image build logs; recreated by building. |

## Commands

`l-mtr`, the dispatcher in the repository root, runs the modules of `src/commands` on the host, or
the project's containers through `docker/run-docker.sh`; `l-mtr <command> --help` lists a command's
flags.

| Command | Purpose | Command | Purpose |
|---|---|---|---|
| `l-mtr fetch` | nuPlan logs and maps out of the public archives | `l-mtr rerank` | the language chain on one database: align, gate, re-rank, evaluate |
| `l-mtr convert VAR=value ...` | nuPlan logs → ScenarioNet database (CPU container) | `l-mtr evaluate` | metrics of one `reranked.csv` |
| `l-mtr mtr DATABASE [ARGS]` | pretrained MTR on a database (GPU container) | `l-mtr toysim` | execute the selected trajectories in the toy simulator |
| `l-mtr inspect DATABASE` | every input and output tensor of the model | `l-mtr scene-report` | per-scene view of a run, moment by moment |
| `l-mtr check` | the checkpoint against the model | `l-mtr scene-guide build\|compare` | the time-stepped guide of a scene; runs compared per moment |
| `l-mtr toy-nuscenes` | the MTR path on the bundled nuScenes samples | `l-mtr scene-edit build\|compare` | obstacles into a scene; MTR's modes before and after |
| `l-mtr word2vec`, `intent`, `embedding` | word2vec, the intent classifier, the embedding probe | `l-mtr subset` | a small database cut out of a larger one |
| `l-mtr shell` | a shell in the mtr container | `l-mtr test [AREA]` | the test suite, or one area (`l-mtr test scenes`) |
| `l-mtr closed-loop run\|video` | the ego drives its own forecasts: MTR re-predicts from the executed history; video of an arm | | |

```bash
./l-mtr fetch --dest data/nuplan --log 2021.08.24.13.12.55_veh-45_00386_00472 --city us-pa-pittsburgh-hazelwood
./l-mtr convert                                  # every log of the mini split -> data/scenarionet/nuplan_toy
./l-mtr mtr nuplan_toy                           # -> data/scenarionet/nuplan_toy/output_MTR/*.pt
./l-mtr rerank --scenarionet data/scenarionet/nuplan_scenes --out outputs/doplan_scenes --no-pt
./l-mtr scene-report --scenarionet data/scenarionet/nuplan_scenes --run outputs/doplan_scenes
./l-mtr toysim --scenarionet data/scenarionet/nuplan_scenes --reranked outputs/doplan_scenes/reranked.csv --out outputs/doplan_scenes/toysim
./l-mtr scene-guide build --scenarionet data/scenarionet/nuplan_scenes --scene scene7 \
    --texts experiments/scenes/scene7/texts.csv --out outputs/doplan_scenes/scenes/scene7
```

### Options

The command line names the database, the run and the scene; every threshold and weight is in the
[configuration](#configuration) files.

| Option | Description |
|---|---|
| `--scenarionet DIR` | a ScenarioNet database: `dataset_summary.pkl` and `output_MTR/` (`data/scenarionet/<name>`) |
| `--nuplan DIR`, `--csv FILE`, `--scenes FILE` | nuPlan root, doPlan CSV (or a copy with a guide merged in), scenes table; defaults `data/nuplan`, its `doplan/release_annotationsV1.csv`, `experiments/scenes/scenes.csv` |
| `--out DIR`, `--run DIR` | where a run writes (`outputs/<run>`); the run a report, a simulation or a comparison reads |
| `--exclude-log LOG` | hold a log out of word2vec and classifier training (repeatable; replaces the six evaluation logs and forces retraining) |
| `--lam`, `--compat map\|geometry`, `--no-pt`, `--retrain` | `rerank`: fusion exponent, compatibility source, skip the 910 MB of re-scored `.pt` copies, retrain the models |
| `--scene NAME`, `--texts FILE`, `--merged-csv FILE` | `scene-guide build`: the scene of `--scenes`, its landmark wording, the release CSV with the guide merged in |
| `--obstacles FILE` | `scene-edit build`: the JSON list of obstacles |
| `--horizon-s`, `--tol-s`, `--plot-every-s` | `scene-report`: how long after the scene start, the match tolerance, the plot spacing |
| `--max-pairs N`, `--seed` | `toysim`: a random sample of pairs |
| `--guide FILE`, `--obstacle ID`, `--arm loop\|guard`, `--period-s`, `--horizon-s`, `--predictor server\|container`, `--open-loop FILE` | `closed-loop run`: the scene's `<scene>_guide.json`, the obstacle the gaps refer to, the arms, the decision period, the last decision, one container with the model loaded once or one `l-mtr mtr` run per decision, the open-loop `obstacle_compare.csv` as the reference column |

The container commands take their knobs as `VAR=value` words (`l-mtr convert`) or trailing Hydra
arguments (`l-mtr mtr`, which caps a run at `debug_max_nb_scenarios=2` unless told otherwise):

| Converter variable | Effect |
|---|---|
| `NUPLAN_RAW_DIR`, `SCENARIONET_OUT`, `NUM_WORKERS` | input split under `/mnt/nuplan`, output database under `/mnt/scenarionet`, workers |
| `NUPLAN_SCENARIO_TOKENS=<tok>,<tok>` | one scenario per `lidar_pc` token instead of every tagged frame of the logs |
| `NUPLAN_DEFAULT_WINDOW=true` | 20 s from the anchor frame with no offset, so the scenario starts at the token's frame |
| `NUPLAN_INCLUDE_EDGE_SCENES=true` | keep the first two and the last two scenes of a log (about 15 s each), which the devkit's query drops |
| `NUPLAN_TIMESTAMP_THRESHOLD_S`, `NUPLAN_REMOVE_INVALID_GOALS=true` | spacing between scenarios of one type (upstream 20 s); restore the devkit's mission-goal filter |

## Configuration

Every tunable number is a field of `Config` in `src/core/config.py`, which every stage reads;
`GuideConfig` in `src/scenes/guide.py` holds the stage rules of the time-stepped guide. The inputs a
scene run takes are files under `experiments/scenes/`. Nothing is read from the environment but the
two roots.

| Where | What it sets |
|---|---|
| `src/core/config.py`, word2vec | vector size 100, window 5, minimum count 2, 50 epochs, skip-gram, 10 negatives, seed 0 |
| `src/core/config.py`, timing | doPlan frame 0.2 s; 21 past states, row 20 is "now"; a prediction every 0.5 s |
| `src/core/config.py`, geometry (v1 table) | turn 2 m or 30 deg, lane change 1.5 m under 20 deg, straight within 1.5 m and 15 deg, stop under 3 m, floor 0.02 |
| `src/core/config.py`, gate and fusion | a plausible mode scores >= 0.05; a fork is 4 m or 20 deg of spread; lambda 1.0 |
| `src/core/config.py`, lane graph | assignment within 3 m and 90 deg, inside bonus 1 m, 2 s tail, neighbour move 1.5, route cap 8, stop under 1 m/s; compatibility from `map` (or `geometry`) |
| `src/core/config.py`, evaluation and simulator | compliance 1 m, 1000 bootstrap draws, 12 example plots; 0.1 s step, 4 m/s² acceleration, curvature 0.2, look-ahead 3 to 10 m, ego 5.176 x 2.297 m, off-lane 2 m |
| `src/core/config.py`, `EVAL_LOGS` | the six doPlan logs held out of word2vec and classifier training |
| `src/scenes/guide.py`, `GuideConfig` | standstill 1 m/s; turn 10 deg over 2 s; stop trigger 35 m; minimum stage 0.5 s; lead vehicle within 1.8 m of the path and 80 m |
| `experiments/scenes/scenes.csv` | the scenes: `scene, clip_id, start_us` (a nuPlan log and a lidar timestamp in microseconds) |
| `experiments/scenes/<scene>/texts.csv` | `stage, instruction`: the guide's wording with the scene's landmarks |
| `experiments/scenes/<scene>/obstacles.json` | the obstacles of `scene-edit build` (fields below) |
| `docker/.env` | the host folders the containers mount: `HOST_WEIGHTS_DIR`, `HOST_NUPLAN_DIR`, `HOST_SCENARIONET_DIR`, `HOST_RESULTS_DIR` |
| `LMTR_DATA`, `LMTR_OUTPUTS` | environment variables that move `data/` and `outputs/` (`src/core/paths.py`) |

Obstacle fields: `id`, `kind` (`VEHICLE`, `PEDESTRIAN`; `TRAFFIC_CONE` is replayed by the simulator
but UniTraj maps it to an unset type and drops it from the encoder input), `t_on` / `t_off` (scene
seconds), `anchor_t` (when the placement is measured, default `t_on`), `ahead_m` along the ego's
recorded path, `lateral_m` (+ left), `speed_mps` (0 parked, else it moves forward along the path),
optional `length_m` / `width_m` / `height_m`. The ego's recorded track and the map are not changed,
so ADE against the recorded future is not meaningful for an edited scene; use the clearance and
collision columns of `obstacle_compare.md` and `toysim.md`.

## What the system does

A passenger says "make a left turn at the next stop sign". A motion forecaster already predicts
several plausible futures for the ego vehicle, each with a probability. This project asks whether
the instruction can pick the right one.

The forecaster is MTR (Motion Transformer) as packaged by Valeo4Cast / UniTraj, pretrained and
not retrained here. It takes 2 s of history (21 states at 10 Hz) plus the map and predicts
5 candidate trajectories ("modes") over the next 6 s (60 states), each with a score. The language
side turns an instruction into an intent distribution and re-scores the 5 modes.

*Solid boxes and arrows are implemented; dashed ones are planned. (1) nuPlan logs give agent
history and the vector map, doPlan gives instruction text with annotation windows; scenario
conversion puts both on one clock. (2) The frozen MTR produces five scored 6-second futures; the
instruction goes through a mean 100-D word2vec embedding and a 7-class manoeuvre classifier, the
prediction timestamps are matched to the instruction windows, and the existing trajectories are
re-ranked by MTR confidence plus a language score weighted by lambda. (3) The selected 6-second
trajectory is scored open-loop against the recorded ego future: ADE, FDE and directional
compliance. (4) Not yet evaluated: road, collision and dynamics checks on the candidates, event
and landmark tracking so an instruction applies only when its stop sign or light is near, and a
tracking controller in a simulator for closed-loop runs.*

The same chain in terms of the images and files of this repository:

```
nuPlan .db logs + city maps ──► nuplan-convert (CPU image) ──► ScenarioNet .pkl
                                                                     │
                                                                     ▼
                                                      mtr (GPU image): pretrained MTR
                                                                     │
                                                       5 ego modes with MTR scores
                                                                     │
doPlan instructions ──► word2vec ──► intent classifier ──► P(intent) ─┤
(text + time windows)                 turn_left / turn_right /        │
                                      lane_left / lane_right /        ▼
                                      stop / straight / other   src/ (host Python):      
                                                                align, gate, re-rank, evaluate
```

Three ideas carry the re-ranking:

- **Intent from text.** Skip-gram word2vec (100 dimensions) is trained on the doPlan instruction
  corpus. A logistic-regression classifier on mean word vectors maps a clause to one of seven
  intents. Labels come from keyword rules (weak supervision); the six evaluation logs are held out
  of training.
- **Geometric compatibility.** Each MTR mode is described in the ego frame by its endpoint
  lateral offset, heading change and path length. A compatibility table turns those into how well
  the mode fits each intent.
- **Decision-point gating.** The fused score is `softmax(log s_MTR + lambda * log c_intent)`,
  applied only where the plausible modes actually fork (endpoint spread over 4 m or heading spread
  over 20 degrees). Elsewhere MTR's ranking is kept. The gate exists because doPlan instructions
  refer to manoeuvres that start a median 24.6 s after they are spoken, far beyond MTR's 6 s
  horizon.

### Modules

| Module | Where | What it does |
|---|---|---|
| CUDA / PyTorch base image | `docker/Dockerfile` (target `gpu`) | CUDA 12.8.1 + PyTorch 2.7.1 built for Blackwell (`sm_120`). `src/mtr/gpu_smoke.py` proves GPU access. |
| MTR image | `docker/Dockerfile` (target `mtr`), `src/mtr/` | Valeo4Cast at a pinned commit with its KNN and attention CUDA extensions compiled for PyTorch 2.7; `patch_valeo4cast.py` adds the nuPlan map types; `run_inference.sh`, `inspect_io.py`, `check_checkpoint.py`, `check_ops.py`, `plot_prediction.py` run the model, verify the checkpoint and the ops, report every tensor, plot forecasts; `closed_loop_server.py` keeps the model loaded in one container and answers prediction requests through the shared mount (the closed loop). |
| nuPlan converter image | `docker/Dockerfile.nuplan`, `src/ingest/` | nuplan-devkit (Python 3.9) plus the ScenarioNet converter, patched (`patch_convert.py`) to work with one city map, short logs and chosen tokens; `convert.sh` runs it. |
| Data fetcher | `src/ingest/fetch.py` | Pulls single logs and maps out of the official nuPlan archives with HTTP range requests. |
| Core | `src/core/` | `paths.py`: the data and output roots; `config.py`: every tunable number and name. |
| Language | `src/language/` | `text.py`, `word2vec.py`, `intent.py`, `embedding_space.py`: instruction text to an intent distribution. |
| Scenario | `src/scenario/` | `align.py`: doPlan windows, nuPlan logs and MTR predictions on one clock; `lanes.py`: the lane graph of a scenario. |
| Re-ranking | `src/rerank/` | `geometry.py`, `fusion.py`, `evaluate.py`, `pipeline.py`: features, gate and fusion, metrics, the chain. |
| Scenes | `src/scenes/` | `report.py`, `changed.py`, `guide.py`, `edit.py`: per-scene reports, the time-stepped guide, obstacles. |
| Simulator | `src/sim/` | `toysim.py` executes a selected trajectory among the replayed agents and scores it; `closed_loop.py` lets the ego drive its own forecasts, MTR re-predicting from the executed history; `closed_loop_video.py` renders an arm. |
| Commands | `src/commands/` | One module per `l-mtr` command (argparse), `options.py` for the shared flags. |
| Tests | `tests/` | 153 pytest tests mirroring `src/` ([tests/README.md](tests/README.md)). |

The host-side packages, in pipeline order:

| File | Role |
|---|---|
| `language/text.py` | Instruction normalisation, tokens, clause splitting, keyword intent rules (weak labels). |
| `language/word2vec.py` | Trains gensim skip-gram word2vec on doPlan text; writes `word2vec.kv` and a report. |
| `language/intent.py` | Mean-word2vec clause vectors and the logistic-regression intent classifier; 5-fold CV report. |
| `language/embedding_space.py` | Probe of the learned embedding space (left/right axis, representative commands). |
| `scenario/align.py` | Puts doPlan time windows and MTR predictions on the same nuPlan log clock (verified to 3 mm); finds a log's `.db`. |
| `scenario/lanes.py` | Lane graph of a ScenarioNet scenario: which lane a point is on, the cheapest route between two lanes, the manoeuvre label of a trajectory (turn, lane change, straight, stop) read off the map; the map drawing shared by the figures. |
| `rerank/geometry.py` | Per-mode ego-frame features (lateral offset, heading change, length) and intent compatibility: from lane labels (default) or from the v1 sigmoid table. |
| `rerank/fusion.py` | Decision-point gate and log-linear fusion of MTR scores with compatibility; reads the prediction files. |
| `rerank/evaluate.py` | Top-1 ADE/FDE, minADE, directional and lane compliance, counterfactual consistency, cluster-bootstrap CIs, example plots. |
| `rerank/pipeline.py` | The whole chain on a ScenarioNet database (`l-mtr rerank`). |
| `scenes/report.py` | Per-scene view: MTR modes from a given log timestamp onwards, before and after re-ranking. |
| `scenes/changed.py` | Original (MTR top-1) against re-ranked top-1 path at every moment where it changed, on the recorded drive and the lane geometry. |
| `scenes/guide.py` | Time-stepped guide: what the ego sees per step, stages of the drive, one instruction per stage as doPlan rows. |
| `scenes/edit.py` | Obstacles at a chosen time and place into a scenario; the edited database; MTR's modes before and after. |
| `sim/toysim.py` | Toy simulator: pure-pursuit tracker on a kinematic bicycle executes a selected 6 s trajectory among agents replayed from the log; scores completion, collision, off-lane, comfort and tracking error; an optional speed cap bounds its target speed. |
| `sim/closed_loop.py` | Closed loop: every 0.5 s the simulator executes the mode the guide picks, the executed states replace the ego's history, MTR predicts again (persistent predictor in the mtr container, or one run per decision); the `guard` arm's safety speed cap; per-decision table, summary, figure. |
| `sim/closed_loop_video.py` | Video of one arm: the environment replayed, the ego at its executed pose, the modes at the latest decision, scores before and after the language term, speed and stop mass, the guide's stages. |
| `core/config.py`, `core/paths.py` | Every tunable number and name; the data and output roots. |

### Hardware and environment

- NVIDIA RTX 5070 Ti (Blackwell, compute capability 12.0). Needs CUDA 12.8 and PyTorch 2.7.1
  (cu128); the CUDA 11.8 wheels the upstream code targets do not support it.
- Windows host with WSL2 (Ubuntu) and Docker Desktop with GPU passthrough. Only the Windows NVIDIA
  driver lives on the host; all CUDA libraries are inside the images.
- The converter runs on the CPU: the six evaluation logs convert in about 1.5 min with four
  workers. MTR inference on them takes about 50 min on the GPU (12,688 ego predictions, 222k
  predictions in total).
- The language module runs on the host in plain Python (gensim 4.4, scikit-learn 1.7). It needs
  torch only to read the prediction files.

## Results

### Forecasting pipeline (verified 2026-10-17)

All three images build and run. The pretrained checkpoint loads with zero missing or mismatched
tensors. On one Pittsburgh mini-split log, converted by `nuplan-convert` and predicted by `mtr`,
the first two scenarios yield 1049 prediction files covering 59 agents (vehicles, pedestrians and
one cyclist) at up to 29 prediction times each. Median minADE against the recorded futures is
about 0.5 m.

![MTR forecast on the Pittsburgh toy log](outputs/toy/nuplan_toy_forecast.png)

*One agent on the Pittsburgh log: observed history, recorded future (dashed) and MTR's five modes
with their probabilities.*

### Language re-ranking (run of 2026-10-24)

Data: six doPlan-annotated nuPlan mini logs (three Singapore, three Pittsburgh), 411 scenarios,
12,688 ego predictions, 90 instructions, 77,127 (instruction, prediction) pairs. The alignment
check passed on all 411 scenarios within 3 mm. The gate is open on 82.5% of pairs. Headline
numbers are over gated pairs (63,621 pairs at 2,835 distinct moments); confidence intervals
resample moments. Compliance is measured on the 13,952 pairs whose rule-labelled instruction is
lateral and whose recorded 6 s endpoint moved at least 1 m to that side.

| lambda | top-1 ADE before | after | ADE diff 95% CI | minADE | compliance before | after | compliance diff 95% CI | counterfactual |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 1.694 | 1.788 | [-0.008, +0.224] | 0.674 | 0.695 | 0.778 | [+0.045, +0.135] | 0.080 |
| 1.0 | 1.694 | 1.890 | [+0.069, +0.350] | 0.674 | 0.695 | 0.824 | [+0.080, +0.190] | 0.120 |
| 2.0 | 1.694 | 1.973 | [+0.133, +0.452] | 0.674 | 0.695 | 0.839 | [+0.092, +0.205] | 0.153 |
| 4.0 | 1.694 | 2.072 | [+0.217, +0.552] | 0.674 | 0.695 | 0.848 | [+0.097, +0.221] | 0.165 |

How to read it:

- Re-ranking makes the chosen mode follow the instructed direction more often (compliance +0.13
  at lambda 1) but moves it away from what the driver actually did (top-1 ADE +0.20 m). Both
  effects grow with lambda.
- At lambda 1 the top-1 mode changes on 14% of gated pairs. When it changes, the new mode heads
  toward the instructed side 87% of the time, yet in 47% of those moments the recorded driver was
  still going straight: the instructed turn lies later in its 30 to 500 s window. This is the
  temporal mismatch the doPlan paper reports (median 24.6 s).
- The word2vec classifier and the rules-only ablation are indistinguishable (they disagree on
  2.2% of pairs). In the embedding space `left` and `right` are each other's nearest neighbour
  (cosine 0.59). Direction is a low-variance keyword axis that the classifier still reads
  reliably: swapping left and right flips its prediction in 92.6% of turn clauses. Details in
  `outputs/doplan_lang/embedding_space/embedding_space.md`.
- 58% of the pairs come from one Singapore log with 57 annotations. Counterfactual consistency
  is low (0.12) because MTR rarely offers a mode on the opposite side.

![Example re-ranking](outputs/doplan_lang/plots/example_00_doplan_003079_376094b02e6f56b1_105.png)

*A typical case. The instruction says "make a left turn"; the gate is open, and fusion moves the
top-1 from MTR's straight mode (score 0.43) to the left-turn mode (0.12 to 0.88). The recorded
future (dashed) continues straight: the turn comes later in the instruction's window.*

#### Lane-grounded re-run (2026-10-27)

The scene run of the Las Vegas scenes run showed that the v1 compatibility table (ego-frame lateral offset and
final heading) can credit a stopping mode as a turn and a 2 m drift as a lane change. The second
iteration (`docs/superpowers/specs/2026-10-26-lane-grounded-metric-and-toysim-design.md`) reads
what a mode does off the lane graph of the ScenarioNet scenario instead: the lane under the ego,
the lane under the endpoint, and the cheapest route between them give `turn_left`, `turn_right`,
`lane_left`, `lane_right` or `straight`; a net speed under 1 m/s over the last 0.5 s gives `stop`.
The same labels define lane compliance: among pairs where the recorded driver performs the
instructed manoeuvre within 6 s by the lane graph, the fraction whose top-1 does too. Same six
logs, same pairs and gate; the v1 table is kept as the `classifier_geometry` variant.

| gated pairs, lambda 1 | before | lane-grounded table | v1 table |
|---|---|---|---|
| top-1 ADE (63,621 pairs) | 1.694 m | 1.898 m, +0.204 [+0.063, +0.364] | 1.890 m, +0.196 [+0.069, +0.350] |
| lane compliance (6,360 pairs) | 0.686 | 0.895, +0.210 [+0.120, +0.314] | 0.849, +0.164 [+0.085, +0.255] |
| directional compliance, v1 definition (13,952 pairs) | 0.695 | 0.776, +0.081 [+0.040, +0.136] | 0.824, +0.130 [+0.080, +0.190] |

How to read it:

- The ADE cost is the same under both tables. It does not come from the geometry of the chosen
  mode but from acting on an instruction whose manoeuvre lies later in its window; a better judge
  of geometry cannot fix a timing problem.
- When the driver does perform the instruction within the horizon, the lane-grounded top-1 agrees
  with the driver's lane 90% of the time against 69% for MTR alone and 85% for the v1 table. The v1
  table scores higher on its own directional metric because that metric rewards any sideways
  drift of 1 m, which the lane graph does not count as a lane change.
- Lane labels cover 82% of (pair, mode) rows. The rest end off every lane (parking areas, the
  edge of the map window) or end travelling against the lane direction, which is a reversing
  mode and rightly has no label; such modes get the floor compatibility.
- The rules-only ablation is again indistinguishable from the classifier (lane compliance 0.901).

Toy simulator on the same gated pairs (`outputs/doplan_lang/toysim/toysim.md`): each selected
6 s trajectory is executed by a pure-pursuit tracker on a kinematic bicycle among the agents
replayed from the log, and the recorded future is executed the same way as the reference.

| execution (63,621 gated pairs) | completion within 6 s (n) | collision | off-lane | tracking RMS |
|---|---|---|---|---|
| MTR top-1 | 0.188 (57,211) | 0.092 | 0.053 | 0.24 m |
| re-ranked top-1 | 0.344 (58,868) | 0.090 | 0.051 | 0.24 m |
| recorded future (40,341 with a full future) | 0.222 (36,840) | 0.001 | 0.004 | 0.12 m |

Differences re-ranked minus MTR: completion +0.137 [+0.101, +0.173], collision -0.001 [-0.006,
+0.003], off-lane -0.002 [-0.012, +0.006]. On the 9,947 pairs where the top-1 changed, completion
goes from 0.03 to 0.99 (the label table picks a mode that performs the manoeuvre by construction)
while collisions fall from 6.9% to 6.2% and off-lane runs from 6.0% to 4.9%.

This answers the question the ADE could not. The re-ranked path is not less safe or less
drivable than MTR's own top-1: the collision and off-lane rates are the same, and the tracker
follows both to within a quarter of a metre. It performs the instructed manoeuvre within 6 s on
34% of pairs, more than the recorded driver did in the same windows (22%). So the worse ADE is the
cost of acting on the instruction earlier than the driver, not of a worse or unsafe trajectory.
Two cautions: MTR's own top-1 collides in 9% of replays against 0.1% for the recorded path,
which is what a 1.7 m ADE forecaster looks like against non-reactive agents, and the agents do
not react, so every collision after the ego leaves the recorded path is pessimistic.

Next step: event and landmark tracking ("stage tracking" in section 9 of the design document),
which applies an instruction only once the event it refers to (the stop sign, the light) is near.

### Two Las Vegas scenes by start timestamp (run of 2026-10-26)

A teammate named scenes the way an evaluation sheet does: a nuPlan log and a start timestamp in
microseconds. This run took the two scenes they suggested starting with (Scene 1 and Scene 7 of
their list) through the whole chain: fetch, convert, MTR, re-rank, per-scene report. The commands
are in "Running on specific scenes" and the outputs in `outputs/doplan_scenes/`.

| | Scene 1 | Scene 7 |
|---|---|---|
| clip (nuPlan log) | `2021.06.09.12.39.51_veh-26_05332_05540` | `2021.07.16.21.17.55_veh-26_03772_03842` |
| start timestamp (us) | 1623262378149565 | 1626474267522457 |
| where it sits | 25.1 s into a 207.9 s log (lidar frame 502 of 4160) | 3.6 s into a 69.9 s log (frame 72 of 1400) |
| archive, log size | `nuplan-v1.1_train_vegas_2.zip` (152 GB), 126 MB member | `nuplan-v1.1_train_vegas_6.zip` (176 GB), 38 MB member |
| anchor token (frame 2 s before the start) | `7331a1b10a775a4b` (frame 462) | `3e1942159626505c` (frame 32) |
| scenario after conversion | 201 steps, 157 objects, 1324 map features | 201 steps, 95 objects, 1281 map features |
| doPlan text at the start | none: the clip's only instruction, "Merge to the right lane.", runs 85 to 205 s | 4 instructions: two "take a right", "switch into the second right most lane", "get behind the black suv" (2 more join within the 10 s) |

Both start timestamps are exact `lidar_pc` timestamps, so the scenes come from nuPlan itself,
not from doPlan frames. Both sit in the first scenes of their logs, which the devkit's scenario
query silently drops; the three converter knobs of "Running on specific scenes" were added for this run.

What ran, in order (20 min of wall clock, 17:31 to 17:51; the path comparison was added at 22:06):

| step | what happened |
|---|---|
| images | Both project images had to be rebuilt (from the build cache, a few minutes); the converter image twice more as the knobs of "Running on specific scenes" were added. |
| fetch | Both logs and the Las Vegas map (524 MB) were range-read from the public bucket, about 0.7 GB transferred. The first attempt failed at the verification step (train logs say `las_vegas` in `log.location`; the script now checks `log.map_version`, see Known issues). |
| convert | `NUPLAN_SCENARIO_TOKENS` with the two anchor tokens, `NUPLAN_DEFAULT_WINDOW=true`, `NUPLAN_INCLUDE_EDGE_SCENES=true`: 2 scenarios of 20 s. |
| MTR | 461 batches in 43 s on the GPU; 3683 prediction files, 80 of them ego (40 per scenario, every 0.5 s). |
| re-rank | `l-mtr rerank` with both logs held out of word2vec and classifier training. Alignment check 2 of 2 scenarios at 0.000 m. 197 (prediction, instruction) pairs, all on Scene 7's log (Scene 1's log has one annotation, with no prediction inside its window); gate open on 91% of pairs; classifier and rule label disagree on 20%. |
| report | `l-mtr scene-report`: 21 moments per scene, nearest prediction within 0 ms (Scene 1) and 4 ms (Scene 7) of the nominal moment; original-vs-changed path figures and tables (`scenes/changed.py`). |

The run-level numbers (`outputs/doplan_scenes/metrics.md`) cover one log and 40 moments, so they
are an example rather than a result; the per-scene reports are the point of the run. The table
has three variants: `classifier` is the current method (lane-grounded compatibility, section
4.2 "lane-grounded re-run"), `classifier_geometry` the v1 ego-frame table, `rules_only` the
keyword labels with the lane-grounded table.

| what (gated pairs: 180, 37 moments) | before | after | diff [95% CI] |
|---|---|---|---|
| top-1 ADE, lane-grounded compatibility | 2.367 m | 2.377 m | +0.010 [-0.123, +0.146] |
| top-1 ADE, v1 geometric compatibility | 2.367 m | 2.185 m | -0.182 [-0.351, -0.046] |
| lane compliance (16 pairs where the driver did the manoeuvre within 6 s) | 0.938 | 1.000 | +0.062 [0.000, +0.231] |
| directional compliance (30 lateral pairs, v1 definition) | 0.967 | 1.000 | +0.033 [0.000, +0.120] |

- Scene 1 (`scenes/scene1/scene1.md`): no instruction window covers any of the 21 moments, so
  the gate is never consulted and the report is MTR alone. Top-1 ADE over the 10 s is 0.69 to
  2.34 m (median 1.33 m); median minADE 0.99 m. The drive is a left turn through an intersection
  and MTR's top-1 follows it (`scene1_paths.png`).
- Scene 7 (`scenes/scene7/scene7.md`): the driver is in a right turn at a stop sign and then
  slows almost to a stop some 55 m on. Six instructions touch the 10 s window (98 rows at
  21 moments, gate open on 95% of rows). With the lane-grounded table, re-ranking changes the
  top-1 on 12 rows at 12 moments, closer to the recorded path on 4 and farther on 8.

![Scene 7: original and re-ranked top-1 paths](outputs/doplan_scenes/scenes/scene7/scene7_paths.png)

*Scene 7 on the lane geometry of its scenario: the recorded drive (black), MTR's top-1 (blue) and
the re-ranked top-1 (red) at every moment where re-ranking moved it. One panel per changed moment,
with history and recorded future, is in `scene7_changed.png`; the "Original vs re-ranked top-1
path" table in `scene7.md` gives the lane labels of both modes and of the recorded future.*

What the v1 improvement was. Under the v1 ego-frame table (first reading of this run, kept as
the `classifier_geometry` variant) the top-1 ADE fell by 0.18 m, but the path comparison showed
that most of it came from one artefact: the stopping mode creeps back 0.8 m at its end, its final
heading reads as -175 deg, and the sigmoid table credits that as a weak right turn (0.16 against a
0.02 floor), so "take a right" picked the slowest mode while the car happened to be braking. The
lane graph reads that mode as `straight` with the stop flag, or as unlabelled when it ends
reversing, and the improvement disappears: +0.01 m, CI straddling zero.

What remains under the lane-grounded table, read from the changed-moments table:

- "get behind the black suv at the stoplight" (classifier intent `stop`; the keyword rules say
  `other`) picks a stopping mode at six moments. At 0.5 to 3.5 s the driver is still in the right
  turn and the error rises (1.1 -> 3.2 m up to 0.9 -> 5.3 m); at 8.5 to 10 s the driver is braking
  and it falls (5.7 -> 3.5, 5.4 -> 0.5, 4.8 -> 1.4 m). Same instruction, right geometry, wrong
  then right timing: the temporal mismatch of the language re-ranking results, now for a stop.
- "switch one lane to the left" at 4.5 and 6.0 s picks the lane-change mode (label `lane_left`)
  that the driver did not take within 6 s (0.7 -> 1.9, 2.4 -> 4.6 m).
- "switch into the second right most lane" no longer changes anything. By the map, the modes
  MTR offers at 4 to 6 s are `lane_left` (the 2 m drift does cross into the left lane) or
  `straight`; none is a lane change to the right, so all share the floor and the top-1 keeps
  MTR's order. The v1 table had separated them on sub-floor sigmoid differences (0.02 vs 0.03).

Toy simulator on the same pairs (`outputs/doplan_scenes/toysim/toysim.md`; gated subset, 180
executions per variant, the recorded future on the 117 pairs with a full future):

| execution | completion within 6 s (n) | collision | off-lane | tracking RMS |
|---|---|---|---|---|
| MTR top-1 | 0.122 (147) | 0.000 | 0.000 | 0.12 m |
| re-ranked top-1 | 0.143 (147) | 0.011 | 0.006 | 0.15 m |
| recorded future | 0.170 (94) | 0.000 | 0.000 | 0.06 m |

Completion is low for every execution, the recorded driver included, because most instructions
are not acted on within any given 6 s window; the re-ranked top-1 completes 2 points more
(+0.020 [0.000, +0.049]). The two collisions (1.1%) are at the start of the log, where the
re-ranked mode is a sharper right turn that cuts the corner through a pedestrian (a 1.0 by 0.8 m
box walking at 1.5 m/s); the one off-lane run is the short mode the stop instruction picks at
2.5 s, which leaves the mapped lanes inside the intersection for a third of its steps. The tracker
follows every plan to within 0.15 m. The simulator replays the logged agents, so a collision after
the ego leaves the recorded path is pessimistic; these two happen within 4 s of the start.

Follow-ups from this run: stage tracking (apply an instruction only when its stop sign or light
is near), and the rest of the teammate's scene list, with an instruction for scenes like Scene 1
where doPlan has no text at the start.

### Time-stepped guide on Scene 7 (run of 2026-11-07)

The runs above apply an instruction to every prediction inside its doPlan window. The windows are
long (Scene 7: 42 to 67 s) and say nothing about *when* the stop sign, the light or the car ahead
is actually in front of the ego, which is why "get behind the black suv at the stoplight" picked a
stopping mode during the right turn in the Las Vegas scenes run. This run gives the re-ranker a guide per time
step instead, built from what is in front of the car in the scene's own scenario. The camera video
of the clip is not in the repository; the converted scenario (201 steps at 10 Hz from 2 s before
the start timestamp, 94 other agents, the lane graph) stands in for it. The log's traffic-light
table is empty for these frames, so the light is inferred from the ego coming to rest 10 m before
the end of its lane at the intersection. Code: `src/scenes/guide.py` (`l-mtr scene-guide`); design note:
`docs/superpowers/specs/2026-11-07-time-stepped-guide-design.md`; outputs in
`outputs/doplan_scenes/scenes/scene7/scene7_guide.*` and `outputs/doplan_scenes_guided/`.

**Stages of the recorded drive.** Fixed rules cut the drive into stages: standstill below 1 m/s
(the stop definition of the lane module); a turn while the heading changes by 10 degrees or more
over the next 2 s; a stop stage from the moment the stop line is within 35 m until the standstill;
runs of 0.5 s or less merge into the next. Each stage carries one instruction, worded with the
scene's landmarks (`scene7_texts.csv`), and the stages are written as doPlan-schema rows (frames at
5 per second), so `l-mtr rerank` runs unchanged with the release CSV in which the clip's seven doPlan
rows are replaced by these four:

| stage | from (s) | to (s) | trigger | instruction | intent |
|---|---|---|---|---|---|
| turn_right | -2.0 | 3.4 | at rest at the stop sign, then heading change >= 10 deg over 2 s | Take a right at the stop sign. | turn_right |
| straight | 3.4 | 7.1 | moving, no turn, stop line farther than 35 m | Keep going straight in this lane. | straight |
| stop | 7.1 | 14.0 | stop line within 35 m (34.6 m); at rest from 12.4 to 14.0 s | Slow down and stop at the light ahead. | stop |
| proceed | 14.0 | 18.0 | moving again after the stop | Go straight when the light turns green. | straight |

**The guide per time step** (seconds from the scene start, every prediction moment of the report;
`scene7_guide.md` has the full table from -2 to 18 s):

| t (s) | ego speed (m/s) | stop line (m) | lead vehicle gap (m) | nearest pedestrian (m, side) | instruction |
|---|---|---|---|---|---|
| 0.0 | 2.4 | 1 (stop sign) | - | 3.4, right | Take a right at the stop sign. |
| 0.5 to 3.0 | 2.7 to 3.6 | in the intersection | - | 3.5 to 3.6, right | Take a right at the stop sign. |
| 3.5 | 4.1 | 54 | - | 4.2, right | Keep going straight in this lane. |
| 4.0 to 5.0 | 4.6 to 5.3 | 52 to 47 | - | 5.6 to 9.8, right | Keep going straight in this lane. |
| 5.5 to 7.0 | 5.6 to 6.2 | 44 to 35 | 44 (moving at 5 to 6 m/s) | 12 to 21, left | Keep going straight in this lane. |
| 7.5 to 9.0 | 6.2 to 5.8 | 32 to 23 | 43 to 44 | 19 to 8.6, right (walking towards the ego) | Slow down and stop at the light ahead. |
| 9.5 to 10.5 | 5.3 to 4.1 | 20 to 15 | 45 to 47 | 5.4 to 2.7, right | Slow down and stop at the light ahead. |
| 11.0 to 12.0 | 3.2 to 1.4 | 14 to 11 | 49 to 54 | 3.3 to 6.4, right | Slow down and stop at the light ahead. |

The lead vehicle is the SUV-sized car that is 44 m ahead once the turn is done; it goes through
the light at 6 to 8 s and leaves the lane, so by the time the ego stops there is nothing in front
of it. The two pedestrians walk towards the ego on the right-hand sidewalk 2.7 m from its path.

**Experiment arms.** MTR alone; the doPlan windows (the run of the Las Vegas scenes run, re-reported here to
12 s); and the time-stepped guide, with the same word2vec and classifier copied from that run,
the same lambda (1.0), gate and lane-grounded compatibility. 25 moments every 0.5 s from the scene
start to 12 s, each with a full 6 s recorded future (`outputs/doplan_scenes_guided/compare.md`).

| over the 25 moments, 0 to 12 s | MTR | doPlan windows | time-stepped guide |
|---|---|---|---|
| mean top-1 ADE (m) | 2.97 | 3.06 | 2.27 |
| mean top-1 FDE (m) | 8.47 | 8.94 | 5.97 |
| moments where the top-1 changed (closer / farther) | - | 13 (5 / 8) | 7 (6 / 1) |
| toy simulator, same moments: collisions / off-lane executions | 0 / 0 | 1 / 1 | 0 / 0 |

Over the guided run's own pairs (one per moment, 39 moments from -2 to 17.5 s) the gated top-1 ADE
falls from 2.42 to 1.85 m (-0.57 [-1.06, -0.20], 36 moments), lane compliance from 0.89 to 1.00
(9 pairs), and the simulated completion of the instructed manoeuvre from 0.67 to 0.89
(`outputs/doplan_scenes_guided/metrics.md`, `toysim/toysim.md`). Completion is not comparable
across the two instruction tables: the guide's instructions are the ones the driver carries out,
most doPlan instructions are not acted on within any 6 s window.

![Scene 7: timeline, guide and per-moment ADE](outputs/doplan_scenes_guided/scene7_guide_compare.png)

*Top: ego speed with the four guide stages and their wording. Middle: what the car sees, distance
to the stop line, gap to the lead vehicle, distance to the nearest pedestrian. Bottom: top-1 ADE per
moment for the three arms (where a run has no active instruction it keeps MTR's order).*

What changed, read from the figure and `outputs/doplan_scenes_guided/scenes/scene7/scene7.md`:

- 0.5 to 3.5 s: the stop instruction no longer exists during the turn, so the 1.1 -> 3.2 m to
  0.9 -> 5.3 m losses of the Las Vegas scenes run are gone; "take a right at the stop sign" confirms MTR's turn.
- 4.0 to 5.5 s: "keep going straight in this lane" suppresses the left-drifting mode that MTR
  ranks first (5.0 s: 1.9 -> 1.0 m; 5.5 s: 2.4 -> 0.7 m) and costs 0.2 m at 4.0 s, where the
  straight mode it picks is shorter than the drive. The doPlan arm's "switch one lane to the left"
  had pushed the other way (4.5 and 6.0 s).
- 8.5 to 10.5 s: the stop stage picks a stopping mode at four moments (8.5 s: 5.7 -> 3.5 m;
  9.5 s: 5.4 -> 0.5 m; 10.0 s: 4.8 -> 1.4 m; 10.5 s: 6.6 -> 2.0 m). The same picks were the "lucky"
  gains of the Las Vegas scenes run; here they are timed by the stop line. At 7.5 and 8.0 s the gate is closed
  or no plausible mode stops, at 9.0 s MTR's top-1 already stops by the label but not by the path,
  and from 11 s on MTR's own top-1 is the stopping mode.

Caveats. The stage boundaries come from the recorded drive, so the guide has oracle timing: this
is the headroom of a time-aware guide on one scene, not a trigger that runs on its own. The guided
run's one simulated collision is at -2 s (outside the table): the same sharper right turn through
the pedestrian at the corner as in the Las Vegas scenes run, so timing alone does not fix a mode that cuts the
corner; a collision check on the candidates and automatic triggers (light state, a stopped lead
vehicle) are the next steps.

### Video input -> environment -> encoder input: a parked car added to Scene 7 (run of 2026-11-07)

The question behind this run: can we put an obstacle into the scene at a time and place of our
choosing, feed the changed environment to MTR's encoder, and see a difference? The pipeline is
`src/scenes/edit.py` (`l-mtr scene-edit`; design note
`docs/superpowers/specs/2026-11-07-scene-edit-obstacles-design.md`). The video supplies the frame of
reference, not pixels: the scene (clip id, start timestamp) selects the converted scenario, and the
obstacle is specified in video terms, seconds from the scene start and metres ahead of and beside
the car at a chosen video time (`experiments/scenes/scene7/obstacles.json`).

```
scene (clip + start)  ──►  ScenarioNet scenario  ──►  + obstacle tracks  ──►  edited database
                                                                                 │
                              guide (stop_obstacle stage from the timeline) ◄────┤
                                                                                 ▼
                                              MTR encoder (UniTraj cache, 64 nearest agents) ──► 5 modes
                                                                                 │
                                       re-rank with the guide ──► scene report, simulator, compare
```

The edit here: a parked car (4.6 m) in the ego's lane, 30 m ahead of the ego's position at 4.0 s
(just after the right turn), present from 3.0 s to the end of the scenario. The recorded driver,
who never saw it, passes that spot at about 9.3 s. Three things had to hold for the edited
environment to reach the encoder, and all three were checked:

- The edited pickle loads in the MTR container. Host numpy 2 writes `numpy._core` module paths
  that the container's numpy 1 cannot import, so `scenes/edit.py` pickles with the numpy 1 paths and
  writes the converter's nested database layout (`data/scenarionet/nuplan_scenes_edit/`).
- The obstacle is in the encoder's input. In the UniTraj cache, the ego sample at 5.0 s holds the
  car as one of 38 agents with history: 25.1 m ahead, 0.2 m right of the ego's axis, stationary
  over its 21-step history, vehicle one-hot; at 8.0 s it is 7.4 m ahead.
- The output responds to it. MTR's predictions are identical to the unedited run before 3.0 s (the
  pipeline is deterministic) and differ from 3.0 s on.

**The guide reacts as intended.** The timeline of the edited scenario sees the parked car as a
stopped lead vehicle 34 m ahead at 3.0 s, and the stage rules open an obstacle stop stage from
3.0 to 9.3 s ("Slow down and stop behind the car ahead."), after which the stop-line stage of
the time-stepped guide run resumes. This trigger is observable, not oracle: it comes from the obstacle, not from
the recorded drive.

**MTR does not brake for it.** `outputs/doplan_scenes_edit/obstacle_compare.md`, 19 moments with
the car present (3.0 to 12.0 s):

| | MTR top-1 runs into the car | probability on modes that stop short of it (mean) | re-ranked top-1 runs into the car | recorded future runs into it |
|---|---|---|---|---|
| unedited scene (car drawn where it would be) | 12 of 19 | 0.14 | 13 of 19 | 14 of 19 |
| edited scene (car in the encoder input) | 13 of 19 | 0.10 | 13 of 19 | 14 of 19 |

From 3.5 to 9.0 s the probability on stopping modes is 0.00 in both runs: all five modes continue
through the parked car at 5 to 7 m/s, and the scores move only by a few hundredths
(`obstacle_modes.png`). The only moment where the guide finds a safe mode is 3.0 s, when the car
is 34 m away and a short mode exists (re-ranked clearance 1.2 -> 16.9 m). The stop mass that
exists at 11 to 12 s belongs to the light, not the car. In the toy simulator with the car replayed
as a static box, the MTR top-1, the re-ranked top-1 and the recorded future collide in 0.40, 0.40
and 0.55 of the executions; without the obstacle the same scene had none
(`outputs/doplan_scenes_edit/toysim/toysim.md`).

![Scene 7 with a parked car: MTR modes before and after the edit](outputs/doplan_scenes_edit/obstacle_modes.png)

*Left: unedited scene with the obstacle's position outlined. Right: the edited scene. History
black, recorded future dashed, MTR top-1 orange, other modes blue with their scores, the re-ranked
top-1 green where it differs.*

What this says about the design. The environment edit reaches the encoder and changes its output,
but the pretrained forecaster offers no mode that stops behind a parked car in the lane, so the
language side, which can only re-order the five modes, cannot act on an instruction it has
correctly produced. Making a difference downstream of the obstacle therefore needs one of two
additions, both behind the existing interfaces: a stop-short candidate (the top-1 path re-timed
with a constant deceleration to stop 2 to 3 m before the obstacle), or a clearance term in the
compatibility table so that a safe mode is preferred whenever MTR does offer one, as at 3.0 s.
ADE against the recorded future is not a valid score for the edited scene, since the driver never
saw the car; the clearance and collision columns are the measure.

### Closing the loop: the ego drives its own forecasts (run of 2026-11-09)

Every prediction above was made from the recorded history, in which the driver never braked for the
added car, and a forecaster that conditions on history never offered a braking mode. This run
closes the loop: every 0.5 s the toy simulator executes the mode the guide picks, the executed
states replace the ego's history in the scenario, and MTR predicts again from that database. Code:
`src/sim/closed_loop.py` (`l-mtr closed-loop`); design note
`docs/superpowers/specs/2026-11-09-closed-loop-reprediction-design.md`; outputs
`outputs/closed_loop_scene7/` (per-decision tables, `summary.md`, the figure) and the videos
`outputs/videos/scene7_closed_loop_loop.mp4`, `scene7_closed_loop_guard.mp4`.

Two arms on the edited Scene 7 (the parked car 30 m ahead from 3.0 s), the same guide, 25
decisions from the scene start to 12 s:

- `loop`: the chosen mode as it is (fused argmax when the gate is open, else MTR's top-1).
- `guard`: the same under a safety speed cap in the simulator that stops the ego 3 m behind a
  stopped object in its path (2 m/s^2). The cap is a layer of the simulator, not of the planner: it
  asks whether MTR and the guide follow a braking history, not whether they start one.

A persistent predictor made this affordable. `src/mtr/closed_loop_server.py` runs inside one mtr
container, loads the model once (5 s) and answers each request in 0.4 to 0.9 s through files on the
shared mount, using UniTraj's own preprocessing and the model's `predict_step`; its predictions
match the batch pipeline's to 3 cm. A full `l-mtr mtr` run of the same one-scenario database takes
about 280 s, nearly all of it start-up.

| | open loop (2026-11-07, recorded history) | `loop` | `guard` |
|---|---|---|---|
| what the ego does | the recorded driver, who never saw the car, passes its spot at 6.0 m/s | hits the car at 10.7 s at 1.8 m/s | comes to rest at 10.3 s, 3.0 m behind the car |
| MTR stop mass with the car present and the ego moving (mean) | 0.10 | 0.15 | 0.17 |
| first decision with stop mass over 0.5 | 11.0 s (the light; the car's spot is behind) | 10.5 s, 0.3 m from the car | 9.0 s, 0.5 s after the braking began |
| decisions where the guide changed the top-1 | 7 of 19 | 13 of 22 | 11 of 25 |
| decisions whose chosen mode stops (last 0.5 s below 1 m/s) | 10 of 19 | 15 of 22 | 17 of 25 |
| decisions whose MTR top-1 stops | 3 of 19 | 2 of 22 | 6 of 25 |

**MTR follows a braking history but does not start one.** In the `guard` arm the cap begins to
bind at 8.5 s (gap 6.3 m, 3.7 m/s). At the next decision, 9.0 s, with 0.5 s of braking in the
history (2.8 m/s), the probability MTR puts on modes that stop short of the car jumps from 0.01 to
0.60, then 0.86 at 9.5 s and 0.99 at 10.0 s, and MTR's own top-1 is a stopping mode with 4 to 5 m of
clearance from 9.0 s on; the guide confirms it (fused 0.69, then 1.00). Without that history, in the
`loop` arm, the stop mass stays at or below 0.24 until the car is 1.3 m away (10.0 s: 0.41; 10.5 s:
0.91 with the ego still at 1.9 m/s), and the ego hits the car at 10.7 s.

**What the guide's picks did in the pure loop.** From 3.0 s "slow down and stop behind the car
ahead" is active and the gate is open at 20 of 22 decisions; the guide moves the top-1 at 13 of
them, always to a mode whose last 0.5 s is below 1 m/s. But those modes brake late: they roll on at
about 4 m/s and stop at the end of the 6 s horizon, and from 6.5 s their stopping point is inside or
beyond the car (chosen clearance -2.1 m at 7.0 s, -0.9 m at 8.0 s). Executing the first 0.5 s of
each, the ego slows from 4.1 m/s at 7.5 s to 1.8 m/s at the impact, so the language cuts the impact
speed from the driver's 6.0 m/s by two thirds but does not avoid it. The label-based compatibility
has no clearance term; that is the first item of Next steps.

**After the stop.** From 10.5 to 11.5 s the ego stands 3.0 m behind the car and MTR predicts
staying put (stop mass 0.96 to 0.99). At 12.0 s, after 1.7 s at rest, it does not: the top-1 (0.64)
creeps 2.8 m and three modes at 0.12 each drive through the parked car (clearance -1.1 to -2.2 m).
The stationary car in the encoder input does not change what the model expects of a car that has
stopped for a while: it expects it to go.

![Scene 7: closed-loop re-prediction with the obstacle](outputs/closed_loop_scene7/closed_loop.png)

*Top: ego speed per arm against the recorded drive, with the guide's stages. Middle: gap from the
ego's front to the car's rear. Bottom: MTR's probability on modes that stop short of the car; the
dashed grey line is the open-loop run from the recorded history.*

The videos show the environment replayed with the ego at its executed pose and trail, the five
modes at the latest decision (MTR top-1 blue, the chosen mode crimson), the scores before and after
the language term, the ego's speed and MTR's stop mass so far, and the guide's stages.

Caveats. The guard is the braking initiator in the arm where braking happens; the `loop` arm shows
that the frozen model does not initiate it. The guide's stage times still come from the recorded
drive except the obstacle trigger, the replayed agents do not react, decisions sit on MTR's 5-step
grid, and the tracker follows each mode's first 0.5 s, so the executed speed carries the modes'
early waypoint spacing (the sawtooth in the speed trace).

## Reproducing the pipeline

Setup first ([Setup](#setup)): the three images, the weights in `data/weights/`, `requirements.txt`
on the host. Every step below ran on the development machine; the outputs that each step writes are
committed under `outputs/` except the bulky files listed in Setup.

### Check the checkpoint and run inference

```bash
./l-mtr check                                    # missing, unexpected and mismatched tensors: all zero
./l-mtr mtr nuplan_toy                           # -> data/scenarionet/nuplan_toy/output_MTR/*.pt, capped at 2 scenarios
./l-mtr mtr nuplan_toy debug_max_nb_scenarios=100     # extra words go to Hydra
./l-mtr toy-nuscenes                             # the same path on Valeo4Cast's nuScenes samples, no nuPlan data:
                                                 #   outputs/toy/toy_io_report.txt (every field with its shape), toy_forecast.png
./l-mtr shell                                    # inside: nvidia-smi ; python3 /opt/mtr-scripts/gpu_smoke.py
```

If loading the checkpoint fails on trusted Lightning metadata and you trust the file,
`check_checkpoint.py` accepts `--unsafe-trusted-file`. `run_inference.sh` reads `$SCENARIONET_DIR`
(what `l-mtr mtr DATABASE` sets), so several databases live side by side under `data/scenarionet/`.

### nuPlan: convert one log and predict on it

nuPlan logs are `.db` SQLite files, one per drive, plus one GeoPackage map per city.

```bash
./l-mtr fetch --dest data/nuplan --list          # all 64 mini logs by size
./l-mtr fetch --dest data/nuplan --log 2021.08.24.13.12.55_veh-45_00386_00472 --city us-pa-pittsburgh-hazelwood
./l-mtr convert                                  # every log of nuplan-v1.1/splits/mini -> data/scenarionet/nuplan_toy/
./l-mtr mtr nuplan_toy                           # -> data/scenarionet/nuplan_toy/output_MTR/
./l-mtr inspect nuplan_toy --plot /mnt/outputs/toy/nuplan_toy_forecast.png
```

The fetch transfers 149 MB (an 11 MB log and the 187 MB Pittsburgh map, compressed) into the layout
nuplan-devkit expects and verifies the log with SQLite. The data is CC BY-NC-SA 4.0 plus Motional's
additional terms; the LICENSE is written next to it.

What `docker/Dockerfile.nuplan` works around (patches live in `src/ingest/patch_convert.py`):

- nuplan-devkit pins Python 3.9 and torch 1.9, so conversion cannot share the `mtr` image.
- The devkit's map loader opens all four city maps at start-up. The patch skips cities whose
  `map.gpkg` is not on disk, so one city's map is enough.
- The vendored converter dropped every scenario without a mission goal. It never uses the goal,
  and short mini-split logs have none, so that filter now defaults off
  (`NUPLAN_REMOVE_INVALID_GOALS=true` restores upstream behaviour).
- The converter emits two map types that no metadrive release defines, so metadrive is installed
  from a pinned git commit. On the reader side, `src/mtr/patch_valeo4cast.py` maps
  them for UniTraj: lanes through intersections count as lanes, sidewalk polygons are skipped.

### doPlan language re-ranking

Host-side Python, no Docker for the language part (`python3 -m pip install -r requirements.txt`,
`./l-mtr test`). Fetch the doPlan annotations and the six evaluation logs with their two city maps,
then expose the six logs to the converter as their own split:

```bash
mkdir -p data/nuplan/doplan
curl -sSL -o data/nuplan/doplan/release_annotationsV1.csv \
  https://raw.githubusercontent.com/Mi3-Lab/doPlan/main/outputs/doPlan_submissions/release_annotationsV1.csv

./l-mtr fetch --dest data/nuplan \
  --log 2021.10.11.02.57.41_veh-50_00352_00535 --log 2021.10.11.08.31.07_veh-50_01750_01948 \
  --log 2021.10.11.02.57.41_veh-50_01522_02088 --log 2021.08.17.18.54.02_veh-45_00665_01065 \
  --log 2021.08.17.17.17.01_veh-45_02314_02798 --log 2021.08.17.16.57.11_veh-08_01200_01636 \
  --city sg-one-north --city us-pa-pittsburgh-hazelwood

mkdir -p data/nuplan/nuplan-v1.1/splits/doplan
for l in 2021.10.11.02.57.41_veh-50_00352_00535 2021.10.11.08.31.07_veh-50_01750_01948 \
         2021.10.11.02.57.41_veh-50_01522_02088 2021.08.17.18.54.02_veh-45_00665_01065 \
         2021.08.17.17.17.01_veh-45_02314_02798 2021.08.17.16.57.11_veh-08_01200_01636; do
  ln -f data/nuplan/nuplan-v1.1/splits/mini/$l.db data/nuplan/nuplan-v1.1/splits/doplan/$l.db
done
```

Convert and predict in the containers, then run the language chain, the simulator and the
embedding-space probe on the host:

```bash
./l-mtr convert NUPLAN_RAW_DIR=/mnt/nuplan/nuplan-v1.1/splits/doplan SCENARIONET_OUT=/mnt/scenarionet/nuplan_doplan NUM_WORKERS=4
./l-mtr mtr nuplan_doplan debug_max_nb_scenarios=100000

./l-mtr rerank --scenarionet data/scenarionet/nuplan_doplan --out outputs/doplan_lang          # [--lam 2] [--no-pt] [--compat geometry]
./l-mtr toysim --scenarionet data/scenarionet/nuplan_doplan \
  --reranked outputs/doplan_lang/reranked.csv --out outputs/doplan_lang/toysim                  # [--max-pairs N]
./l-mtr embedding --kv outputs/doplan_lang/word2vec.kv --clf outputs/doplan_lang/intent_clf.joblib \
  --out-dir outputs/doplan_lang/embedding_space
```

`l-mtr rerank` accepts `--lam` for the sweep, `--no-pt` to skip writing the 910 MB of re-scored
prediction files, and `--compat geometry` to use the v1 ego-frame compatibility table for every
variant (the default is the lane-grounded table, with `classifier_geometry` written as an ablation).

Outputs in `outputs/doplan_lang/`: `word2vec.kv` and `word2vec_report.md` (616 words),
`intent_clf.joblib` and `intent_report.md` (0.957 cross-validated agreement with the keyword
rules), `pairs.csv`, `coverage.csv`, `reranked.csv` (per pair: intent probabilities, gate,
per-mode features, MTR and fused scores, errors), `reranked_rules.csv` (rules-only ablation),
`reranked_geometry.csv` (v1 compatibility ablation), `reranked_pt/` (predictions with fused scores),
`metrics.json`, `metrics.md` (ADE/FDE, directional and lane compliance), `plots/`, and from the
simulator `toysim/toysim.csv|json|md` and `toysim/plots/`.

### Running on specific scenes (log name + start timestamp)

A scene is a nuPlan log plus a lidar timestamp in microseconds, the way a teammate or an
evaluation sheet would name it (`experiments/scenes/scenes.csv`). The chain below fetches the log
from the public train archives, converts exactly one 20 s scenario per scene, runs MTR on it and
reports the modes at the scene start and every 0.5 s after it, with the doPlan instructions whose
windows cover each moment. Verified on two Las Vegas scenes on 2026-10-26 (Results).

```bash
# 1. logs from the train archives (--archive picks nuplan-v1.1_<archive>.zip; only the members
#    asked for are transferred) and the city map; logs land in nuplan-v1.1/splits/<archive>/
./l-mtr fetch --dest data/nuplan --archive train_vegas_2 --log 2021.06.09.12.39.51_veh-26_05332_05540 --city us-nv-las-vegas-strip
./l-mtr fetch --dest data/nuplan --archive train_vegas_6 --log 2021.07.16.21.17.55_veh-26_03772_03842 --city us-nv-las-vegas-strip
mkdir -p data/nuplan/nuplan-v1.1/splits/scenes
ln -f data/nuplan/nuplan-v1.1/splits/train_vegas_*/2021.0*.db data/nuplan/nuplan-v1.1/splits/scenes/

# 2. one scenario per scene, anchored 2 s BEFORE the start timestamp so that MTR's first
#    prediction (it needs 2 s of history) falls on the start. The anchor is the lidar_pc token
#    of that frame: SELECT hex(token) FROM lidar_pc WHERE timestamp = <start_us - 2000000>.
./l-mtr convert NUPLAN_RAW_DIR=/mnt/nuplan/nuplan-v1.1/splits/scenes SCENARIONET_OUT=/mnt/scenarionet/nuplan_scenes \
    NUM_WORKERS=2 NUPLAN_SCENARIO_TOKENS=7331a1b10a775a4b,3e1942159626505c \
    NUPLAN_INCLUDE_EDGE_SCENES=true NUPLAN_DEFAULT_WINDOW=true

# 3. MTR, then the language chain with the scene logs held out of training, then the report
./l-mtr mtr nuplan_scenes debug_max_nb_scenarios=100000
./l-mtr rerank --scenarionet data/scenarionet/nuplan_scenes --out outputs/doplan_scenes --no-pt \
    --exclude-log 2021.06.09.12.39.51_veh-26_05332_05540 --exclude-log 2021.07.16.21.17.55_veh-26_03772_03842
./l-mtr scene-report --scenarionet data/scenarionet/nuplan_scenes --run outputs/doplan_scenes
```

`scenes.csv` has the columns `scene, clip_id, start_us`. Per scene, the report writes under
`outputs/doplan_scenes/scenes/<scene>/`:

- `<scene>.md` and `<scene>.csv`: the moments table (every 0.5 s for 10 s; moments that no
  instruction window covers show MTR's scores unchanged) and one five-mode plot every 2 s.
- `<scene>_paths.png`: the recorded drive on the lane geometry of the scenario, with the MTR
  top-1 (blue) and, where re-ranking moved it, the re-ranked top-1 (red) at every changed moment.
- `<scene>_changed.png` and `<scene>_changed.csv`: one panel per changed (moment, instruction)
  with history, recorded future and both paths, and the (lateral offset, heading change, path
  length) of both top-1 modes and of the recorded future, so that a change reads as "left drift
  suppressed" or "shortest mode picked" rather than as a bare ADE difference. The same table is
  in the `.md`.

All predictions of a scene are placed in one frame (nuPlan metres, origin at the ego at the scene
start); `scenes/changed.py` checks that frame against the `ego_pose` table to under 1 mm.

Two things to know about train-split logs: their `log.location` column says `las_vegas` (the
mini logs carry the map name there), and the fetch script therefore checks `log.map_version`,
which is what the devkit uses to open the map. The Las Vegas map is 524 MB (319 MB compressed);
`Intensity.npy.npz` is not needed for conversion.

### Time-stepped guide for a scene

After the scene run above (converted scenario, MTR predictions, `l-mtr rerank` baseline):

```bash
# 1. timeline, stages, guide rows and the release CSV with the clip's rows replaced
./l-mtr scene-guide build --scenarionet data/scenarionet/nuplan_scenes --scene scene7 \
    --texts experiments/scenes/scene7/texts.csv \
    --out outputs/doplan_scenes/scenes/scene7 --merged-csv outputs/doplan_scenes_guided/guide_scene7.csv
# 2. the same models as the baseline run, then re-rank with the guide (no --exclude-log, so nothing retrains)
cp outputs/doplan_scenes/word2vec.kv outputs/doplan_scenes/intent_clf.joblib outputs/doplan_scenes_guided/
./l-mtr rerank --scenarionet data/scenarionet/nuplan_scenes --csv outputs/doplan_scenes_guided/guide_scene7.csv \
    --out outputs/doplan_scenes_guided --no-pt
# 3. per-scene reports at the same horizon for both arms, the simulator, and the comparison
./l-mtr scene-report --scenarionet data/scenarionet/nuplan_scenes --csv outputs/doplan_scenes_guided/guide_scene7.csv \
    --run outputs/doplan_scenes_guided --out outputs/doplan_scenes_guided/scenes --horizon-s 12
./l-mtr scene-report --scenarionet data/scenarionet/nuplan_scenes --run outputs/doplan_scenes \
    --out outputs/doplan_scenes_guided/baseline_h12 --horizon-s 12 --plot-every-s 100
./l-mtr toysim --scenarionet data/scenarionet/nuplan_scenes \
    --reranked outputs/doplan_scenes_guided/reranked.csv --out outputs/doplan_scenes_guided/toysim
./l-mtr scene-guide compare \
    --run "doPlan windows=outputs/doplan_scenes_guided/baseline_h12/scene7/scene7.csv" \
    --run "time-stepped guide=outputs/doplan_scenes_guided/scenes/scene7/scene7.csv" \
    --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/doplan_scenes_guided
```

`--texts` is a two-column CSV (`stage, instruction`) with the scene's landmark words; without it the
defaults are "Take a right." / "Take a left." / "Keep going straight in this lane." / "Slow down and
stop ahead." / "Go straight.". `build` prints the stage table with the trigger of every stage and
the guide per 0.5 s, and writes `<scene>_timeline.csv` (what the ego sees at every step),
`<scene>_guide.csv` (the doPlan-schema rows), `<scene>_guide.json` (stages, rows, settings) and
`<scene>_guide.png`.

### Adding obstacles to a scene and re-running MTR on it

```bash
# 1. the edited database (obstacles in video time and ego-relative space: experiments/scenes/scene7/obstacles.json)
./l-mtr scene-edit build --scenarionet data/scenarionet/nuplan_scenes --scene scene7 \
    --obstacles experiments/scenes/scene7/obstacles.json --out data/scenarionet/nuplan_scenes_edit
# 2. MTR on the edited database (new cache; about a minute for one scenario)
./l-mtr mtr nuplan_scenes_edit debug_max_nb_scenarios=100000
# 3. the guide from the edited timeline (the obstacle opens a stop_obstacle stage), then the chain;
#    scene7_only.csv lists only the scene that is in the edited database
./l-mtr scene-guide build --scenarionet data/scenarionet/nuplan_scenes_edit --scene scene7 \
    --texts experiments/scenes/scene7/texts.csv --out outputs/doplan_scenes_edit --merged-csv outputs/doplan_scenes_edit/guide_scene7.csv
cp outputs/doplan_scenes/word2vec.kv outputs/doplan_scenes/intent_clf.joblib outputs/doplan_scenes_edit/
./l-mtr rerank --scenarionet data/scenarionet/nuplan_scenes_edit --csv outputs/doplan_scenes_edit/guide_scene7.csv \
    --out outputs/doplan_scenes_edit --no-pt
./l-mtr scene-report --scenarionet data/scenarionet/nuplan_scenes_edit --csv outputs/doplan_scenes_edit/guide_scene7.csv \
    --run outputs/doplan_scenes_edit --scenes experiments/scenes/scene7_only.csv --out outputs/doplan_scenes_edit/scenes --horizon-s 12
./l-mtr toysim --scenarionet data/scenarionet/nuplan_scenes_edit \
    --reranked outputs/doplan_scenes_edit/reranked.csv --out outputs/doplan_scenes_edit/toysim
# 4. before/after: MTR modes, clearance to the obstacle, stop mass, figure at chosen moments
./l-mtr scene-edit compare \
    --original-scenarionet data/scenarionet/nuplan_scenes --edited-scenarionet data/scenarionet/nuplan_scenes_edit \
    --original outputs/doplan_scenes_guided/scenes/scene7/scene7.csv --edited outputs/doplan_scenes_edit/scenes/scene7/scene7.csv \
    --guide outputs/doplan_scenes_edit/scene7_guide.json --obstacle obs_car --moments 3.5,5.0,6.5,8.0 --out outputs/doplan_scenes_edit
```

The ego's recorded track and the map are not changed, so ADE against the recorded future is not
meaningful for an edited scene; use the clearance and collision columns of `obstacle_compare.md`
and `toysim.md`.

### Closing the loop: the ego drives its own forecasts

```bash
# both arms on the edited scene, 25 decisions every 0.5 s from the scene start to 12 s; the persistent predictor
# (src/mtr/closed_loop_server.py) starts in one mtr container, loads the model once and answers each decision in
# about half a second; the open-loop comparison table gives the reference column
./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes_edit \
    --guide outputs/doplan_scenes_edit/scene7_guide.json --obstacle obs_car --arm loop --arm guard \
    --open-loop outputs/doplan_scenes_edit/obstacle_compare.csv --out outputs/closed_loop_scene7
# one video per arm
./l-mtr closed-loop video --scenarionet data/scenarionet/nuplan_scenes_edit --run outputs/closed_loop_scene7 \
    --arm guard --guide outputs/doplan_scenes_edit/scene7_guide.json --out outputs/videos/scene7_closed_loop_guard.mp4
```

The run leaves the last decision's database in `data/scenarionet/closed_loop_<arm>/` and the predictor's
request directory and log in `data/scenarionet/closed_loop_server/`; both are scratch. `--predictor container`
runs `l-mtr mtr` once per decision instead (about 280 s each).

## Tests

```bash
./l-mtr test                        # every area (153 tests, about 20 s)
./l-mtr test scenes rerank          # areas: a directory's name under tests/
./l-mtr test tests/scenario/test_align.py -k window
python3 -m pytest -q                # the same without the dispatcher (pyproject.toml puts src/ on the path)
```

`tests/` mirrors `src/`. Every test checks against a constructed answer: a synthetic lane map and
scenario (`tests/_fixtures.py`), fake prediction files with known modes, hand-built drives for the
stage rules, analytic box overlaps. Two tests use real data when it is present and are skipped
otherwise: the whole chain on the toy log (`tests/rerank/test_pipeline.py`) and the recorded future
of Scene 7 in the simulator. What each area checks is in [tests/README.md](tests/README.md).

## Code map

```
ece191-language-guided-planning/
├── l-mtr                        command dispatcher (host and containers)
├── docker/                      Dockerfile (gpu, mtr), Dockerfile.nuplan, compose.yaml, .env.example, run-docker.sh
├── src/                         packages, in pipeline order
│   ├── core/                    paths.py: data and output roots; config.py: every tunable number
│   ├── ingest/                  fetch.py, subset.py (host); convert.sh, patch_convert.py, requirements.txt (converter image)
│   ├── mtr/                     what the mtr image runs: inference, inspection, checks, source patches, version pins, the persistent predictor
│   ├── language/                text, word2vec, intent classifier, embedding probe
│   ├── scenario/                lanes.py: lane graph and map drawing; align.py: the common clock
│   ├── rerank/                  geometry, fusion (gate + log-linear), evaluate, pipeline (the chain)
│   ├── scenes/                  report, changed (path figures), guide (time-stepped), edit (obstacles)
│   ├── sim/                     toysim.py, closed_loop.py (the ego drives its own forecasts), closed_loop_video.py
│   └── commands/                the l-mtr commands and their shared options
├── tests/                       pytest, one folder per package; README.md: what is checked
├── experiments/scenes/          scenes.csv; <scene>/texts.csv, <scene>/obstacles.json
├── assets/media/                figures
├── docs/superpowers/            design notes (specs/) and implementation plans (plans/), dated
├── requirements.txt, pyproject.toml   host packages; pytest paths
├── data/                        not version-controlled: weights/, nuplan/, scenarionet/<database>/
└── outputs/                     runs: <run>/ (models, pairs, reranked tables, metrics, plots, scenes/, toysim/); closed_loop_<scene>/; videos/; logs/; toy/
```

Documents in this repository:

- `docs/superpowers/specs/2026-10-23-doplan-word2vec-mtr-rerank-design.md`: the design of the
  re-ranking (data, alignment rule, intent model, compatibility, gate, metrics, open questions).
- `docs/superpowers/plans/2026-10-23-doplan-word2vec-mtr-rerank.md`: the implementation plan,
  task by task, with notes on what was learned while executing each task.
- `assets/media/system_overview.png`: the system diagram of the top of this README.
- `outputs/doplan_lang/metrics.md`: the full results tables for the main run, with the
  rules-only ablation and the "classifier disagrees with the rules" subset.
- `outputs/doplan_lang_lam*/metrics.md`: the same tables for lambda 0.5, 2 and 4.
- `outputs/doplan_lang/embedding_space/embedding_space.md`: the embedding-space probe.
- `outputs/doplan_lang/intent_report.md`, `outputs/doplan_lang/word2vec_report.md`: classifier
  confusion matrix and nearest neighbours of key words.
- `outputs/doplan_scenes/metrics.md` and `outputs/doplan_scenes/scenes/<scene>/<scene>.md`: the
  scene run of 2026-10-26 (the Las Vegas scenes run), with the original-vs-changed path figures and tables.
- `outputs/*/toysim/toysim.md`: the toy simulator's outcome tables for each run.
- `docs/superpowers/specs/2026-10-26-lane-grounded-metric-and-toysim-design.md` and the plan next
  to it: the lane-grounded compatibility, lane compliance and the toy simulator (v2).
- `docs/superpowers/specs/2026-11-07-time-stepped-guide-design.md` and
  `2026-11-07-scene-edit-obstacles-design.md`: the time-stepped guide and the obstacle editing, each
  with its outcome; `2026-11-07-repository-layout-design.md`: this layout and the mapping from the old one.
- `docs/superpowers/specs/2026-11-09-closed-loop-reprediction-design.md`: the closed loop (the ego drives
  its own forecasts), the persistent predictor, the two arms, with its outcome; `outputs/closed_loop_scene7/summary.md`
  and the videos `outputs/videos/scene7_closed_loop_{loop,guard}.mp4` are its results.
- `outputs/toy/*_io_report.txt`: every tensor MTR reads and writes, with shapes, on the toy logs.

## Known issues

- **MTR does not start braking for a parked car in its lane.** The obstacle reaches the encoder and
  changes the output, but from the recorded history no mode stops behind it (stop mass 0.00 from 3.5
  to 9.0 s on Scene 7), and in the closed loop the ego that drives MTR's own forecasts hits the car
  (10.7 s, 1.8 m/s). MTR does follow a braking history within one decision (run of 2026-11-09), and
  after 1.7 s at rest it predicts moving off through the car. Re-ranking can only re-order the five
  modes; see Next steps.
- **The guide's stopping modes brake too late.** The lane-label compatibility marks a mode as a stop
  when its last 0.5 s is slow, whatever happens before; in the closed loop the guide picks modes that
  roll on at 4 m/s and stop inside or beyond the car. A clearance term is the fix (Next steps).
- **The guide's stage boundaries come from the recorded drive** (oracle timing), except the
  stopped-lead-vehicle trigger, which comes from the scene itself. The simulator's agents do not
  react, so a collision after the ego leaves the recorded path is pessimistic.
- **doPlan windows are long** (median 24.6 s from the instruction to the manoeuvre), so applying an
  instruction to every prediction inside its window costs ADE while raising compliance; the
  time-stepped guide removes that on the one scene it was built for.
- **Pickles across numpy versions.** The host's numpy 2 writes `numpy._core` module paths that the
  mtr container's numpy 1 cannot import; `scenes/edit.py` writes numpy 1 paths and the converter's
  nested layout (`<db>/<db>_0/`), which the loaders expect.
- **`l-mtr scene-report` stops at the first scene whose log is not in the database**; give it a
  scenes table with only the scenes that are (`experiments/scenes/scene7_only.csv`).
- **`run_inference.sh` refuses to start while `output_MTR/` is non-empty**, and first builds the
  UniTraj cache (`cache_test_MTR`, about 0.8 MB per prediction: 3.1 GB for the two-scene run, 184 GB
  and 15 min for the six logs). The cache is derived data and can be deleted after inference.
- **Train-split logs say `las_vegas` in `log.location`** (mini logs carry the map name there), so
  the fetch script checks `log.map_version`, which is what the devkit uses to open the map.
- **The devkit's scenario query drops the first two and last two scenes of every log**; scenes that
  start there need `NUPLAN_INCLUDE_EDGE_SCENES=true`.
- **`TRAFFIC_CONE` obstacles** are replayed by the simulator but UniTraj maps the type to unset and
  drops them from the encoder input.
- **The images still hold the scripts at `/opt/mtr-scripts/` under their old names**
  (`convert_nuplan.sh`, `patch_nuplan_convert.py`); the Dockerfiles copy them there from `src/`, so
  a rebuild is not needed after a checkout of this layout.

## Next steps

- A **clearance term** in the compatibility table, so that a mode that stops inside the obstacle is
  not a "stop" and a safe mode wins whenever MTR offers one (the closed loop shows the guide picking
  late-braking modes); or a **stop-short candidate**: the top-1 path re-timed with a constant
  deceleration to stop 2 to 3 m before an obstacle.
- **Closed-loop runs on more scenes and with reactive agents.** The persistent predictor makes a
  decision cost half a second, so the loop can run on every scene of `scenes.csv` and with simple
  reactive agents in the simulator.
- **Automatic triggers** for the guide beyond the stopped lead vehicle: traffic-light state where the
  log has it, the stop line without the recorded standstill.
- **A collision check on the candidate modes** before fusion (the sharper right turn through the
  corner pedestrian on Scene 7 survives every re-ranking).
- **More scenes** from the teammate's list (`l-mtr scene-guide build --scene <name>` works for any
  row of `scenes.csv`, with a `texts.csv` per scene), including scenes where doPlan has no text at
  the start.

## References

- The model is Valeo4Cast's **UniTraj MTR**, not the original `sshaoshuai/MTR`. The pinned
  config uses 21 past states, 60 future states at 10 Hz and 5 predicted modes.
- The `mtr` image includes `scenarionet` only for reading converted scenarios. Raw `.db`
  conversion runs in the separate `nuplan-convert` image because the devkit's pins conflict
  with modern PyTorch.
- nuPlan's `ego_pose` is the rear axle while ScenarioNet positions are the vehicle centre
  (1.461 m ahead on the Pacifica). The alignment compares centres; comparing the two frames
  directly mismatches lane changes by up to 1.5 m.
- Converter scenarios overlap heavily, so each pair carries a 0.5 s "moment" key and all
  confidence intervals are cluster-bootstrapped by moment.
- MTR inference first builds the UniTraj cache (`cache_test_MTR`, about 0.8 MB per prediction:
  3.1 GB for the two-scene run, about 184 GB and 15 min for the six logs). The cache is derived
  data and can be deleted after inference; a rerun rebuilds it, and refuses to start while
  `output_MTR` is non-empty.
- Helper scripts not mentioned above: `src/ingest/subset.py` (cut a small ScenarioNet
  database), `src/mtr/plot_prob_modes.py`, `src/mtr/modernize_cuda_cpp.py` (minimal pointer-API update for the
  CUDA extensions), `src/mtr/diag_unitraj.sh`.

References:

- Valeo4Cast: https://github.com/valeoai/valeo4cast
- doPlan: https://github.com/Mi3-Lab/doPlan
- nuPlan: https://www.nuscenes.org/nuplan
- Docker Desktop GPU support: https://docs.docker.com/desktop/features/gpu/
- Compose `gpus`: https://docs.docker.com/reference/compose-file/services/#gpus
- PyTorch previous versions: https://pytorch.org/get-started/previous-versions/
- NVIDIA CUDA images: https://hub.docker.com/r/nvidia/cuda/tags?name=12.8.1-cudnn-devel-ubuntu22.04
