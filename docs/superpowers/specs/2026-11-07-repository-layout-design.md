# Repository layout parallel to air-sim (design, 2026-11-07)

## 1. Goal

The code had grown as a flat `scripts/` folder with one package (`doplan_lang`) of seventeen modules,
container scripts and host tools side by side, inputs stored under `outputs/`, Docker files in the
root and three data folders beside them. The user's other repository, `air-sim` (ARPA-H AIR), has a
layout that is easy to move between: one dispatcher in the root, `docker/`, `src/` packages in
pipeline order with `core/` for paths and config, `tests/` mirroring `src/`, `experiments/` for the
inputs a run takes, `data/` and `outputs/` not versioned, and a README with Setup, Commands,
Configuration, domain sections, Tests, Code map, Known issues and Next steps. This repository takes
the same shape. Nothing about what the code computes changes.

## 2. Layout

```
├── l-mtr                     dispatcher: one subcommand per stage, host or container
├── docker/                   Dockerfile (gpu, mtr), Dockerfile.nuplan, compose.yaml, .env.example, run-docker.sh
├── src/                      packages, in pipeline order
│   ├── core/                 paths.py (data and output roots), config.py (Config, INTENTS, EVAL_LOGS)
│   ├── ingest/               fetch.py, subset.py; convert.sh, patch_convert.py, requirements.txt (the converter image)
│   ├── mtr/                  everything the mtr image runs: inference, inspection, checks, patches, pins
│   ├── language/             text.py, word2vec.py, intent.py, embedding_space.py
│   ├── scenario/             lanes.py (lane graph, map drawing), align.py (the common clock, find_db)
│   ├── rerank/               geometry.py, fusion.py, evaluate.py, pipeline.py
│   ├── scenes/               report.py, changed.py, guide.py, edit.py
│   ├── sim/                  toysim.py
│   └── commands/             argparse per l-mtr command; options.py for the shared flags
├── tests/                    conftest.py, _fixtures.py, README.md; one folder per package
├── experiments/scenes/       scenes.csv, <scene>/texts.csv, <scene>/obstacles.json
├── assets/media/             figures of the README
├── docs/superpowers/         specs and plans (where the tooling writes them)
├── data/                     not versioned: weights/, nuplan/, scenarionet/
└── outputs/                  runs; logs/ and toy/ for what used to be loose
```

## 3. Mapping

| before | after |
|---|---|
| `scripts/doplan_lang/config.py` | `src/core/config.py` |
| (new) | `src/core/paths.py`: ROOT, DATA, OUTPUTS, WEIGHTS, NUPLAN, SCENARIONET, DOPLAN_CSV, SCENES_CSV; env LMTR_DATA, LMTR_OUTPUTS |
| `scripts/fetch_nuplan_toy.py`, `subset_scenarionet.py`, `convert_nuplan.sh`, `patch_nuplan_convert.py`, `nuplan_convert_requirements.txt` | `src/ingest/fetch.py`, `subset.py`, `convert.sh`, `patch_convert.py`, `requirements.txt` |
| `scripts/run_inference.sh`, `toy_nuscenes.sh`, `check_*.py`, `gpu_smoke.py`, `inspect_io.py`, `plot_*.py`, `diag_unitraj.sh`, `modernize_cuda_cpp.py`, `constraints.txt`, `patch_valeo4cast_for_nuplan.py` | `src/mtr/` (same names; `patch_valeo4cast.py`) |
| `text.py`, `train_word2vec.py`, `intent.py`, `embedding_space.py` | `src/language/text.py`, `word2vec.py`, `intent.py`, `embedding_space.py` |
| `lanes.py`, `align.py` | `src/scenario/lanes.py`, `align.py` |
| `geometry.py`, `rerank.py`, `evaluate.py`, `run_all.py` | `src/rerank/geometry.py`, `fusion.py`, `evaluate.py`, `pipeline.py` |
| `scene_report.py`, `scene_paths.py`, `scene_guide.py`, `scene_edit.py` | `src/scenes/report.py`, `changed.py`, `guide.py`, `edit.py` |
| `toysim.py` | `src/sim/toysim.py` |
| `scripts/doplan_lang/tests/test_<x>.py`, `conftest.py` | `tests/<package>/test_<module>.py`, `tests/_fixtures.py` + `tests/conftest.py` |
| `Dockerfile`, `Dockerfile.nuplan`, `compose.yaml`, `.env.example` | `docker/` (build context stays the repository root) |
| `outputs/doplan_scenes/scenes.csv`, `.../scene7/scene7_texts.csv`, `scene7_obstacles.json`, `outputs/doplan_scenes_edit/scenes.csv` | `experiments/scenes/scenes.csv`, `scene7/texts.csv`, `scene7/obstacles.json`, `scene7_only.csv` |
| `docs/figures/system_overview.png` | `assets/media/system_overview.png` |
| `weights/`, `nuplan_data/`, `scenarionet_data/`, `logs/`, `outputs/*toy*` | `data/weights`, `data/nuplan`, `data/scenarionet`, `outputs/logs`, `outputs/toy` |
| `scripts/requirements-doplan.txt` | `requirements.txt` |
| `PYTHONPATH=scripts python3 -m doplan_lang.<module> ...` | `./l-mtr <command> ...` |

## 4. Conventions taken from air-sim

- **Dispatcher.** `l-mtr <command>` runs `python3 -P -m commands.<name>` with `src/` on PYTHONPATH,
  or `docker/run-docker.sh run <service>` for the container stages (`convert`, `mtr`, `inspect`,
  `check`, `toy-nuscenes`, `shell`). `l-mtr test [AREA]` runs pytest on `tests/` or `tests/<area>`.
- **Library and command line apart.** The `main(argv)` functions with their argparse moved to
  `src/commands/`; each library module keeps a function with a signature: `word2vec.fit`,
  `intent.fit`, `embedding_space.probe`, `pipeline.run`, `report.run`, `guide.build` / `compare`,
  `edit.build` / `compare`, `toysim.simulate_run`. The pipeline calls `word2vec.fit` and
  `intent.fit` directly instead of their command lines. `find_db` moved from the pipeline to
  `scenario.align`, and the map-drawing helper from `scenes/changed.py` to `scenario.lanes.draw_map`,
  so that `scenes` and `sim` depend on `scenario` and `rerank`, never the other way round.
- **Absolute imports** (`from core.config import Config`), as in air-sim.
- **Defaults from core.paths.** `--nuplan`, `--csv` and `--scenes` default to the repository's
  folders; `--scenarionet`, `--run` and `--out` stay explicit.
- **Inputs in `experiments/`**, outputs in `outputs/`, data in `data/`; the two Docker mounts follow
  (`docker/.env`, relative to `docker/`).
- **Container paths unchanged.** The images still hold the scripts at `/opt/mtr-scripts/` under the
  old file names, so the existing images keep working; only the COPY sources in the Dockerfiles moved.
- **Tests mirror `src/`**: `tests/<package>/test_<module>.py`; `tests/README.md` lists what each
  area checks, as air-sim's does.

## 5. Not changed

Function bodies, flags, outputs, the committed results under `outputs/`, the dated specs and plans
(their paths were rewritten mechanically), the compose project and image names, the working
directory's name.

## 6. Verification

The 144 tests through `l-mtr test`; every command's `--help`; `docker compose config` on the moved
compose file and a check that every COPY source exists; the Scene 7 guide, scene report, simulator
and obstacle comparison re-run on the renamed data roots and compared with the committed outputs.
