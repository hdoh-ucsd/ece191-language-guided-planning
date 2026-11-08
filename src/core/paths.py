"""Where the inputs and the runs are: data/ for what the pipeline reads, outputs/ for what it writes.

    data/                          not version-controlled (README, Setup)
      weights/                     the pretrained MTR checkpoint (Valeo4Cast)
      nuplan/                      nuPlan logs (nuplan-v1.1/splits/<split>/<log>.db), maps/, doplan/ (the CSV)
      scenarionet/<database>/      converted scenarios, MTR's cache (cache_test_MTR/) and predictions (output_MTR/)
    outputs/<run>/                 one directory per run: models, pairs, reranked tables, metrics, plots,
                                   scenes/<scene>/, toysim/
    experiments/scenes/            the inputs a scene run takes: scenes.csv, <scene>/texts.csv, <scene>/obstacles.json

The containers see the same folders under /mnt (docker/compose.yaml): /mnt/weights, /mnt/nuplan,
/mnt/scenarionet, /mnt/outputs. LMTR_DATA and LMTR_OUTPUTS move the two roots (tests, another disk);
every command takes explicit paths, these are only their defaults.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('LMTR_DATA', ROOT / 'data'))
OUTPUTS = Path(os.environ.get('LMTR_OUTPUTS', ROOT / 'outputs'))
EXPERIMENTS = ROOT / 'experiments'

WEIGHTS = DATA / 'weights'
NUPLAN = DATA / 'nuplan'
SCENARIONET = DATA / 'scenarionet'
DOPLAN_CSV = NUPLAN / 'doplan' / 'release_annotationsV1.csv'
SCENES_CSV = EXPERIMENTS / 'scenes' / 'scenes.csv'


def database(name: str) -> Path:
    """A ScenarioNet database by name: data/scenarionet/<name>/ (dataset_summary.pkl, output_MTR/)."""
    return SCENARIONET / name


def run(name: str) -> Path:
    """A run's directory by name: outputs/<name>/."""
    return OUTPUTS / name
