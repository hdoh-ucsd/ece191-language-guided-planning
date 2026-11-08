"""The flags the commands share: where the data is.

Every command takes explicit paths. The defaults are the repository's own folders (core.paths), so
on the standard layout a command names only the database and the run:

    ./l-mtr rerank --scenarionet data/scenarionet/nuplan_scenes --out outputs/doplan_scenes
"""
from __future__ import annotations

import argparse
from pathlib import Path

from core import paths


def parser(doc: str | None) -> argparse.ArgumentParser:
    """A parser whose help is the module's docstring, kept as written."""
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)


def add_scenarionet(ap, name: str = '--scenarionet', help: str | None = None) -> None:
    ap.add_argument(name, type=Path, required=True,
                    help=help or 'ScenarioNet database: dataset_summary.pkl and output_MTR/ (data/scenarionet/<name>)')


def add_nuplan(ap) -> None:
    ap.add_argument('--nuplan', type=Path, default=paths.NUPLAN,
                    help='nuPlan data root: nuplan-v1.1/splits/*/<log>.db (default: %(default)s)')


def add_csv(ap) -> None:
    ap.add_argument('--csv', type=Path, default=paths.DOPLAN_CSV,
                    help='doPlan release_annotationsV1.csv, or a copy with a guide merged in (default: %(default)s)')


def add_scenes(ap) -> None:
    ap.add_argument('--scenes', type=Path, default=paths.SCENES_CSV,
                    help='CSV with columns scene, clip_id, start_us (default: %(default)s)')


def add_exclude_log(ap) -> None:
    ap.add_argument('--exclude-log', action='append', default=None,
                    help='logs to hold out of training; REPLACES core.config.EVAL_LOGS when given; repeatable')
