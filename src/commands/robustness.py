"""l-mtr robustness: the language -> action robustness suite and the held-out doPlan set (language.robustness)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from core import paths
from language import robustness


def main(argv=None) -> None:
    ap = opt.parser(robustness.__doc__)
    ap.add_argument('--cases', type=Path, default=paths.EXPERIMENTS / 'robustness' / 'cases_v0.csv',
                    help='the messy suite (default: %(default)s)')
    ap.add_argument('--doplan', type=Path, default=paths.EXPERIMENTS / 'robustness' / 'doplan_eval_gold.csv',
                    help='held-out doPlan instructions with hand gold (default: %(default)s)')
    ap.add_argument('--models', type=Path, default=paths.OUTPUTS / 'doplan_scenes',
                    help='folder with word2vec.kv and intent_clf.joblib (default: %(default)s)')
    ap.add_argument('--out', type=Path, default=paths.OUTPUTS / 'robustness')
    a = ap.parse_args(argv)
    robustness.run(a.cases, a.doplan, a.models, a.out)


if __name__ == '__main__':
    main()
