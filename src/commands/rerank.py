"""l-mtr rerank: the whole language chain on one ScenarioNet database (rerank.pipeline)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from rerank import pipeline


def main(argv=None) -> dict:
    ap = opt.parser(pipeline.__doc__)
    opt.add_scenarionet(ap)
    opt.add_nuplan(ap)
    opt.add_csv(ap)
    ap.add_argument('--out', type=Path, required=True, help='the run directory (outputs/<run>)')
    ap.add_argument('--retrain', action='store_true', help='retrain word2vec and the classifier even if present')
    ap.add_argument('--no-pt', action='store_true', help='do not write reranked_pt/ copies (tens of thousands of files on the real run)')
    ap.add_argument('--lam', type=float, default=None, help='fusion exponent (default Config.lam)')
    opt.add_exclude_log(ap)
    ap.add_argument('--compat', choices=('map', 'geometry'), default=None,
                    help='compatibility source for every variant (default Config.compat_source)')
    a = ap.parse_args(argv)
    return pipeline.run(a.scenarionet, a.nuplan, a.csv, a.out, retrain=a.retrain, no_pt=a.no_pt, lam=a.lam,
                        exclude_log=a.exclude_log, compat=a.compat)


if __name__ == '__main__':
    main()
