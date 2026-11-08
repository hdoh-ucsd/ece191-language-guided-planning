"""l-mtr toysim: execute every selected trajectory of a run in the toy simulator and score it (sim.toysim)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from sim import toysim


def main(argv=None) -> dict:
    ap = opt.parser(toysim.__doc__)
    opt.add_scenarionet(ap)
    ap.add_argument('--reranked', type=Path, required=True, help='reranked.csv of a `l-mtr rerank` run')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-pairs', type=int, default=None, help='random sample of pairs (default: all)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    return toysim.simulate_run(a.reranked, a.scenarionet, a.out, max_pairs=a.max_pairs, seed=a.seed)


if __name__ == '__main__':
    main()
