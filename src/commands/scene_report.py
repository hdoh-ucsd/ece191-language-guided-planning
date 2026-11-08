"""l-mtr scene-report: MTR's modes before and after re-ranking at every moment of a scene (scenes.report)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from scenes import report


def main(argv=None) -> list[Path]:
    ap = opt.parser(report.__doc__)
    opt.add_scenarionet(ap)
    opt.add_nuplan(ap)
    opt.add_csv(ap)
    ap.add_argument('--run', type=Path, required=True, help='`l-mtr rerank` output dir holding reranked.csv')
    opt.add_scenes(ap)
    ap.add_argument('--out', type=Path, default=None, help='default: <run>/scenes')
    ap.add_argument('--horizon-s', type=float, default=10.0)
    ap.add_argument('--tol-s', type=float, default=0.3)
    ap.add_argument('--plot-every-s', type=float, default=2.0)
    a = ap.parse_args(argv)
    return report.run(a.scenarionet, a.nuplan, a.csv, a.run, a.scenes, out=a.out, horizon_s=a.horizon_s,
                      tol_s=a.tol_s, plot_every_s=a.plot_every_s)


if __name__ == '__main__':
    main()
