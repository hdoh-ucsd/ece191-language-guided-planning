"""l-mtr counterfactual: same scene, different instructions (scenes.counterfactual)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from scenes import counterfactual as cf


def main(argv=None) -> None:
    ap = opt.parser(cf.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('guides', help='one one-stage guide per instruction, for `l-mtr closed-loop run`')
    g.add_argument('--guide', type=Path, required=True, help='<scene>_guide.json of the scene')
    g.add_argument('--out', type=Path, required=True)
    o = sub.add_parser('open-loop', help='re-rank the recorded-history predictions with each instruction (no GPU)')
    opt.add_scenarionet(o)
    o.add_argument('--guide', type=Path, required=True)
    o.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('summary', help='counterfactual.{csv,md}; paths.png when closed-loop runs exist')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--scenarionet', type=Path, default=None)
    s.add_argument('--guide', type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'guides':
        for p in cf.write_guides(a.guide, a.out):
            print(p)
    elif a.cmd == 'open-loop':
        print(cf.open_loop(a.scenarionet, a.guide, a.out))
    else:
        print(cf.summarize(a.out).to_string(index=False))
        if a.scenarionet and a.guide:
            print(cf.plot_paths(a.out, a.scenarionet, a.guide))


if __name__ == '__main__':
    main()
