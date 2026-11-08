"""l-mtr scene-guide: build the time-stepped guide of a scene, or compare runs per moment (scenes.guide)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from scenes import guide


def main(argv=None):
    ap = opt.parser(guide.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='timeline, stages, guide rows and merged CSV for one scene')
    opt.add_scenarionet(b)
    opt.add_nuplan(b)
    opt.add_csv(b)
    opt.add_scenes(b)
    b.add_argument('--scene', required=True, help='scene name in --scenes')
    b.add_argument('--texts', type=Path, default=None, help='CSV with columns stage, instruction (overrides the defaults)')
    b.add_argument('--out', type=Path, required=True, help='directory for <scene>_timeline.csv, _guide.csv/.json/.md/.png')
    b.add_argument('--merged-csv', type=Path, default=None, help='release CSV with the clip rows replaced by the guide')
    b.add_argument('--prefix', default=None, help='annotation id prefix (default guide_<scene>)')
    c = sub.add_parser('compare', help='per-moment table and figure across runs')
    c.add_argument('--run', action='append', required=True, help='"name=path/to/<scene>.csv" of a scene-report run; repeatable')
    c.add_argument('--guide', type=Path, default=None, help='<scene>_guide.json from build (adds the figure)')
    c.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'build':
        return guide.build(a.scenarionet, a.nuplan, a.csv, a.scenes, a.scene, a.out, texts_csv=a.texts,
                           merged_csv=a.merged_csv, prefix=a.prefix)
    runs = dict(spec.split('=', 1) for spec in a.run)
    return guide.compare({n: Path(p) for n, p in runs.items()}, a.out, a.guide)


if __name__ == '__main__':
    main()
