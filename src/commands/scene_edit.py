"""l-mtr scene-edit: add obstacles to a scene's scenario, or compare MTR's modes before and after (scenes.edit)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from scenes import edit


def main(argv=None):
    ap = opt.parser(edit.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the edited ScenarioNet database')
    opt.add_scenarionet(b, help='source database')
    opt.add_nuplan(b)
    opt.add_scenes(b)
    b.add_argument('--scene', required=True, help='scene name in --scenes')
    b.add_argument('--obstacles', type=Path, required=True, help='JSON list of obstacle specifications (experiments/scenes/<scene>/obstacles.json)')
    b.add_argument('--out', type=Path, required=True, help='new database directory (data/scenarionet/<name>)')
    c = sub.add_parser('compare', help='MTR modes and re-ranked top-1 before and after the edit')
    c.add_argument('--original-scenarionet', type=Path, required=True)
    c.add_argument('--edited-scenarionet', type=Path, required=True)
    c.add_argument('--original', type=Path, required=True, help='scene-report <scene>.csv of the unedited run')
    c.add_argument('--edited', type=Path, required=True, help='scene-report <scene>.csv of the edited run')
    c.add_argument('--guide', type=Path, required=True, help='<scene>_guide.json of the edited build')
    c.add_argument('--obstacle', required=True, help='obstacle id')
    c.add_argument('--moments', default=None, help='comma-separated scene seconds for the figure')
    c.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'build':
        return edit.build(a.scenarionet, a.nuplan, a.scenes, a.scene, a.obstacles, a.out)
    moments = [float(x) for x in a.moments.split(',')] if a.moments else None
    return edit.compare(a.original_scenarionet, a.edited_scenarionet, a.original, a.edited, a.guide, a.obstacle, a.out,
                        moments=moments)


if __name__ == '__main__':
    main()
