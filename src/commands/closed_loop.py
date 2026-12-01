"""l-mtr closed-loop: the ego drives its own forecasts (sim.closed_loop), and the video of one arm (sim.closed_loop_video)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from sim import closed_loop


def main(argv=None):
    ap = opt.parser(closed_loop.__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='the closed loop on one scene, one MTR container run per decision')
    opt.add_scenarionet(r, help='edited database with the scene (data/scenarionet/nuplan_scenes_edit)')
    r.add_argument('--guide', type=Path, required=True, help='<scene>_guide.json of the scene (stages and texts)')
    r.add_argument('--obstacle', default=None, help='track id of the obstacle the gaps and clearances refer to')
    r.add_argument('--arm', action='append', choices=list(closed_loop.ARMS), default=None,
                   help='loop (chosen mode as it is) and/or guard (under the safety speed cap); default both')
    r.add_argument('--open-loop', type=Path, default=None, help='obstacle_compare.csv of the open-loop run (reference column)')
    r.add_argument('--period-s', type=float, default=0.5, help='seconds between decisions (MTR predicts every 0.5 s)')
    r.add_argument('--horizon-s', type=float, default=12.0, help='last decision, seconds from the scene start')
    r.add_argument('--out', type=Path, required=True, help='run directory (outputs/closed_loop_<scene>)')
    r.add_argument('--predictor', choices=['server', 'container'], default='server',
                   help='server: one mtr container with the model loaded once (src/mtr/closed_loop_server.py); '
                        'container: one `l-mtr mtr` run per decision (about 5 min each)')
    v = sub.add_parser('video', help='video of one arm of a run')
    opt.add_scenarionet(v, help='the database the run used')
    v.add_argument('--run', type=Path, required=True, help='run directory of `closed-loop run`')
    v.add_argument('--arm', required=True, choices=list(closed_loop.ARMS))
    v.add_argument('--guide', type=Path, required=True, help='<scene>_guide.json (stages and texts for the timeline)')
    v.add_argument('--obstacle', action='append', default=None, help='track ids drawn as obstacles (default: the edits of the scenario)')
    v.add_argument('--fps', type=int, default=10)
    v.add_argument('--stride', type=int, default=1, help='scenario steps per frame')
    v.add_argument('--out', type=Path, required=True, help='.mp4 (ffmpeg) or .gif (outputs/videos/<scene>_closed_loop_<arm>.mp4)')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        return closed_loop.run(a.scenarionet, a.guide, a.out, a.arm or list(closed_loop.ARMS), obstacle=a.obstacle,
                               open_loop=a.open_loop, period_s=a.period_s, horizon_s=a.horizon_s, predictor=a.predictor)
    return video(a.scenarionet, a.run, a.arm, a.guide, a.out, obstacles=a.obstacle, fps=a.fps, stride=a.stride)


def video(scenarionet: Path, run_dir: Path, arm: str, guide: Path, out: Path, *, obstacles=None, fps: int = 10,
          stride: int = 1) -> Path:
    import pandas as pd
    from scenario.lanes import load_scenario
    from sim import closed_loop_video
    g, stages, texts = closed_loop.load_guide(guide)
    sd = load_scenario(Path(scenarionet), g['scenario_id'])
    run_dir = Path(run_dir)
    steps = pd.read_csv(run_dir / arm / 'steps.csv')
    ego = pd.read_csv(run_dir / arm / 'ego.csv')
    ids = tuple(obstacles) if obstacles else tuple(e['id'] for e in sd['metadata'].get('edits', []))
    t0 = int(steps.step.min()) if len(steps) else closed_loop.T0_DEFAULT
    titles = {'loop': 'closed loop: the ego executes the mode the guide picks',
              'guard': 'closed loop with the safety speed cap: the ego brakes for the obstacle, MTR sees its own braking'}
    path = closed_loop_video.render(sd, steps, ego, run_dir / arm / 'pt', stages, texts, Path(out),
                                    f'{g["scene"]}, {titles[arm]}', t_offset_s=float(sd['metadata']['ts'][t0]),
                                    obstacle_ids=ids, fps=fps, stride=stride)
    print(f'wrote {path}')
    return path


if __name__ == '__main__':
    main()
