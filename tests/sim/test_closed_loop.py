import numpy as np
import pandas as pd
import pytest

from core.config import Config
from scenes.guide import Stage
from sim.closed_loop import (ContainerPredictor, ahead_gaps, decide, obstacle_guard, open_loop_reference, run_arm,
                             splice_ego, summarize_arm, summary_markdown)
from sim.toysim import AgentSet, agents_from_tracks

from _fixtures import synthetic_scenario

CFG = Config()
STOP_TEXT = {'stop_obstacle': 'Slow down and stop behind the car ahead.'}
STRAIGHT_TEXT = {'straight': 'Keep going straight in this lane.'}


def parked_car_scenario(x_car: float = 40.0) -> dict:
    """The synthetic scenario (ego east at 6 m/s from x = 0, 9 s) with the lead car parked at x_car."""
    sd = synthetic_scenario()
    st = sd['tracks']['v1']['state']
    st['position'][:, 0], st['position'][:, 1] = x_car, 0.0
    st['velocity'][:] = 0.0
    sd['metadata']['tracks_to_predict'] = {'ego': {'track_index': 0, 'track_id': 'ego', 'difficulty': 0, 'object_type': 'VEHICLE'},
                                           'v1': {'track_index': 1, 'track_id': 'v1', 'difficulty': 0, 'object_type': 'VEHICLE'}}
    sd['metadata']['ego_vehicle_parameters'] = {'length': 4.5, 'width': 2.0}
    return sd


def fake_predictor(scenario: dict, t: int) -> dict:
    """Three modes from the ego's current state: straight at the current speed, a stop (2 m/s^2 to rest) and a
    left arc; gt_trajs as predict.py writes them (rows t-20..t+60 of the spliced track)."""
    st = scenario['tracks']['ego']['state']
    pos, head, vel = np.asarray(st['position']), np.asarray(st['heading']), np.asarray(st['velocity'])
    x0, y0, psi = pos[t, 0], pos[t, 1], float(head[t])
    v0 = float(np.linalg.norm(vel[t]))
    dt = np.arange(1, 61) * 0.1
    s_straight = v0 * dt
    a = 2.0                                                       # a stop at a constant 2 m/s^2
    s_stop = np.maximum.accumulate(np.minimum(v0 * dt - 0.5 * a * dt ** 2, v0 ** 2 / (2 * a)))
    th = np.linspace(0, np.pi / 2, 61)[1:]
    arc = np.stack([20 * np.sin(th), 20 * (1 - np.cos(th))], 1)
    R = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
    modes = [np.stack([s_straight, np.zeros(60)], 1), np.stack([s_stop, np.zeros(60)], 1), arc]
    trajs = np.stack([m @ R.T + [x0, y0] for m in modes]).astype(np.float32)
    gt = np.zeros((81, 10), dtype=np.float32)
    for r, k in enumerate(range(t - 20, t + 61)):
        if 0 <= k < len(pos):
            gt[r, :2], gt[r, 6], gt[r, 7:9], gt[r, 9] = pos[k, :2], head[k], vel[k], 1.0
    return {'pred_trajs': trajs, 'pred_scores': np.array([0.6, 0.2, 0.2], dtype=np.float32), 'gt_trajs': gt,
            'pred_file': f'fake___ego___{t}___.pt'}


def test_splice_ego_uses_executed_states_then_extrapolates():
    sd = parked_car_scenario()
    xy, heading, speed = (np.asarray(sd['tracks']['ego']['state']['position'])[:, :2].copy(),
                          np.zeros(91), np.full(91, 6.0))
    xy[21:26] = [[12.3, 0.1], [12.6, 0.2], [12.9, 0.3], [13.2, 0.4], [13.5, 0.5]]      # executed, slower than recorded
    speed[21:26] = 3.0
    heading[25] = 0.1
    out = splice_ego(sd, xy, heading, speed, 25)
    st = out['tracks']['ego']['state']
    assert st['position'][25, :2].tolist() == [13.5, 0.5] and st['position'][12, :2] == pytest.approx([7.2, 0.0])
    assert st['position'][35, :2] == pytest.approx([13.5 + 3.0 * np.cos(0.1), 0.5 + 3.0 * np.sin(0.1)], abs=1e-9)
    assert st['heading'][35] == pytest.approx(0.1) and np.linalg.norm(st['velocity'][35]) == pytest.approx(3.0)
    assert np.all(st['valid'] == 1.0) and st['velocity'][10].tolist() == pytest.approx([6.0, 0.0])
    assert list(out['metadata']['tracks_to_predict']) == ['ego'] and out['metadata']['closed_loop'] == {'step': 25}
    assert np.asarray(sd['tracks']['ego']['state']['position'])[25, 0] == pytest.approx(15.0)      # the source is untouched
    assert out['tracks']['v1'] is sd['tracks']['v1'] and out['map_features'] is sd['map_features']


def test_ahead_gaps_and_obstacle_guard():
    gap, lat = ahead_gaps((0.0, 0.0), 0.0, 4.0, np.array([[30.0, 0.5], [-10.0, 0.0]]), np.array([4.0, 4.0]))
    assert gap.tolist() == pytest.approx([26.0, -14.0]) and lat.tolist() == pytest.approx([0.5, 0.0])
    T = 30
    pos = np.zeros((3, T, 2))
    pos[0, :, 0] = 30.0                  # parked ahead, in the lane
    pos[1, :, 0], pos[1, :, 1] = 30.0, 5.0        # parked ahead, beside the lane
    pos[2, :, 0] = 30.0 + 0.5 * np.arange(T)      # moving ahead at 5 m/s
    agents = AgentSet(pos, np.zeros((3, T)), np.ones((3, T)), np.full(3, 4.0), np.full(3, 2.0))
    cap = obstacle_guard(agents, 0, CFG, 4.0)
    assert cap((0.0, 0.0), 0.0, 0) == pytest.approx(np.sqrt(2 * CFG.guard_decel * (26.0 - CFG.guard_stop_m)))
    assert cap((26.0 - CFG.guard_stop_m, 0.0), 0.0, 0) == pytest.approx(0.0)                        # at the stop gap
    assert cap((26.5, 0.0), 0.0, 0) == 0.0                                                            # inside it: 0
    assert cap((40.0, 0.0), 0.0, 0) == np.inf                                                         # all behind
    only_moving = AgentSet(pos[2:], np.zeros((1, T)), np.ones((1, T)), np.full(1, 4.0), np.full(1, 2.0))
    assert obstacle_guard(only_moving, 0, CFG, 4.0)((0.0, 0.0), 0.0, 5) == np.inf
    assert cap((0.0, 0.0), 0.0, T) == np.inf                                                          # past the end


def test_decide_prefers_the_stopping_mode_under_a_stop_instruction():
    sd = parked_car_scenario()
    from scenario.lanes import LaneGraph
    graph = LaneGraph.from_map_features(sd['map_features'])
    xy, heading, speed = np.asarray(sd['tracks']['ego']['state']['position'])[:, :2], np.zeros(91), np.full(91, 6.0)
    pred = fake_predictor(splice_ego(sd, xy, heading, speed, 20), 20)
    row = decide(pred, graph, STOP_TEXT['stop_obstacle'], sd['tracks']['v1'], 20, CFG)
    assert row['gated'] and row['intent'] == 'stop' and row['mtr_top1'] == 0 and row['chosen'] == 1 and row['changed']
    assert row['stop_1'] and not row['stop_0'] and row['clearance_0'] < 0 < row['clearance_1']
    assert row['stop_mass'] == pytest.approx(0.2)
    plain = decide(pred, graph, '', sd['tracks']['v1'], 20, CFG)
    assert plain['chosen'] == 0 and plain['intent'] is None and not plain['applied']
    straight = decide(pred, graph, STRAIGHT_TEXT['straight'], sd['tracks']['v1'], 20, CFG)
    assert straight['chosen'] == 0


def test_loop_arm_collides_where_guard_arm_stops_short():
    sd = parked_car_scenario()
    stages = [Stage('straight', 0.0, 9.0, 'test')]
    loop, ego_loop = run_arm(sd, 'loop', fake_predictor, stages, STRAIGHT_TEXT, 'v1', CFG, t0=20, period=5)
    assert loop.collision.any() and ego_loop.source.iloc[-1] == 'executed'
    assert loop.chosen.iloc[0] == 0 and not loop.changed.iloc[0]          # 'straight' keeps MTR's top-1 at the start
    assert loop.gap_m.iloc[0] == pytest.approx(40.0 - 12.0 - 4.5, abs=0.01)
    guard, ego_guard = run_arm(sd, 'guard', fake_predictor, stages, STRAIGHT_TEXT, 'v1', CFG, t0=20, period=5)
    assert not guard.collision.any()
    assert ego_guard.speed_mps.iloc[-1] < CFG.stop_speed_mps
    assert CFG.guard_stop_m - 1.0 <= guard.gap_after_m.iloc[-1] <= CFG.guard_stop_m + 1.5
    assert np.isfinite(guard.cap_mps).all() and guard.cap_mps.iloc[0] > guard.cap_mps.iloc[-1]
    assert len(ego_guard) == 91 - 5 + 1 or ego_guard.step.iloc[-1] >= 85


def test_guide_stops_the_loop_arm_before_the_car():
    sd = parked_car_scenario()
    stages = [Stage('stop_obstacle', 0.0, 9.0, 'test')]
    steps, ego = run_arm(sd, 'loop', fake_predictor, stages, STOP_TEXT, 'v1', CFG, t0=20, period=5)
    assert not steps.collision.any() and steps.chosen.iloc[0] == 1 and steps.changed.iloc[0]
    assert ego.speed_mps.iloc[-1] < CFG.stop_speed_mps and steps.gap_after_m.iloc[-1] > 0
    s = summarize_arm(steps, ego, CFG)
    assert s['collision'] is False and s['stopped'] and s['decisions_changed_by_guide'] >= 1 and s['final_gap_m'] > 0
    md = summary_markdown({'loop': s}, {'loop': steps}, None, CFG, 0.5)
    assert '| loop |' in md.splitlines()[6] or 'loop' in md
    assert '## loop: decision by decision' in md


def test_open_loop_reference_and_container_predictor_guard(tmp_path):
    df = pd.DataFrame({'t_rel_s': [1.0, 2.0, 3.0], 'obstacle_present': [False, True, True],
                       'stop_mass_edit': [0.5, 0.1, 0.3], 'mtr_top1_clearance_edit': [5.0, -1.0, 2.0],
                       'rerank_clearance_edit': [5.0, -1.0, -0.5]})
    p = tmp_path / 'obstacle_compare.csv'
    df.to_csv(p, index=False)
    ref = open_loop_reference(p)
    assert ref == {'decisions': 2, 'mean_stop_mass_with_obstacle': pytest.approx(0.2), 'max_stop_mass': 0.3,
                   'mtr_top1_runs_into_it': 1, 'rerank_top1_runs_into_it': 2}
    with pytest.raises(ValueError):
        ContainerPredictor(tmp_path / 'not_under_the_mount', 'sd.pkl', 'sid')


def test_video_renders_a_gif_of_an_arm(tmp_path):
    import torch
    from sim.closed_loop_video import render
    sd = parked_car_scenario()
    pt_dir = tmp_path / 'pt'
    pt_dir.mkdir()

    def saving_predictor(scenario, t):
        pred = fake_predictor(scenario, t)
        torch.save({k: v for k, v in pred.items() if k != 'pred_file'}, pt_dir / pred['pred_file'])
        return pred

    stages = [Stage('stop_obstacle', 0.0, 9.0, 'test')]
    steps, ego = run_arm(sd, 'guard', saving_predictor, stages, STOP_TEXT, 'v1', CFG, t0=20, period=5, horizon=40)
    out = render(sd, steps, ego, pt_dir, stages, STOP_TEXT, tmp_path / 'arm.gif', 'test', t_offset_s=2.0,
                 obstacle_ids=('v1',), fps=5, stride=15, dpi=40)
    assert out.exists() and out.stat().st_size > 1000


def test_server_predictor_file_protocol(tmp_path, monkeypatch):
    import json
    import threading
    import torch
    from core import paths
    from sim.closed_loop import ServerPredictor
    monkeypatch.setattr(paths, 'SCENARIONET', tmp_path)
    sd = parked_car_scenario()
    sp = ServerPredictor('fake', 'sd_fake.pkl', 'ego', server_dir=tmp_path / 'closed_loop_server', timeout_s=10)
    (sp.server_dir / 'requests').mkdir(parents=True)
    (sp.server_dir / 'results').mkdir()
    answered = []

    def fake_server():            # answers the first request with a prediction, the second with an error
        while len(answered) < 2:
            for rq in sorted((sp.server_dir / 'requests').glob('*.json')):
                r = json.loads(rq.read_text())
                assert r['database'] == '/mnt/scenarionet/closed_loop_loop' and r['file'] == 'sd_fake.pkl'
                assert (tmp_path / 'closed_loop_loop' / 'closed_loop_loop_0' / 'sd_fake.pkl').exists()
                if not answered:
                    torch.save(fake_predictor(sd, r['step']), sp.server_dir / 'results' / f'{rq.stem}.pt')
                else:
                    (sp.server_dir / 'results' / f'{rq.stem}.error').write_text('Traceback: boom')
                answered.append(r['step'])
                rq.unlink()
            threading.Event().wait(0.05)

    th = threading.Thread(target=fake_server, daemon=True)
    th.start()
    fn = sp.bind(tmp_path / 'closed_loop_loop', tmp_path / 'keep')
    pred = fn(sd, 25)
    assert pred['pred_file'] == 'fake___ego___25___.pt' and (tmp_path / 'keep' / 'fake___ego___25___.pt').exists()
    assert np.asarray(pred['pred_trajs']).shape == (3, 60, 2) and len(sp.seconds) == 1
    with pytest.raises(RuntimeError, match='boom'):
        fn(sd, 30)
    th.join(timeout=2)
    assert answered == [25, 30]
