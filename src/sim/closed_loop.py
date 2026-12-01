"""Closed-loop re-prediction on a scene (design: docs/superpowers/specs/2026-11-09-closed-loop-reprediction-design.md).

MTR conditions on the ego's history. In the open-loop runs that history is the recorded drive, so a
forecaster that never saw the driver brake never offers a braking mode. Here the toy simulator executes
the mode the language guide picks, the executed states replace the ego's track up to "now", MTR predicts
again from that database, and so on along the scene. Two arms: `loop` executes the chosen mode exactly;
`guard` executes it under a safety speed cap that stops the ego a few metres behind any stopped object
in its path, so that the history contains a braking onset.

    ./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes_edit \
        --guide outputs/doplan_scenes_edit/scene7_guide.json --obstacle obs_car --arm loop --arm guard \
        --open-loop outputs/doplan_scenes_edit/obstacle_compare.csv --out outputs/closed_loop_scene7
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from core import paths
from core.config import Config
from language.text import first_action_clause, rule_intent, split_clauses
from rerank.evaluate import json_safe
from rerank.fusion import fuse, gate_open, load_prediction, one_hot
from rerank.geometry import compat, mode_features
from scenario.lanes import LaneGraph, load_scenario, mode_manoeuvres
from scenes.edit import mode_summary, write_database
from scenes.guide import Stage, instruction_at
from sim.toysim import AgentSet, agents_from_tracks, boxes_overlap, simulate

ARMS = ('loop', 'guard')
Predictor = Callable[[dict, int], dict]      # predict(spliced scenario, scenario step) -> prediction dict (predict.py's fields)
T0_DEFAULT = 20                               # first step with 2 s of history: scene time 0.0 s


# ---------------------------------------------------------------- ego track

def ego_arrays(scenario: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xy [T, 2], heading [T], speed [T]) of the recorded ego, as float copies."""
    st = scenario['tracks'][scenario['metadata'].get('sdc_id', 'ego')]['state']
    xy = np.asarray(st['position'], dtype=np.float64)[:, :2].copy()
    heading = np.asarray(st['heading'], dtype=np.float64).reshape(-1).copy()
    speed = np.linalg.norm(np.asarray(st['velocity'], dtype=np.float64)[:, :2], axis=1)
    return xy, heading, speed


def splice_ego(scenario: dict, xy, heading, speed, t: int, dt: float = 0.1) -> dict:
    """The scenario with the ego's track replaced: steps <= t from the arrays (recorded and executed states),
    steps > t a constant-speed, constant-heading extrapolation of the state at t, valid throughout, and the
    ego as the only prediction target. A shallow copy: tracks, map and the other agents are shared."""
    md = scenario['metadata']
    sdc = md.get('sdc_id', 'ego')
    ego = scenario['tracks'][sdc]
    st = ego['state']
    n = len(np.asarray(st['valid']).reshape(-1))
    xy, heading, speed = (np.asarray(a, dtype=np.float64) for a in (xy, heading, speed))
    k = np.arange(n)
    ahead = np.maximum(k - t, 0) * dt
    x = np.where(k <= t, xy[:, 0], xy[t, 0] + speed[t] * ahead * math.cos(heading[t]))
    y = np.where(k <= t, xy[:, 1], xy[t, 1] + speed[t] * ahead * math.sin(heading[t]))
    psi = np.where(k <= t, heading, heading[t])
    v = np.where(k <= t, speed, speed[t])
    pos = np.asarray(st['position'], dtype=np.float64).copy()
    pos[:, 0], pos[:, 1] = x, y
    state = dict(st)
    state.update({'position': pos, 'heading': psi, 'velocity': np.stack([v * np.cos(psi), v * np.sin(psi)], 1),
                  'valid': np.ones(n, dtype=np.float64)})
    tracks = dict(scenario['tracks'])
    tracks[sdc] = {**ego, 'state': state}
    ttp = md.get('tracks_to_predict') or {}
    entry = ttp.get(sdc) or {'track_index': list(scenario['tracks']).index(sdc), 'track_id': sdc, 'difficulty': 0,
                             'object_type': ego.get('type', 'VEHICLE')}
    out = dict(scenario)
    out['tracks'] = tracks
    out['metadata'] = {**md, 'tracks_to_predict': {sdc: entry}, 'closed_loop': {'step': int(t)}}
    return out


# ---------------------------------------------------------------- safety speed cap

def ahead_gaps(xy, heading: float, ego_length: float, centres, lengths) -> tuple[np.ndarray, np.ndarray]:
    """(gap, lateral) of each centre seen from the ego: gap is the distance along the ego's heading from the
    ego's front to the object's rear (negative when level or behind), lateral the offset left of the heading line."""
    d = np.atleast_2d(np.asarray(centres, dtype=np.float64)) - np.asarray(xy, dtype=np.float64)
    c, s = math.cos(heading), math.sin(heading)
    lon = c * d[:, 0] + s * d[:, 1]
    lat = -s * d[:, 0] + c * d[:, 1]
    return lon - np.atleast_1d(np.asarray(lengths, dtype=np.float64)) / 2 - ego_length / 2, lat


def obstacle_guard(agents: AgentSet, step0: int, cfg: Config, ego_length: float) -> Callable:
    """`speed_cap(xy, heading, i)` for sim.toysim.simulate: at simulator step i (scenario step step0 + 1 + i), the
    speed from which a constant deceleration cfg.guard_decel stops the ego cfg.guard_stop_m behind the nearest
    stopped object ahead within cfg.guard_corridor_m of its heading line; infinity when there is none."""
    T = agents.positions.shape[1] if len(agents.lengths) else 0

    def cap(xy, heading, i):
        step = step0 + 1 + i
        if step >= T:
            return math.inf
        ok = agents.valid[:, step] > 0
        if not ok.any():
            return math.inf
        c = agents.positions[ok, step]
        prev = max(step - 1, 0)
        prev_ok = agents.valid[ok, prev] > 0
        speed = np.where(prev_ok, np.linalg.norm(c - agents.positions[ok, prev], axis=1) / cfg.sim_dt, 0.0)
        gap, lat = ahead_gaps(xy, heading, ego_length, c, agents.lengths[ok])
        lon = gap + agents.lengths[ok] / 2 + ego_length / 2
        sel = (lon > 0) & (np.abs(lat) <= cfg.guard_corridor_m) & (speed < cfg.stop_speed_mps)
        if not sel.any():
            return math.inf
        return math.sqrt(2.0 * cfg.guard_decel * max(0.0, float(gap[sel].min()) - cfg.guard_stop_m))
    return cap


# ---------------------------------------------------------------- one decision

def decide(pred: dict, graph: LaneGraph | None, text: str, obstacle: dict | None, step: int, cfg: Config) -> dict:
    """Re-rank one prediction under the instruction `text` ('' when none is active): the rule of rerank_pairs
    (fused argmax when the gate is open, else MTR's top-1), with the per-mode features, lane labels, stop flags,
    clearances to the obstacle and the stop mass of scenes.edit.mode_summary."""
    trajs = np.asarray(pred['pred_trajs'], dtype=np.float64)[:, :, :2]
    scores = np.asarray(pred['pred_scores'], dtype=np.float64)
    norm = scores / scores.sum() if scores.sum() > 0 else scores
    feats = mode_features(pred['pred_trajs'], pred['gt_trajs'], cfg.past_len)
    man, _ = mode_manoeuvres(pred, graph, cfg)
    has_map = graph is not None and len(graph) > 0
    labels = [m.label for m in man] if has_map else None
    stops = [m.stop for m in man] if has_map else None
    gated = gate_open(pred['pred_trajs'], feats, scores, cfg)
    intent = rule_intent(first_action_clause(split_clauses(text))) if text else None
    applied = bool(gated and intent is not None)
    fused = fuse(scores, compat(feats, one_hot(intent), cfg, labels, stops), cfg.lam) if applied else norm
    mtr_top1 = int(np.argmax(scores))
    chosen = int(np.argmax(fused)) if applied else mtr_top1
    summary = mode_summary(pred, obstacle, step, cfg)
    row = {'instruction': text, 'intent': intent, 'gated': bool(gated), 'applied': applied,
           'mtr_top1': mtr_top1, 'chosen': chosen, 'changed': chosen != mtr_top1,
           'stop_mass': float(summary['stop_mass']), 'n_modes': len(trajs)}
    for m in range(len(trajs)):
        r = summary['modes'][m]
        row.update({f's_mtr_{m}': float(norm[m]), f's_fused_{m}': float(fused[m]), f'label_{m}': man[m].label,
                    f'stop_{m}': bool(man[m].stop), f'final_speed_{m}': r['final_speed'], f'clearance_{m}': r['clearance_m'],
                    f'path_{m}': r['path_m']})
    for which, m in (('mtr_top1', mtr_top1), ('chosen', chosen)):
        row[f'{which}_label'] = man[m].label
        row[f'{which}_stop'] = bool(man[m].stop)
        row[f'{which}_clearance'] = summary['modes'][m]['clearance_m']
        row[f'{which}_final_speed'] = summary['modes'][m]['final_speed']
    return row


# ---------------------------------------------------------------- the loop

def _gap_to(obstacle: dict | None, step: int, xy, heading: float, ego_length: float) -> float:
    if obstacle is None:
        return math.nan
    st = obstacle['state']
    n = len(np.asarray(st['valid']).reshape(-1))
    k = min(step, n - 1)
    if not st['valid'][k] > 0:
        return math.nan
    gap, _ = ahead_gaps(xy, heading, ego_length, np.asarray(st['position'])[k, :2], float(st['length'][k, 0]))
    return float(gap[0])


def run_arm(scenario: dict, arm: str, predictor: Predictor, stages: list[Stage], texts: dict[str, str],
            obstacle_id: str | None, cfg: Config, *, t0: int = T0_DEFAULT, horizon: int | None = None, period: int = 5,
            log=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One arm of the closed loop: (steps table, ego table). Decisions every `period` steps from t0 to `horizon`
    (default: the last step that leaves a full period); a collision of the executed ego with a replayed agent ends
    the arm. `log(message)` reports progress."""
    if arm not in ARMS:
        raise ValueError(f'arm {arm!r} not in {ARMS}')
    md = scenario['metadata']
    sdc = md.get('sdc_id', 'ego')
    ts = np.asarray(md['ts'], dtype=np.float64)
    T = len(ts)
    horizon = T - 1 - period if horizon is None else min(horizon, T - 1 - period)
    xy, heading, speed = ego_arrays(scenario)
    source = np.array(['recorded'] * T, dtype=object)
    agents = agents_from_tracks(scenario['tracks'], sdc)
    graph = LaneGraph.from_map_features(scenario.get('map_features', {}))
    vp = md.get('ego_vehicle_parameters') or {}
    L, W = float(vp.get('length') or cfg.sim_ego_length), float(vp.get('width') or cfg.sim_ego_width)
    obstacle = scenario['tracks'][obstacle_id] if obstacle_id else None
    rows = []
    t, last = t0, t0
    while t <= horizon:
        spliced = splice_ego(scenario, xy, heading, speed, t, dt=cfg.sim_dt)
        pred = predictor(spliced, t)
        _, text = instruction_at(stages, float(ts[t]), texts)
        row = decide(pred, graph, text, obstacle, t, cfg)
        plan = np.asarray(pred['pred_trajs'], dtype=np.float64)[row['chosen'], :, :2]
        cap = obstacle_guard(agents, t, cfg, L) if arm == 'guard' else None
        ex = simulate(plan, xy[t], float(heading[t]), float(speed[t]), cfg, speed_cap=cap)
        collision_step = None
        for i in range(min(period, T - 1 - t)):
            k = t + 1 + i
            xy[k], heading[k], speed[k], source[k] = ex['xy'][i], ex['heading'][i], ex['speed'][i], 'executed'
            last = k
            c, h, ln, wd = agents.at(k)
            if len(c) and boxes_overlap(xy[k], heading[k], L, W, c, h, ln, wd).any():
                collision_step = k
                break
        row.update({'arm': arm, 'step': t, 't_rel_s': float(ts[t] - ts[t0]), 'ego_speed_mps': float(speed[t]),
                    'gap_m': _gap_to(obstacle, t, xy[t], float(heading[t]), L),
                    'gap_after_m': _gap_to(obstacle, last, xy[last], float(heading[last]), L),
                    'speed_after_mps': float(speed[last]),
                    'cap_mps': float(cap(xy[t], float(heading[t]), -1)) if cap is not None else math.nan,
                    'collision': collision_step is not None, 'collision_step': collision_step,
                    'pred_file': pred.get('pred_file', '')})
        rows.append(row)
        if log:
            log(f'{arm} t={row["t_rel_s"]:.1f}s "{text}" gate {"open" if row["gated"] else "closed"} '
                f'MTR top-1 {row["mtr_top1"]} -> chosen {row["chosen"]} stop mass {row["stop_mass"]:.2f} '
                f'speed {row["ego_speed_mps"]:.1f} m/s gap {row["gap_m"]:.1f} m'
                + (f' COLLISION at step {collision_step}' if collision_step is not None else ''))
        if collision_step is not None:
            break
        t += period
    steps = pd.DataFrame(rows)
    ego = pd.DataFrame({'step': np.arange(last + 1), 't_rel_s': ts[:last + 1] - ts[t0], 'x': xy[:last + 1, 0],
                        'y': xy[:last + 1, 1], 'heading': heading[:last + 1], 'speed_mps': speed[:last + 1],
                        'source': source[:last + 1]})
    return steps, ego


# ---------------------------------------------------------------- MTR in the container

class ContainerPredictor:
    """predict(scenario, step): writes the scenario as the ScenarioNet database `db_dir` (under data/scenarionet,
    which the mtr container mounts), runs `l-mtr mtr <name>` on it and returns the ego's prediction at `step`,
    copied into `keep_dir` when given. One container run (model load, cache, inference) per call."""

    def __init__(self, db_dir: Path, filename: str, scenario_id: str, sdc_id: str = 'ego',
                 l_mtr: Path | None = None, keep_dir: Path | None = None):
        self.db_dir, self.filename, self.scenario_id, self.sdc_id = Path(db_dir), filename, scenario_id, sdc_id
        self.l_mtr = Path(l_mtr) if l_mtr else paths.ROOT / 'l-mtr'
        self.keep_dir = Path(keep_dir) if keep_dir else None
        self.seconds: list[float] = []
        if self.db_dir.parent.resolve() != paths.SCENARIONET.resolve():
            raise ValueError(f'{self.db_dir} must be a directory directly under {paths.SCENARIONET} (the container mount)')

    def __call__(self, scenario: dict, step: int) -> dict:
        if self.db_dir.exists():
            shutil.rmtree(self.db_dir)
        write_database(scenario, self.db_dir, self.filename)
        t0 = time.time()
        r = subprocess.run([str(self.l_mtr), 'mtr', self.db_dir.name, 'debug_max_nb_scenarios=100000'],
                           capture_output=True, text=True)
        self.seconds.append(time.time() - t0)
        pt = self.db_dir / 'output_MTR' / f'{self.scenario_id}___{self.sdc_id}___{step}___.pt'
        if r.returncode != 0 or not pt.exists():
            tail = '\n'.join((r.stderr or r.stdout).splitlines()[-20:])
            raise RuntimeError(f'MTR run failed at step {step} (exit {r.returncode}, {pt.name} '
                               f'{"written" if pt.exists() else "missing"}):\n{tail}')
        if self.keep_dir is not None:
            self.keep_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pt, self.keep_dir / pt.name)
        pred = load_prediction(pt)
        pred['pred_file'] = pt.name
        return pred


class ServerPredictor:
    """predict(scenario, step) through the persistent predictor (src/mtr/closed_loop_server.py) running in one mtr
    container: the scenario is written as a database under data/scenarionet, a request file names it and the step,
    the server answers with the prediction file. `start()` launches the container and waits for the model (a few
    minutes, once per run); `stop()` ends it. `bind(db_dir, keep_dir)` gives the per-arm callable the loop takes."""

    def __init__(self, scenario_id: str, filename: str, sdc_id: str = 'ego', server_dir: Path | None = None,
                 timeout_s: float = 600.0, start_timeout_s: float = 1200.0, log=None):
        self.scenario_id, self.filename, self.sdc_id = scenario_id, filename, sdc_id
        self.server_dir = Path(server_dir) if server_dir else paths.SCENARIONET / 'closed_loop_server'
        self.timeout_s, self.start_timeout_s, self.log = timeout_s, start_timeout_s, log or (lambda m: None)
        self.seconds: list[float] = []
        self.proc = None
        self.n = 0
        if self.server_dir.parent.resolve() != paths.SCENARIONET.resolve():
            raise ValueError(f'{self.server_dir} must be a directory directly under {paths.SCENARIONET} (the container mount)')

    @property
    def mount(self) -> str:
        return f'/mnt/scenarionet/{self.server_dir.name}'

    def start(self):
        for d in ('requests', 'results'):
            if (self.server_dir / d).exists():
                shutil.rmtree(self.server_dir / d)
            (self.server_dir / d).mkdir(parents=True, exist_ok=True)
        for f in ('ready', 'stop'):
            (self.server_dir / f).unlink(missing_ok=True)
        script = paths.ROOT / 'src' / 'mtr'
        self.logfile = open(self.server_dir / 'server.log', 'w', encoding='utf-8')
        self.proc = subprocess.Popen([str(paths.ROOT / 'docker' / 'run-docker.sh'), 'run', '-T', '-v', f'{script}:/opt/cl-scripts:ro',
                                      'mtr', 'python3', '/opt/cl-scripts/closed_loop_server.py', self.mount],
                                     stdout=self.logfile, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        t0 = time.time()
        self.log(f'server: starting the mtr container (log: {self.server_dir / "server.log"})')
        while not (self.server_dir / 'ready').exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f'the predictor container exited with {self.proc.returncode} before it was ready:\n{self._tail()}')
            if time.time() - t0 > self.start_timeout_s:
                self.stop()
                raise RuntimeError(f'the predictor was not ready after {self.start_timeout_s:.0f} s:\n{self._tail()}')
            time.sleep(1.0)
        self.load_s = time.time() - t0
        self.log(f'server: model ready after {self.load_s:.0f} s')
        return self

    def _tail(self, n: int = 20) -> str:
        try:
            return '\n'.join((self.server_dir / 'server.log').read_text(encoding='utf-8', errors='replace').splitlines()[-n:])
        except OSError:
            return ''

    def stop(self):
        if self.proc is None:
            return
        (self.server_dir / 'stop').write_text('stop', encoding='utf-8')
        try:
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
        self.proc = None
        self.logfile.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def predict(self, scenario: dict, step: int, db_dir: Path, keep_dir: Path | None = None) -> dict:
        db_dir = Path(db_dir)
        if db_dir.parent.resolve() != paths.SCENARIONET.resolve():
            raise ValueError(f'{db_dir} must be a directory directly under {paths.SCENARIONET} (the container mount)')
        if db_dir.exists():
            shutil.rmtree(db_dir)
        write_database(scenario, db_dir, self.filename)
        self.n += 1
        rid = f'{self.n:04d}_{step}'
        req = self.server_dir / 'requests' / f'{rid}.json'
        tmp = req.with_suffix('.tmp')
        tmp.write_text(json.dumps({'database': f'/mnt/scenarionet/{db_dir.name}', 'file': self.filename,
                                   'object_id': self.sdc_id, 'step': int(step)}), encoding='utf-8')
        tmp.replace(req)
        t0 = time.time()
        res, err = self.server_dir / 'results' / f'{rid}.pt', self.server_dir / 'results' / f'{rid}.error'
        while not res.exists() and not err.exists():
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f'the predictor container exited with {self.proc.returncode}:\n{self._tail()}')
            if time.time() - t0 > self.timeout_s:
                raise RuntimeError(f'no answer from the predictor after {self.timeout_s:.0f} s for step {step}:\n{self._tail()}')
            time.sleep(0.2)
        self.seconds.append(time.time() - t0)
        if err.exists():
            raise RuntimeError(f'the predictor failed at step {step}:\n{err.read_text(encoding="utf-8")}')
        pred = load_prediction(res)
        name = f'{self.scenario_id}___{self.sdc_id}___{step}___.pt'
        pred['pred_file'] = name
        if keep_dir is not None:
            Path(keep_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(res, Path(keep_dir) / name)
        return pred

    def bind(self, db_dir: Path, keep_dir: Path | None = None) -> Predictor:
        return lambda scenario, step: self.predict(scenario, step, db_dir, keep_dir)


# ---------------------------------------------------------------- summary, figure

def summarize_arm(steps: pd.DataFrame, ego: pd.DataFrame, cfg: Config) -> dict:
    present = steps[steps.gap_m.notna()]
    moving = present[present.ego_speed_mps >= cfg.stop_speed_mps]
    over = steps[steps.stop_mass > 0.5]
    last = ego.iloc[-1]
    return {'decisions': int(len(steps)),
            'collision': bool(steps.collision.any()),
            'collision_t_rel_s': float(steps[steps.collision].t_rel_s.iloc[0]) if steps.collision.any() else None,
            'final_speed_mps': float(last.speed_mps),
            'stopped': bool(last.speed_mps < cfg.stop_speed_mps),
            'final_gap_m': float(steps.gap_after_m.iloc[-1]) if len(steps) else math.nan,
            'min_gap_m': float(np.nanmin(np.concatenate([steps.gap_m.to_numpy(float), steps.gap_after_m.to_numpy(float)])))
            if len(steps) and (steps.gap_m.notna().any() or steps.gap_after_m.notna().any()) else math.nan,
            'first_stop_mass_over_half_t_rel_s': float(over.t_rel_s.iloc[0]) if len(over) else None,
            'mean_stop_mass_moving_with_obstacle': float(moving.stop_mass.mean()) if len(moving) else math.nan,
            'max_stop_mass': float(steps.stop_mass.max()) if len(steps) else math.nan,
            'decisions_changed_by_guide': int(steps.changed.sum()),
            'decisions_chosen_stops': int(steps.chosen_stop.sum()),
            'decisions_mtr_top1_stops': int(steps.mtr_top1_stop.sum()),
            'last_t_rel_s': float(ego.t_rel_s.iloc[-1])}


def open_loop_reference(compare_csv: Path) -> dict:
    """The same quantities from `l-mtr scene-edit compare` (obstacle_compare.csv) where they exist."""
    df = pd.read_csv(compare_csv)
    pres = df[df.obstacle_present]
    return {'decisions': int(len(pres)), 'mean_stop_mass_with_obstacle': float(pres.stop_mass_edit.mean()),
            'max_stop_mass': float(pres.stop_mass_edit.max()),
            'mtr_top1_runs_into_it': int((pres.mtr_top1_clearance_edit < 0).sum()),
            'rerank_top1_runs_into_it': int((pres.rerank_clearance_edit < 0).sum())}


def _f(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '-'
    return f'{v:.{nd}f}' if isinstance(v, float) else str(v)


def summary_markdown(summ: dict, steps: dict[str, pd.DataFrame], ref: dict | None, cfg: Config, period_s: float) -> str:
    arms = list(summ)
    lines = ['# Closed-loop re-prediction: the ego drives its own forecasts', '',
             f'Every {period_s:g} s the simulator executes the mode the guide picks (fused argmax when the gate is open, '
             'else MTR\'s top-1), the executed states replace the ego\'s history, and MTR predicts again from that database. '
             '`loop`: the chosen mode as it is. `guard`: under a safety speed cap that stops the ego '
             f'{cfg.guard_stop_m:g} m behind a stopped object in its path ({cfg.guard_decel:g} m/s^2). Stop mass = MTR '
             f'probability on modes that end below {cfg.stop_speed_mps:g} m/s without reaching the obstacle. Gap = ego front '
             'to obstacle rear along the heading. ADE against the recorded future is not reported: the loop leaves the '
             'recorded path by design.', '',
             '| | ' + ' | '.join(arms) + (' | open loop (2026-11-07) |' if ref else ' |'),
             '|---|' + '---|' * (len(arms) + (1 if ref else 0))]
    rows = [('decisions with MTR', 'decisions', 'decisions'),
            ('collision', 'collision', None), ('collision at (s)', 'collision_t_rel_s', None),
            ('stopped at the end', 'stopped', None), ('final speed (m/s)', 'final_speed_mps', None),
            ('final gap to the obstacle (m)', 'final_gap_m', None), ('smallest gap (m)', 'min_gap_m', None),
            ('first decision with stop mass > 0.5 (s)', 'first_stop_mass_over_half_t_rel_s', None),
            ('mean stop mass, obstacle present, ego moving', 'mean_stop_mass_moving_with_obstacle', 'mean_stop_mass_with_obstacle'),
            ('largest stop mass', 'max_stop_mass', 'max_stop_mass'),
            ('decisions where the guide changed the top-1', 'decisions_changed_by_guide', None),
            ('decisions whose chosen mode stops', 'decisions_chosen_stops', None),
            ('decisions whose MTR top-1 stops', 'decisions_mtr_top1_stops', None)]
    for name, key, rkey in rows:
        cells = [_f(summ[a].get(key)) for a in arms]
        if ref:
            cells.append(_f(ref.get(rkey)) if rkey else '-')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    if ref:
        lines += ['', f'Open loop: MTR top-1 runs into the obstacle at {ref["mtr_top1_runs_into_it"]} of {ref["decisions"]} '
                      f'moments, the re-ranked top-1 at {ref["rerank_top1_runs_into_it"]}.']
    for a in arms:
        df = steps[a]
        lines += ['', f'## {a}: decision by decision', '',
                  '| t (s) | instruction | gate | MTR scores | fused | top-1 MTR -> chosen (label) | stop mass | '
                  'ego speed (m/s) | gap (m) | cap (m/s) | outcome |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in df.itertuples(index=False):
            n = int(r.n_modes)
            mtr = ' '.join(f'{getattr(r, f"s_mtr_{m}"):.2f}' for m in range(n))
            fus = ' '.join(f'{getattr(r, f"s_fused_{m}"):.2f}' for m in range(n))
            lab = f'{r.chosen_label or "-"}{"+stop" if r.chosen_stop else ""}'
            out = 'collision' if r.collision else ('stopped' if r.speed_after_mps < cfg.stop_speed_mps else '')
            lines.append(f'| {r.t_rel_s:.1f} | {r.instruction or "(none)"} | {"open" if r.gated else "closed"} | {mtr} | {fus} | '
                         f'{r.mtr_top1} -> {r.chosen} ({lab}) | {r.stop_mass:.2f} | {r.ego_speed_mps:.1f} | {_f(r.gap_m, 1)} | '
                         f'{_f(r.cap_mps, 1) if np.isfinite(r.cap_mps) else "-"} | {out} |')
    return '\n'.join(lines) + '\n'


def plot_closed_loop(steps: dict[str, pd.DataFrame], egos: dict[str, pd.DataFrame], recorded: pd.DataFrame | None,
                     stages: list[Stage], texts: dict[str, str], t_offset_s: float, ref: pd.DataFrame | None,
                     cfg: Config, path: Path, title: str) -> Path:
    """Speed, gap to the obstacle and stop mass against scene time, per arm; the recorded drive's speed and the
    open-loop stop mass as references; the guide's stages as bands."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, grid = '#0b0b0b', '#e6e5e1'
    series = {'loop': '#2a78d6', 'guard': '#eb6834'}
    band = {'turn_right': '#f3e6c8', 'turn_left': '#f3e6c8', 'straight': '#e6eef7', 'stop': '#f6dcd6',
            'stop_obstacle': '#f0c9c0', 'proceed': '#e2f0dc'}
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax in axes:
        for s in stages:
            ax.axvspan(s.t_on - t_offset_s, s.t_off - t_offset_s, color=band.get(s.kind, '#eeeeee'), lw=0, zorder=0)
        ax.grid(True, color=grid, lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink)
    ax = axes[0]
    if recorded is not None:
        ax.plot(recorded.t_rel_s, recorded.speed_mps, color='0.6', lw=1.5, ls='--', label='recorded drive')
    for a, e in egos.items():
        ax.plot(e.t_rel_s, e.speed_mps, color=series.get(a, ink), lw=2, label=a)
        st = steps[a]
        if st.collision.any():
            ax.plot(e.t_rel_s.iloc[-1], e.speed_mps.iloc[-1], 'x', color=series.get(a, ink), ms=10, mew=2.5)
    ax.set_ylabel('ego speed (m/s)', color=ink)
    ymax = max(float(e.speed_mps.max()) for e in egos.values()) * 1.5 + 0.5
    ax.set_ylim(0, ymax)
    for s in stages:
        ax.text((s.t_on + s.t_off) / 2 - t_offset_s, ymax * 0.97, f'{s.kind}\n"{texts.get(s.kind, "")}"', ha='center',
                va='top', fontsize=7, color=ink, wrap=True)
    ax.legend(frameon=False, fontsize=8, loc='center right')
    ax = axes[1]
    for a, st in steps.items():
        ax.plot(st.t_rel_s, st.gap_m, color=series.get(a, ink), lw=2, marker='o', ms=3, label=a)
    ax.axhline(cfg.guard_stop_m, color='0.5', lw=1, ls=':', label=f'guard stop gap {cfg.guard_stop_m:g} m')
    ax.axhline(0, color=ink, lw=0.8)
    ax.set_ylabel('gap to the obstacle (m)', color=ink)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax = axes[2]
    if ref is not None:
        pres = ref[ref.obstacle_present]
        ax.plot(pres.t_rel_s, pres.stop_mass_edit, color='0.6', lw=1.5, ls='--', marker='o', ms=3, label='open loop (recorded history)')
    for a, st in steps.items():
        ax.plot(st.t_rel_s, st.stop_mass, color=series.get(a, ink), lw=2, marker='o', ms=3, label=a)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel('MTR stop mass', color=ink)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    axes[-1].set_xlabel('seconds from the scene start', color=ink)
    fig.suptitle(title, color=ink)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- CLI

def load_guide(guide_json: Path) -> tuple[dict, list[Stage], dict[str, str]]:
    g = json.loads(Path(guide_json).read_text(encoding='utf-8'))
    return g, [Stage(**s) for s in g['stages']], g['texts']


def run(scenarionet: Path, guide: Path, out: Path, arms: list[str], *, obstacle: str | None, open_loop: Path | None = None,
        period_s: float = 0.5, horizon_s: float = 12.0, t0: int = T0_DEFAULT, predictor: str = 'server',
        predictor_for=None, log=print) -> dict:
    """The closed loop on the scene of `guide` (<scene>_guide.json of the database `scenarionet`) for each arm:
    <out>/<arm>/{steps.csv, ego.csv, pt/}, <out>/summary.{json,md}, closed_loop.png. `predictor`: 'server' (one
    container with the model loaded once) or 'container' (one `l-mtr mtr` run per decision); `predictor_for(arm)
    -> Predictor` replaces both (tests). Returns the summary."""
    scenarionet, out = Path(scenarionet), Path(out)
    cfg = Config()
    g, stages, texts = load_guide(guide)
    sid = g['scenario_id']
    sd = load_scenario(scenarionet, sid)
    if not sd or 'tracks' not in sd:
        raise SystemExit(f'scenario {sid} not found in {scenarionet}')
    if obstacle and obstacle not in sd['tracks']:
        raise SystemExit(f'obstacle {obstacle!r} is not a track of scenario {sid}')
    ts = np.asarray(sd['metadata']['ts'], dtype=np.float64)
    period = max(1, int(round(period_s / cfg.sim_dt)))
    horizon = t0 + int(round(horizon_s / cfg.sim_dt))
    out.mkdir(parents=True, exist_ok=True)
    filename, sdc = f'sd_nuplan_v1.1_{sid}.pkl', sd['metadata'].get('sdc_id', 'ego')
    server = None
    if predictor_for is None and predictor == 'server':
        server = ServerPredictor(sid, filename, sdc, log=log).start()
    steps, egos, summ = {}, {}, {}
    try:
        for arm in arms:
            arm_dir = out / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            if predictor_for is not None:
                pred_fn = predictor_for(arm)
            elif server is not None:
                n_before = len(server.seconds)
                pred_fn = server.bind(paths.SCENARIONET / f'closed_loop_{arm}', arm_dir / 'pt')
            else:
                pred_fn = ContainerPredictor(paths.SCENARIONET / f'closed_loop_{arm}', filename, sid, sdc, keep_dir=arm_dir / 'pt')
            t_start = time.time()
            st, ego = run_arm(sd, arm, pred_fn, stages, texts, obstacle, cfg, t0=t0, horizon=horizon, period=period, log=log)
            st.to_csv(arm_dir / 'steps.csv', index=False)
            ego.to_csv(arm_dir / 'ego.csv', index=False)
            steps[arm], egos[arm] = st, ego
            summ[arm] = summarize_arm(st, ego, cfg)
            secs = server.seconds[n_before:] if server is not None else getattr(pred_fn, 'seconds', [])
            summ[arm]['seconds_per_prediction'] = float(np.mean(secs)) if secs else None
            summ[arm]['wall_s'] = time.time() - t_start
            log(f'{arm}: {summ[arm]["decisions"]} decisions in {summ[arm]["wall_s"] / 60:.1f} min'
                + (f', {summ[arm]["seconds_per_prediction"]:.1f} s per prediction' if secs else ''))
    finally:
        if server is not None:
            server.stop()
    ref = open_loop_reference(open_loop) if open_loop else None
    rec_xy, rec_h, rec_v = ego_arrays(sd)
    recorded = pd.DataFrame({'t_rel_s': ts - ts[t0], 'speed_mps': rec_v})
    md = summary_markdown(summ, steps, ref, cfg, period * cfg.sim_dt)
    (out / 'summary.md').write_text(md, encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(json_safe({'scene': g['scene'], 'scenario_id': sid, 'obstacle': obstacle,
                                                            'period_s': period * cfg.sim_dt, 'horizon_s': horizon_s, 't0': t0,
                                                            'predictor': predictor if predictor_for is None else 'injected',
                                                            'model_load_s': getattr(server, 'load_s', None),
                                                            'arms': summ, 'open_loop': ref}), indent=2), encoding='utf-8')
    plot_closed_loop(steps, egos, recorded, stages, texts, float(ts[t0]), pd.read_csv(open_loop) if open_loop else None, cfg,
                     out / 'closed_loop.png', f'{g["scene"]}: closed-loop re-prediction with the obstacle')
    print(md)
    return summ
