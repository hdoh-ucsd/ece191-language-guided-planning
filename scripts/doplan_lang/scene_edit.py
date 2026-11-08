"""Add obstacles to a converted scene at a chosen time and place, write the edited ScenarioNet database, and
compare MTR's output before and after (design: docs/superpowers/specs/2026-11-07-scene-edit-obstacles-design.md).

The scene (clip + start timestamp, what the video shows) selects the environment; obstacles are given in video
terms: seconds from the scene start, metres ahead of and beside the car at a chosen video time. The edited
scenario is a plain dict pickle like the converter's, so MTR reads it unchanged.

  PYTHONPATH=scripts python3 -m doplan_lang.scene_edit build --scenarionet scenarionet_data/nuplan_scenes \\
      --nuplan nuplan_data --scenes outputs/doplan_scenes/scenes.csv --scene scene7 \\
      --obstacles outputs/doplan_scenes/scenes/scene7/scene7_obstacles.json --out scenarionet_data/nuplan_scenes_edit
  docker compose run --rm -e SCENARIONET_DIR=/mnt/scenarionet/nuplan_scenes_edit mtr \\
      bash /opt/mtr-scripts/run_inference.sh debug_max_nb_scenarios=100000
  PYTHONPATH=scripts python3 -m doplan_lang.scene_edit compare \\
      --original-scenarionet scenarionet_data/nuplan_scenes --edited-scenarionet scenarionet_data/nuplan_scenes_edit \\
      --original outputs/doplan_scenes_guided/scenes/scene7/scene7.csv --edited outputs/doplan_scenes_edit/scenes/scene7/scene7.csv \\
      --guide outputs/doplan_scenes_edit/scene7_guide.json --obstacle obs_car --moments 4,5.5,7 --out outputs/doplan_scenes_edit
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .align import load_lidar_frames, load_summary
from .config import Config
from .lanes import final_speed, load_scenario
from .rerank import load_prediction
from .run_all import find_db
from .scene_guide import _scenario_for_scene
from .scene_report import read_scenes

SIZES = {'VEHICLE': (4.6, 1.9, 1.6), 'PEDESTRIAN': (0.75, 0.75, 1.8), 'TRAFFIC_CONE': (0.3, 0.3, 1.15)}
NUPLAN_TYPE = {'VEHICLE': 0, 'PEDESTRIAN': 1, 'TRAFFIC_CONE': 3}
ENCODER_TYPES = ('VEHICLE', 'PEDESTRIAN')     # UniTraj maps other ScenarioNet types to UNSET and drops them


@dataclass(frozen=True)
class ObstacleSpec:
    id: str
    kind: str
    t_on: float                 # seconds from the scene start, inclusive
    t_off: float                # inclusive
    ahead_m: float              # arc length along the ego's recorded path from the ego at anchor_t
    lateral_m: float = 0.0      # + left of the path
    speed_mps: float = 0.0      # 0 parked; > 0 moves forward along the path
    anchor_t: float | None = None
    length_m: float | None = None
    width_m: float | None = None
    height_m: float | None = None

    def __post_init__(self):
        if self.kind not in SIZES:
            raise ValueError(f'obstacle {self.id!r}: kind {self.kind!r} not in {sorted(SIZES)}')
        if self.t_off <= self.t_on:
            raise ValueError(f'obstacle {self.id!r}: t_off must be after t_on')
        if self.anchor_t is None:
            object.__setattr__(self, 'anchor_t', self.t_on)

    @property
    def size(self) -> tuple[float, float, float]:
        d = SIZES[self.kind]
        return (self.length_m or d[0], self.width_m or d[1], self.height_m or d[2])


def read_specs(path: Path) -> list[ObstacleSpec]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError(f'{path}: expected a JSON list of obstacles')
    return [ObstacleSpec(**d) for d in data]


# ---------------------------------------------------------------- placement

def _steps(scenario: dict) -> np.ndarray:
    return np.asarray(scenario['metadata']['ts'], dtype=np.float64)


def step_of(t_scene: float, ts: np.ndarray, scene_offset_s: float) -> int:
    return int(np.argmin(np.abs(ts - (t_scene + scene_offset_s))))


def ego_path(scenario: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(xy, cumulative arc length, unwrapped heading, z) of the ego's recorded track."""
    ego = scenario['tracks'][scenario['metadata'].get('sdc_id', 'ego')]['state']
    pos = np.asarray(ego['position'], dtype=np.float64)
    xy = pos[:, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return xy, s, np.unwrap(np.asarray(ego['heading'], dtype=np.float64)), pos[:, 2]


def point_on_path(xy: np.ndarray, s: np.ndarray, psi: np.ndarray, s_target: float, lateral_m: float) -> tuple[float, float, float]:
    """(x, y, heading) at arc length s_target along the path, offset lateral_m to the left; beyond either end the
    end heading extrapolates. Standstill steps (repeated s) are collapsed before interpolating."""
    su, idx = np.unique(s, return_index=True)
    if s_target <= su[0]:
        h = psi[idx[0]]
        base = xy[idx[0]] + (s_target - su[0]) * np.array([math.cos(h), math.sin(h)])
    elif s_target >= su[-1]:
        h = psi[idx[-1]]
        base = xy[idx[-1]] + (s_target - su[-1]) * np.array([math.cos(h), math.sin(h)])
    else:
        h = float(np.interp(s_target, su, psi[idx]))
        base = np.array([np.interp(s_target, su, xy[idx, 0]), np.interp(s_target, su, xy[idx, 1])])
    p = base + lateral_m * np.array([-math.sin(h), math.cos(h)])
    return float(p[0]), float(p[1]), float(h)


def place_obstacle(scenario: dict, spec: ObstacleSpec, scene_offset_s: float) -> dict:
    """A track in the converter's layout: zeros and valid 0.0 outside [t_on, t_off]."""
    ts = _steps(scenario)
    n = len(ts)
    xy, s, psi, z = ego_path(scenario)
    k_anchor = step_of(spec.anchor_t, ts, scene_offset_s)
    k_on, k_off = step_of(spec.t_on, ts, scene_offset_s), step_of(spec.t_off, ts, scene_offset_s)
    s0 = float(s[k_anchor]) + spec.ahead_m
    L, W, H = spec.size
    pos, head, vel, valid = np.zeros((n, 3)), np.zeros(n), np.zeros((n, 2)), np.zeros(n)
    for k in range(k_on, k_off + 1):
        x, y, h = point_on_path(xy, s, psi, s0 + spec.speed_mps * (ts[k] - ts[k_on]), spec.lateral_m)
        pos[k] = (x, y, z[k_anchor])
        head[k] = h
        vel[k] = (spec.speed_mps * math.cos(h), spec.speed_mps * math.sin(h))
        valid[k] = 1.0
    return {'type': spec.kind,
            'state': {'position': pos, 'heading': head, 'velocity': vel, 'valid': valid,
                      'length': np.full((n, 1), L), 'width': np.full((n, 1), W), 'height': np.full((n, 1), H)},
            'metadata': {'track_length': n, 'nuplan_type': NUPLAN_TYPE[spec.kind], 'type': spec.kind,
                         'object_id': spec.id, 'nuplan_id': spec.id}}


def add_obstacles(scenario: dict, specs: list[ObstacleSpec], scene_offset_s: float) -> dict:
    """Deep copy with the obstacle tracks appended (existing track indices keep their meaning) and the
    metadata summaries updated; `metadata['edits']` records what was added and where."""
    out = copy.deepcopy(scenario)
    md = out['metadata']
    ns = md.setdefault('number_summary', {})
    os_ = md.setdefault('object_summary', {})
    edits = md.setdefault('edits', [])
    for spec in specs:
        if spec.id in out['tracks']:
            raise ValueError(f'track id {spec.id!r} already exists in the scenario')
        tr = place_obstacle(out, spec, scene_offset_s)
        out['tracks'][spec.id] = tr
        st = tr['state']
        valid = st['valid'] > 0
        moved = float(np.sum(np.linalg.norm(np.diff(st['position'][valid, :2], axis=0), axis=1))) if valid.sum() > 1 else 0.0
        os_[spec.id] = {'type': spec.kind, 'object_id': spec.id, 'track_length': len(valid), 'moving_distance': moved,
                        'valid_length': int(valid.sum()), 'continuous_valid_length': int(valid.sum())}
        ns['num_objects'] = int(ns.get('num_objects', 0)) + 1
        if isinstance(ns.get('object_types'), set):
            ns['object_types'].add(spec.kind)
        each = ns.setdefault('num_objects_each_type', {})
        each[spec.kind] = int(each.get(spec.kind, 0)) + 1
        if spec.speed_mps > 0:
            ns['num_moving_objects'] = int(ns.get('num_moving_objects', 0)) + 1
            mv = ns.setdefault('num_moving_objects_each_type', {})
            mv[spec.kind] = int(mv.get(spec.kind, 0)) + 1
        k_on = int(np.argmax(valid))
        edits.append({**asdict(spec), 'first_step': k_on, 'last_step': int(np.where(valid)[0][-1]),
                      'x_on': float(st['position'][k_on, 0]), 'y_on': float(st['position'][k_on, 1]),
                      'heading_on_deg': float(np.degrees(st['heading'][k_on])),
                      'in_encoder': spec.kind in ENCODER_TYPES})
    return out


class _Numpy1Pickler(pickle._Pickler):
    """Writes numpy objects under their numpy 1.x module path (numpy.core, not numpy._core) so that the MTR
    container, which runs numpy 1.x, can load files written by a numpy 2 host."""

    def save_global(self, obj, name=None):
        module = getattr(obj, '__module__', None) or ''
        if module.startswith('numpy._core'):
            name = name or getattr(obj, '__qualname__', None) or obj.__name__
            self.save(module.replace('numpy._core', 'numpy.core', 1))
            self.save(name)
            self.write(pickle.STACK_GLOBAL)
            self.memoize(obj)
            return
        return super().save_global(obj, name)


def dump_compat(obj, path: Path) -> None:
    with open(path, 'wb') as f:
        _Numpy1Pickler(f, protocol=4).dump(obj)


def write_database(scenario: dict, dst: Path, filename: str) -> Path:
    """A ScenarioNet database in the converter's nested layout: <dst>/<dst name>_0/<pickle> with summary and
    mapping files in the shard and at the top level (the project's loaders glob one level of subdirectories)."""
    dst = Path(dst)
    shard = dst / f'{dst.name}_0'
    shard.mkdir(parents=True, exist_ok=True)
    path = shard / filename
    dump_compat(scenario, path)
    for folder, where in ((shard, ''), (dst, shard.name)):
        dump_compat({filename: scenario['metadata']}, folder / 'dataset_summary.pkl')
        dump_compat({filename: where}, folder / 'dataset_mapping.pkl')
    return path


# ---------------------------------------------------------------- comparison

def obstacle_clearance(traj_xy: np.ndarray, track: dict, step0: int) -> float:
    """Smallest centre distance between a predicted trajectory (future step i is scenario step step0 + 1 + i)
    and the obstacle while it exists, minus half the obstacle's length. NaN if the obstacle never exists."""
    st = track['state']
    n = len(st['valid'])
    steps = np.minimum(step0 + 1 + np.arange(len(traj_xy)), n - 1)
    valid = st['valid'][steps] > 0
    if not valid.any():
        return float('nan')
    d = np.linalg.norm(np.asarray(traj_xy)[valid] - st['position'][steps][valid, :2], axis=1)
    return float(d.min() - float(st['length'][steps[0], 0]) / 2)


def _future(pred: dict, past_len: int) -> tuple[np.ndarray, np.ndarray]:
    gt = np.asarray(pred['gt_trajs'])
    return gt[past_len:, :2], gt[past_len:, -1] > 0


def mode_summary(pred: dict, track: dict | None, step0: int, cfg: Config) -> dict:
    trajs = np.asarray(pred['pred_trajs'])
    scores = np.asarray(pred['pred_scores'], dtype=np.float64)
    scores = scores / scores.sum() if scores.sum() > 0 else scores
    top = int(np.argmax(scores))
    rows = []
    for m in range(len(trajs)):
        xy = trajs[m]
        rows.append({'mode': m, 'score': float(scores[m]), 'final_speed': float(final_speed(xy, cfg.sim_dt)),
                     'path_m': float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))),
                     'clearance_m': obstacle_clearance(xy, track, step0) if track is not None else float('nan')})
    stop_mass = sum(r['score'] for r in rows if r['final_speed'] < cfg.stop_speed_mps
                    and (math.isnan(r['clearance_m']) or r['clearance_m'] > 0))
    fut_xy, fut_valid = _future(pred, cfg.past_len)
    rec = obstacle_clearance(fut_xy[fut_valid], track, step0) if track is not None and fut_valid.any() else float('nan')
    return {'top1': top, 'modes': rows, 'stop_mass': stop_mass, 'recorded_clearance_m': rec}


def compare_tables(orig: pd.DataFrame, edit: pd.DataFrame, pt_orig: Path, pt_edit: Path, track: dict,
                   ego_xy: np.ndarray, cfg: Config) -> pd.DataFrame:
    rows = []
    moments = sorted(set(orig.t_rel_s.round(3)) & set(edit.t_rel_s.round(3)))
    for t in moments:
        ro = orig[orig.t_rel_s.round(3) == t].iloc[0]
        re_ = edit[edit.t_rel_s.round(3) == t].iloc[0]
        step0 = int(ro.time_index)
        po, pe = load_prediction(pt_orig / ro.pred_file), load_prediction(pt_edit / re_.pred_file)
        now = np.asarray(po['gt_trajs'])[cfg.past_len - 1, :2]
        if np.linalg.norm(now - ego_xy[step0]) > 0.1:
            raise RuntimeError(f'prediction frame mismatch at step {step0}: gt now {now} vs ego track {ego_xy[step0]}')
        so, se = mode_summary(po, track, step0, cfg), mode_summary(pe, track, step0, cfg)
        mo, me = so['modes'][so['top1']], se['modes'][se['top1']]
        rows.append({'t_rel_s': t, 'step': step0,
                     'obstacle_present': bool(track['state']['valid'][min(step0 + 1, len(track['state']['valid']) - 1)] > 0),
                     'mtr_top1_final_speed_orig': mo['final_speed'], 'mtr_top1_final_speed_edit': me['final_speed'],
                     'mtr_top1_path_orig': mo['path_m'], 'mtr_top1_path_edit': me['path_m'],
                     'mtr_top1_clearance_orig': mo['clearance_m'], 'mtr_top1_clearance_edit': me['clearance_m'],
                     'stop_mass_orig': so['stop_mass'], 'stop_mass_edit': se['stop_mass'],
                     'rerank_top1_orig': int(ro.new_top1), 'rerank_top1_edit': int(re_.new_top1),
                     'rerank_clearance_orig': so['modes'][int(ro.new_top1)]['clearance_m'],
                     'rerank_clearance_edit': se['modes'][int(re_.new_top1)]['clearance_m'],
                     'rerank_final_speed_edit': se['modes'][int(re_.new_top1)]['final_speed'],
                     'recorded_clearance': se['recorded_clearance_m'],
                     'instruction_orig': ro.instruction, 'instruction_edit': re_.instruction})
    return pd.DataFrame(rows)


def compare_markdown(table: pd.DataFrame, spec: dict) -> str:
    def f(v, nd=1):
        return '-' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{nd}f}'
    lines = ['# Obstacle edit: MTR and the re-ranked top-1 before and after', '',
             f'Obstacle `{spec["id"]}` ({spec["kind"]}, {spec["length_m"] or SIZES[spec["kind"]][0]:.1f} m long) placed '
             f'{spec["ahead_m"]:.0f} m ahead of the ego at {spec["anchor_t"]:.1f} s, lateral {spec["lateral_m"]:+.1f} m, '
             f'speed {spec["speed_mps"]:.1f} m/s, present from {spec["t_on"]:.1f} to {spec["t_off"]:.1f} s '
             f'(scene seconds). Clearance = smallest centre distance between a trajectory and the obstacle while it '
             f'exists, minus half its length; below 0 the path runs into it. "Stop mass" = MTR probability on modes '
             f'that end below 1 m/s without reaching the obstacle. Final speed over the last 0.5 s of the mode.', '',
             '| t (s) | obstacle | MTR top-1 final speed orig -> edit (m/s) | MTR top-1 path orig -> edit (m) | '
             'MTR top-1 clearance orig -> edit (m) | stop mass orig -> edit | re-ranked top-1 clearance orig -> edit (m) | '
             'recorded future clearance (m) | guide (edited) |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in table.itertuples(index=False):
        lines.append(f'| {r.t_rel_s:.1f} | {"yes" if r.obstacle_present else "no"} | '
                     f'{f(r.mtr_top1_final_speed_orig)} -> {f(r.mtr_top1_final_speed_edit)} | '
                     f'{f(r.mtr_top1_path_orig, 0)} -> {f(r.mtr_top1_path_edit, 0)} | '
                     f'{f(r.mtr_top1_clearance_orig)} -> {f(r.mtr_top1_clearance_edit)} | '
                     f'{f(r.stop_mass_orig, 2)} -> {f(r.stop_mass_edit, 2)} | '
                     f'{f(r.rerank_clearance_orig)} -> {f(r.rerank_clearance_edit)} | {f(r.recorded_clearance)} | '
                     f'{r.instruction_edit} |')
    pres = table[table.obstacle_present]
    if len(pres):
        hit = lambda c: int((pres[c] < 0).sum())   # noqa: E731
        lines += ['', f'Moments with the obstacle present: {len(pres)}.',
                  f'- MTR top-1 runs into it on {hit("mtr_top1_clearance_orig")} of them before the edit and '
                  f'{hit("mtr_top1_clearance_edit")} after; mean stop mass {pres.stop_mass_orig.mean():.2f} -> {pres.stop_mass_edit.mean():.2f}.',
                  f'- The re-ranked top-1 runs into it on {hit("rerank_clearance_orig")} (unedited guide) and '
                  f'{hit("rerank_clearance_edit")} (edited guide) of them.',
                  f'- The recorded future runs into it on {hit("recorded_clearance")} of them (the driver never saw it).']
    return '\n'.join(lines) + '\n'


def plot_moments(table: pd.DataFrame, moments: list[float], orig: pd.DataFrame, edit: pd.DataFrame, pt_orig: Path,
                 pt_edit: Path, track: dict, map_features: dict, cfg: Config, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from .scene_paths import _draw_map

    ink = '#0b0b0b'
    c_mode, c_top, c_rec, c_obs = '#2a78d6', '#eb6834', ink, '#e34948'
    fig, axes = plt.subplots(len(moments), 2, figsize=(12, 4.6 * len(moments)), squeeze=False)
    for i, t in enumerate(moments):
        for j, (name, tab, pt) in enumerate((('original', orig, pt_orig), ('with obstacle', edit, pt_edit))):
            ax = axes[i][j]
            sub = tab[tab.t_rel_s.round(3) == round(t, 3)]
            if sub.empty:
                ax.set_axis_off()
                continue
            r = sub.iloc[0]
            pred = load_prediction(pt / r.pred_file)
            step0 = int(r.time_index)
            gt = np.asarray(pred['gt_trajs'])
            hist, fut, fv = gt[:cfg.past_len, :2], gt[cfg.past_len:, :2], gt[cfg.past_len:, -1] > 0
            trajs, scores = np.asarray(pred['pred_trajs']), np.asarray(pred['pred_scores'], dtype=np.float64)
            scores = scores / scores.sum()
            cx, cy = hist[-1]
            xlim, ylim = (cx - 15, cx + 55), (cy - 25, cy + 25)
            _draw_map(ax, map_features, np.zeros(2), xlim, ylim)
            ax.plot(hist[:, 0], hist[:, 1], color=ink, lw=2.5, label='history')
            ax.plot(fut[fv, 0], fut[fv, 1], color=c_rec, lw=2, ls='--', label='recorded future')
            top = int(np.argmax(scores))
            for m in np.argsort(scores):
                ax.plot(trajs[m, :, 0], trajs[m, :, 1], color=c_top if m == top else c_mode, lw=2.5 if m == top else 1.5,
                        alpha=0.35 + 0.65 * float(scores[m]) if m != top else 1.0,
                        label=('MTR top-1' if m == top else 'other modes') if m in (top, int(np.argsort(scores)[0])) else None)
                ax.text(trajs[m, -1, 0], trajs[m, -1, 1], f'{scores[m]:.2f}', fontsize=7, color=ink)
            if int(r.new_top1) != top:
                m = int(r.new_top1)
                ax.plot(trajs[m, :, 0], trajs[m, :, 1], color='#1baf7a', lw=2.5, label='re-ranked top-1')
            st = track['state']
            k = min(step0 + 1, len(st['valid']) - 1)
            if st['valid'][k] > 0:
                L, W, h = float(st['length'][k, 0]), float(st['width'][k, 0]), float(st['heading'][k])
                cxo, cyo = st['position'][k, :2]
                R = np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])
                box = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]]) @ R.T + [cxo, cyo]
                if j == 0:    # the unedited run: show where the obstacle will be, not as present
                    ax.add_patch(Polygon(box, closed=True, facecolor='none', edgecolor=c_obs, ls='--', lw=1.5,
                                         label='obstacle position (absent here)'))
                else:
                    ax.add_patch(Polygon(box, closed=True, facecolor=c_obs, edgecolor=ink, alpha=0.8, label='obstacle'))
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect('equal')
            tr = table[table.t_rel_s.round(3) == round(t, 3)]
            extra = ''
            if len(tr):
                tr = tr.iloc[0]
                v = tr.mtr_top1_final_speed_edit if j else tr.mtr_top1_final_speed_orig
                c = tr.mtr_top1_clearance_edit if j else tr.mtr_top1_clearance_orig
                sm = tr.stop_mass_edit if j else tr.stop_mass_orig
                extra = f'\nMTR top-1 final speed {v:.1f} m/s, clearance {c:.1f} m, stop mass {sm:.2f}'
            ax.set_title(f'+{t:.1f} s, {name}{extra}', fontsize=9, color=ink)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc='upper left', frameon=False)
            ax.tick_params(labelsize=7, colors=ink)
    fig.suptitle(title, color=ink)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- CLI

def build(a) -> Path:
    scene = {s.name: s for s in read_scenes(a.scenes)}[a.scene]
    summary = load_summary(a.scenarionet)
    frames = load_lidar_frames(find_db(a.nuplan, scene.clip_id))
    sid, scenario_start_log_s = _scenario_for_scene(summary, frames, scene)
    from .align import log_start_us
    scene_offset_s = (scene.start_us - log_start_us(frames)) / 1e6 - scenario_start_log_s
    sd = load_scenario(a.scenarionet, sid)
    specs = read_specs(a.obstacles)
    out = add_obstacles(sd, specs, scene_offset_s)
    out['metadata']['edit_source'] = {'scenarionet': str(a.scenarionet), 'scene': scene.name, 'scene_offset_s': scene_offset_s}
    filename = f'sd_nuplan_v1.1_{sid}.pkl'
    path = write_database(out, a.out, filename)
    record = {'scene': scene.name, 'scenario_id': sid, 'scene_offset_s': scene_offset_s, 'database': str(a.out),
              'file': str(path), 'edits': out['metadata']['edits']}
    (Path(a.out) / 'edit.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    print(f'{scene.name}: scenario {sid} + {len(specs)} obstacle(s) -> {path}')
    for e in out['metadata']['edits']:
        print(f'  {e["id"]}: {e["kind"]} at ({e["x_on"]:.1f}, {e["y_on"]:.1f}) heading {e["heading_on_deg"]:.0f} deg, '
              f'steps {e["first_step"]}..{e["last_step"]} (scene {e["t_on"]:.1f}..{e["t_off"]:.1f} s), '
              f'{"seen by the encoder" if e["in_encoder"] else "NOT an encoder type (simulator only)"}')
    return path


def compare(a) -> Path:
    cfg = Config()
    g = json.loads(Path(a.guide).read_text(encoding='utf-8'))
    sid = g['scenario_id']
    sd = load_scenario(a.edited_scenarionet, sid)
    track = sd['tracks'][a.obstacle]
    spec = next(e for e in sd['metadata']['edits'] if e['id'] == a.obstacle)
    ego_xy = np.asarray(sd['tracks'][sd['metadata'].get('sdc_id', 'ego')]['state']['position'])[:, :2]
    orig, edit = pd.read_csv(a.original), pd.read_csv(a.edited)
    pt_o, pt_e = Path(a.original_scenarionet) / 'output_MTR', Path(a.edited_scenarionet) / 'output_MTR'
    table = compare_tables(orig, edit, pt_o, pt_e, track, ego_xy, cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'obstacle_compare.csv', index=False)
    md = compare_markdown(table, spec)
    (out / 'obstacle_compare.md').write_text(md, encoding='utf-8')
    moments = [float(x) for x in a.moments.split(',')] if a.moments else list(table.t_rel_s[table.obstacle_present][:3])
    plot_moments(table, moments, orig, edit, pt_o, pt_e, track, sd['map_features'], cfg, out / 'obstacle_modes.png',
                 f'{g["scene"]}: MTR modes without and with the obstacle')
    print(md)
    return out / 'obstacle_compare.md'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the edited ScenarioNet database')
    b.add_argument('--scenarionet', type=Path, required=True, help='source database')
    b.add_argument('--nuplan', type=Path, required=True)
    b.add_argument('--scenes', type=Path, required=True)
    b.add_argument('--scene', required=True)
    b.add_argument('--obstacles', type=Path, required=True, help='JSON list of obstacle specifications')
    b.add_argument('--out', type=Path, required=True, help='new database directory')
    b.set_defaults(fn=build)
    c = sub.add_parser('compare', help='MTR modes and re-ranked top-1 before and after the edit')
    c.add_argument('--original-scenarionet', type=Path, required=True)
    c.add_argument('--edited-scenarionet', type=Path, required=True)
    c.add_argument('--original', type=Path, required=True, help='scene_report <scene>.csv of the unedited run')
    c.add_argument('--edited', type=Path, required=True, help='scene_report <scene>.csv of the edited run')
    c.add_argument('--guide', type=Path, required=True, help='<scene>_guide.json of the edited build')
    c.add_argument('--obstacle', required=True, help='obstacle id')
    c.add_argument('--moments', default=None, help='comma-separated scene seconds for the figure')
    c.add_argument('--out', type=Path, required=True)
    c.set_defaults(fn=compare)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    main()
