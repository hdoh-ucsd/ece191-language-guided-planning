"""Time-stepped language guide for one converted scene (design: docs/superpowers/specs/2026-11-07-time-stepped-guide-design.md).

The long doPlan windows say nothing about *when* the stop sign, the light or the car ahead is in
front of the ego. This module rebuilds what a passenger sees from the ScenarioNet scenario of a
scene (ego motion, lane graph, other agents), cuts the drive into stages with fixed rules, gives
every stage one instruction, and writes the stages as doPlan-schema rows so that `run_all.py`
evaluates the re-ranker with a guide that is aligned to the time step.

Build the guide for a scene:

  PYTHONPATH=scripts python3 -m doplan_lang.scene_guide build \\
      --scenarionet scenarionet_data/nuplan_scenes --nuplan nuplan_data \\
      --csv nuplan_data/doplan/release_annotationsV1.csv \\
      --scenes outputs/doplan_scenes/scenes.csv --scene scene7 \\
      --texts outputs/doplan_scenes/scenes/scene7/scene7_texts.csv \\
      --out outputs/doplan_scenes/scenes/scene7 --merged-csv outputs/doplan_scenes_guided/guide_scene7.csv

Compare per-scene moment tables of several runs (run_all + scene_report):

  PYTHONPATH=scripts python3 -m doplan_lang.scene_guide compare \\
      --run "doPlan windows=outputs/doplan_scenes_guided/baseline_h12/scene7/scene7.csv" \\
      --run "time-stepped guide=outputs/doplan_scenes_guided/scenes/scene7/scene7.csv" \\
      --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/doplan_scenes_guided
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .align import load_lidar_frames, load_summary, log_start_us, scenario_start_frame
from .config import Config
from .lanes import LaneGraph, load_scenario
from .run_all import find_db
from .scene_report import read_scenes
from .text import first_action_clause, rule_intent, split_clauses

CONNECTOR = 'LANE_SURFACE_UNSTRUCTURE'
DOPLAN_COLUMNS = ['annotation_id', 'clip_id', 'start_frame', 'end_frame', 'window_duration_sec',
                  'passenger_instruction', 'referential_label', 'is_blank', 'annotator_id']
DEFAULT_TEXTS = {
    'turn_right': 'Take a right.',
    'turn_left': 'Take a left.',
    'straight': 'Keep going straight in this lane.',
    'stop': 'Slow down and stop ahead.',
    'stop_obstacle': 'Slow down and stop behind the car ahead.',
    'proceed': 'Go straight.',
}
TIMELINE_COLUMNS = ['step', 'ts', 'x', 'y', 'heading_deg', 'speed_mps', 's_m', 'lane_id', 'lane_kind', 'stop_line_m',
                    'lead_id', 'lead_gap_m', 'lead_speed_mps', 'ped_id', 'ped_dist_m', 'ped_lat_m']


@dataclass(frozen=True)
class GuideConfig:
    standstill_mps: float = 1.0     # below this the ego is stopped (the lane module's stop_speed_mps)
    turn_window_s: float = 2.0      # look-ahead over which the heading change is measured
    turn_deg: float = 10.0          # heading change over the window that makes a turn
    stop_trigger_m: float = 35.0    # stop stage starts when the stop line is this close
    min_stage_s: float = 0.5        # runs this short or shorter are merged into the following one
    braking_frac: float = 0.99      # fallback without a stop line: last step at this fraction of the peak speed
    lead_lat_m: float = 1.8         # lateral corridor around the ego's own path for the lead vehicle
    lead_max_m: float = 80.0
    frame_s: float = 0.2            # doPlan frames


@dataclass(frozen=True)
class Stage:
    kind: str
    t_on: float      # scenario seconds, inclusive
    t_off: float     # exclusive (the next stage's t_on); the last stage ends at the last time stamp
    trigger: str


# ---------------------------------------------------------------- stages

def _runs(labels: np.ndarray) -> list[list]:
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append([str(labels[start]), start, i])
            start = i
    return runs


def _merge_short(runs: list[list], min_steps: int) -> list[list]:
    """A run of at most min_steps joins the following run (the last one joins its predecessor); runs of
    the same kind that become adjacent are coalesced."""
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i in range(len(runs) - 1):
            if runs[i][0] == runs[i + 1][0]:
                runs[i][2] = runs[i + 1][2]
                del runs[i + 1]
                changed = True
                break
        if changed:
            continue
        for i, (kind, a, b) in enumerate(runs):
            if b - a <= min_steps:
                if i + 1 < len(runs):
                    runs[i + 1][1] = a
                else:
                    runs[i - 1][2] = b
                del runs[i]
                changed = True
                break
    return runs


def segment_motion(ts, speed, heading, stop_line_m, cfg: GuideConfig = GuideConfig(), blocked_m=None) -> list[Stage]:
    """Cut a recorded drive into stages: stopped / turn_left / turn_right / straight / stop / stop_obstacle / proceed.
    `heading` in radians (wrapped is fine), `stop_line_m` the distance to the end of the current street lane
    when an intersection is ahead, NaN otherwise; `blocked_m` the gap to a stopped lead object, NaN otherwise
    (a stopped object within stop_trigger_m labels the step stop_obstacle, whatever the recorded ego did)."""
    ts = np.asarray(ts, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    stop_line_m = np.asarray(stop_line_m, dtype=np.float64)
    n = len(ts)
    dt = float(np.median(np.diff(ts))) if n > 1 else 0.1
    w = max(1, int(round(cfg.turn_window_s / dt)))
    psi = np.unwrap(np.asarray(heading, dtype=np.float64))
    dpsi = np.degrees(psi[np.minimum(np.arange(n) + w, n - 1)] - psi)
    moving = speed >= cfg.standstill_mps
    labels = np.where(~moving, 'stopped',
                      np.where(dpsi >= cfg.turn_deg, 'turn_left',
                               np.where(dpsi <= -cfg.turn_deg, 'turn_right', 'straight')))
    blocked = np.full(n, np.nan) if blocked_m is None else np.asarray(blocked_m, dtype=np.float64)
    labels = np.where(np.nan_to_num(blocked, nan=np.inf) <= cfg.stop_trigger_m, 'stop_obstacle', labels)
    runs = _merge_short(_runs(labels), max(1, int(round(cfg.min_stage_s / dt))))

    out: list[list] = []     # [kind, a, b, trigger]
    turn_trigger = f'heading change over the next {cfg.turn_window_s:g} s >= {cfg.turn_deg:g} deg'
    for i, (kind, a, b) in enumerate(runs):
        if kind == 'straight' and i + 1 < len(runs) and runs[i + 1][0] == 'stopped':
            j = _stop_onset(a, b, speed, stop_line_m, cfg)
            if j is not None:
                if j > a:
                    out.append(['straight', a, j, 'moving, no turn, no stop line within '
                                                   f'{cfg.stop_trigger_m:g} m'])
                if math.isnan(stop_line_m[j]):
                    trig = (f'no stop line known: speed falls below {cfg.braking_frac:.0%} of the approach peak '
                            f'({speed[j]:.1f} m/s); standstill at {ts[b]:.1f} s')
                else:
                    trig = (f'stop line within {cfg.stop_trigger_m:g} m ({stop_line_m[j]:.1f} m); '
                            f'standstill at {ts[b]:.1f} s')
                out.append(['stop', j, b, trig])
                continue
        if kind == 'straight' and len(out) >= 2 and out[-1][0] == 'stopped' and out[-2][0] == 'stop':
            out.append(['proceed', a, b, 'moving again after the stop'])
            continue
        trig = {'stopped': f'speed < {cfg.standstill_mps:g} m/s',
                'straight': f'moving, no turn, no stop line within {cfg.stop_trigger_m:g} m',
                'stop_obstacle': f'stopped object ahead within {cfg.stop_trigger_m:g} m '
                                 f'({np.nanmin(blocked[a:b]) if np.isfinite(blocked[a:b]).any() else float("nan"):.1f} m at the closest)'
                }.get(kind, turn_trigger)
        out.append([kind, a, b, trig])
    return [Stage(k, float(ts[a]), float(ts[b] if b < n else ts[-1]), trig) for k, a, b, trig in out]


def _stop_onset(a: int, b: int, speed: np.ndarray, stop_line_m: np.ndarray, cfg: GuideConfig) -> int | None:
    """First step of the stop stage inside the straight run [a, b) that precedes a standstill."""
    j = b
    while j > a and not math.isnan(stop_line_m[j - 1]) and stop_line_m[j - 1] <= cfg.stop_trigger_m:
        j -= 1
    if j < b:
        return j
    peak = float(speed[a:b].max()) if b > a else 0.0
    if peak <= 0:
        return None
    k = np.where(speed[a:b] >= cfg.braking_frac * peak)[0]
    return a + int(k[-1]) if len(k) else None


def guide_stages(stages: list[Stage]) -> list[Stage]:
    """Standstills carry no instruction of their own: a standstill at the start joins the following stage
    (the car waits at the stop sign for the turn), any other joins the preceding one (the stop)."""
    out: list[Stage] = []
    pending_on = None
    for s in stages:
        if s.kind == 'stopped':
            if not out:
                pending_on = s.t_on if pending_on is None else pending_on
            else:
                p = out[-1]
                out[-1] = Stage(p.kind, p.t_on, s.t_off, p.trigger)
            continue
        t_on = pending_on if pending_on is not None else s.t_on
        pending_on = None
        out.append(Stage(s.kind, t_on, s.t_off, s.trigger))
    return out


def instruction_at(stages: list[Stage], t: float, texts: dict[str, str]) -> tuple[str | None, str]:
    for s in stages:
        if s.t_on <= t < s.t_off:
            return s.kind, texts[s.kind]
    return None, ''


def blocked_distance(tl: pd.DataFrame, cfg: GuideConfig = GuideConfig()) -> np.ndarray:
    """Gap to the lead object when it is (nearly) stopped, NaN otherwise: the obstacle trigger of the stop stage."""
    gap = tl.lead_gap_m.to_numpy(dtype=np.float64)
    spd = tl.lead_speed_mps.to_numpy(dtype=np.float64)
    return np.where(np.nan_to_num(spd, nan=np.inf) < cfg.standstill_mps, gap, np.nan)


# ---------------------------------------------------------------- doPlan rows

def _frame(log_s: float, frame_s: float) -> int:
    return int(math.floor(log_s / frame_s + 1e-6))


def guide_rows(stages: list[Stage], clip_id: str, scenario_start_log_s: float, texts: dict[str, str],
               prefix: str, frame_s: float = 0.2) -> list[dict]:
    """One doPlan-schema row per stage. Windows are [start_frame, end_frame] inclusive downstream, so
    end_frame is one frame before the next stage's start."""
    rows = []
    for k, s in enumerate(stages, 1):
        start = _frame(scenario_start_log_s + s.t_on, frame_s)
        end = _frame(scenario_start_log_s + s.t_off, frame_s) - 1
        rows.append({'annotation_id': f'{prefix}_{k:02d}', 'clip_id': clip_id, 'start_frame': start, 'end_frame': end,
                     'window_duration_sec': (end - start) * frame_s, 'passenger_instruction': texts[s.kind],
                     'referential_label': 'Guide', 'is_blank': 'false', 'annotator_id': 'scene_guide'})
    return rows


def merge_release(release_csv: Path, rows: list[dict], clip_id: str, out_csv: Path) -> Path:
    """The release CSV with the clip's rows replaced by the guide rows; every other row is copied verbatim."""
    with open(release_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or DOPLAN_COLUMNS)
        kept = [r for r in reader if r.get('clip_id') != clip_id]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        w.writeheader()
        w.writerows(kept)
        w.writerows({c: r.get(c, '') for c in header} for r in rows)
    return out_csv


def write_guide_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=DOPLAN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def read_texts(path: Path | None) -> dict[str, str]:
    texts = dict(DEFAULT_TEXTS)
    if path is not None:
        with open(path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['stage'] not in DEFAULT_TEXTS:
                    raise ValueError(f'{path}: unknown stage {r["stage"]!r}; known: {sorted(DEFAULT_TEXTS)}')
                texts[r['stage']] = r['instruction'].strip()
    return texts


# ---------------------------------------------------------------- timeline

def _path_distance(path_xy: np.ndarray, path_s: np.ndarray, path_psi: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(arc length ahead along the ego's own future path, lateral offset) of point q; beyond the path's end the
    last heading extrapolates."""
    d = np.linalg.norm(path_xy - q, axis=1)
    j = int(d.argmin())
    dx, dy = q - path_xy[j]
    psi = path_psi[j]
    lon = math.cos(psi) * dx + math.sin(psi) * dy
    lat = -math.sin(psi) * dx + math.cos(psi) * dy
    return float(path_s[j] - path_s[0] + lon), float(lat)


def timeline(scenario: dict, graph: LaneGraph, cfg: GuideConfig = GuideConfig(), lane_cfg: Config = Config()) -> pd.DataFrame:
    """What is in front of the ego at every step: its lane and the distance to the lane end when an
    intersection is ahead, the lead vehicle along its own path, the nearest pedestrian."""
    md = scenario['metadata']
    ts = np.asarray(md['ts'], dtype=np.float64)
    tracks = scenario['tracks']
    ego = tracks[md.get('sdc_id', 'ego')]['state']
    P = np.asarray(ego['position'], dtype=np.float64)[:, :2]
    H = np.asarray(ego['heading'], dtype=np.float64)
    speed = np.linalg.norm(np.asarray(ego['velocity'], dtype=np.float64)[:, :2], axis=1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    mf = scenario['map_features']
    others = [(tid, t) for tid, t in tracks.items() if tid != md.get('sdc_id', 'ego')]
    rows = []
    for k in range(len(ts)):
        pose = graph.assign(P[k], heading=H[k], cfg=lane_cfg)
        lane_id, lane_kind, stop_line = None, None, float('nan')
        if pose is not None:
            lane_id = pose.lane_id
            feat = mf[lane_id]
            lane_kind = 'connector' if feat['type'] == CONNECTOR else 'street'
            exits = list(feat.get('exit_lanes', []))
            if lane_kind == 'street' and any(mf.get(e, {}).get('type') == CONNECTOR for e in exits):
                stop_line = float(graph.lanes[lane_id].s[-1] - pose.s)
        lead, ped = None, None
        path_xy, path_s, path_psi = P[k:], s[k:], H[k:]
        for tid, t in others:
            st = t['state']
            if not bool(st['valid'][k]):
                continue
            q = np.asarray(st['position'][k], dtype=np.float64)[:2]
            if t['type'] == 'VEHICLE':
                lon, lat = _path_distance(path_xy, path_s, path_psi, q)
                if 0.0 < lon <= cfg.lead_max_m and abs(lat) <= cfg.lead_lat_m and (lead is None or lon < lead[1]):
                    lead = (tid, lon, float(np.linalg.norm(np.asarray(st['velocity'][k], dtype=np.float64)[:2])))
            elif t['type'] == 'PEDESTRIAN':
                dist = float(np.linalg.norm(q - P[k]))
                if ped is None or dist < ped[1]:
                    dx, dy = q - P[k]
                    ped = (tid, dist, float(-math.sin(H[k]) * dx + math.cos(H[k]) * dy))
        rows.append({'step': k, 'ts': float(ts[k]), 'x': float(P[k, 0]), 'y': float(P[k, 1]),
                     'heading_deg': float(np.degrees(H[k])), 'speed_mps': float(speed[k]), 's_m': float(s[k]),
                     'lane_id': lane_id, 'lane_kind': lane_kind, 'stop_line_m': stop_line,
                     'lead_id': lead[0] if lead else None, 'lead_gap_m': lead[1] if lead else float('nan'),
                     'lead_speed_mps': lead[2] if lead else float('nan'),
                     'ped_id': ped[0] if ped else None, 'ped_dist_m': ped[1] if ped else float('nan'),
                     'ped_lat_m': ped[2] if ped else float('nan')})
    return pd.DataFrame(rows, columns=TIMELINE_COLUMNS)


# ---------------------------------------------------------------- reports

def _intent_of(text: str) -> str:
    return rule_intent(first_action_clause(split_clauses(text)))


def guide_markdown(scene_name: str, clip_id: str, tl: pd.DataFrame, raw: list[Stage], stages: list[Stage],
                   texts: dict[str, str], rows: list[dict], scene_offset_s: float, cfg: GuideConfig,
                   every_s: float = 0.5) -> str:
    """Stage table with triggers, the doPlan rows, and the per-time-step guide (scene seconds, every 0.5 s)."""
    def fmt(v, nd=1):
        return '-' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{nd}f}'

    lines = [f'# {scene_name}: time-stepped guide', '',
             f'- clip: `{clip_id}`; scenario time 0 is {scene_offset_s:.1f} s before the scene start; '
             f'times below are seconds from the scene start',
             f'- rules: standstill < {cfg.standstill_mps:g} m/s; turn = heading change >= {cfg.turn_deg:g} deg over the next '
             f'{cfg.turn_window_s:g} s; stop stage from a stop line within {cfg.stop_trigger_m:g} m until the standstill; '
             f'stop_obstacle while a stopped object is within {cfg.stop_trigger_m:g} m ahead; '
             f'runs of {cfg.min_stage_s:g} s or less merge into the next', '',
             '## Stages of the recorded drive', '',
             '| stage | from (s) | to (s) | trigger |', '|---|---|---|---|']
    lines += [f'| {s.kind} | {s.t_on - scene_offset_s:.1f} | {s.t_off - scene_offset_s:.1f} | {s.trigger} |' for s in raw]
    lines += ['', '## Guide windows (doPlan schema, frames at 5 per second from the log start)', '',
              '| annotation | stage | from (s) | to (s) | frames | instruction | rule intent |', '|---|---|---|---|---|---|---|']
    for s, r in zip(stages, rows):
        lines.append(f'| {r["annotation_id"]} | {s.kind} | {s.t_on - scene_offset_s:.1f} | {s.t_off - scene_offset_s:.1f} | '
                     f'{r["start_frame"]} to {r["end_frame"]} | {r["passenger_instruction"]} | '
                     f'{_intent_of(r["passenger_instruction"])} |')
    lines += ['', '## Guide per time step', '',
              '| t (s) | speed (m/s) | lane | stop line (m) | lead gap (m) / speed (m/s) | nearest pedestrian (m, side) | stage | instruction |',
              '|---|---|---|---|---|---|---|---|']
    t_scene = tl.ts.to_numpy() - scene_offset_s
    for t in np.arange(math.ceil(t_scene[0] / every_s) * every_s, t_scene[-1] + 1e-9, every_s):
        i = int(np.argmin(np.abs(t_scene - t)))
        r = tl.iloc[i]
        kind, text = instruction_at(stages, float(r.ts), texts)
        lead = '-' if r.lead_id is None or (isinstance(r.lead_id, float) and math.isnan(r.lead_id)) \
            else f'{r.lead_gap_m:.0f} / {r.lead_speed_mps:.1f}'
        if r.ped_id is None or (isinstance(r.ped_id, float) and math.isnan(r.ped_id)):
            ped = '-'
        else:
            ped = f'{r.ped_dist_m:.1f}, {"left" if r.ped_lat_m > 0 else "right"}'
        lines.append(f'| {t:.1f} | {r.speed_mps:.1f} | {r.lane_kind or "-"} | {fmt(r.stop_line_m, 0)} | {lead} | {ped} | '
                     f'{kind or "-"} | {text or "(none)"} |')
    return '\n'.join(lines) + '\n'


def compare_runs(scene_csvs: dict[str, Path]) -> pd.DataFrame:
    """Per moment: the MTR top-1 ADE and, per run, the mean fused top-1 ADE over the instructions active at
    that moment, the number of rows and how many of them changed the top-1."""
    frames = {name: pd.read_csv(p) for name, p in scene_csvs.items()}
    moments = sorted(set().union(*(set(df.t_rel_s.round(3)) for df in frames.values())))
    table = pd.DataFrame({'t_rel_s': moments})
    mtr = pd.concat([df[['t_rel_s', 'ade_old']] for df in frames.values()])
    mtr['t_rel_s'] = mtr.t_rel_s.round(3)
    table['mtr'] = table.t_rel_s.map(mtr.groupby('t_rel_s').ade_old.mean())
    for name, df in frames.items():
        g = df.assign(t_rel_s=df.t_rel_s.round(3), changed=(df.new_top1 != df.old_top1).astype(int)).groupby('t_rel_s')
        table[name] = table.t_rel_s.map(g.ade_new.mean())
        table[f'{name}_n'] = table.t_rel_s.map(g.size()).fillna(0).astype(int)
        table[f'{name}_changed'] = table.t_rel_s.map(g.changed.sum()).fillna(0).astype(int)
    return table


def compare_markdown(table: pd.DataFrame, names: list[str]) -> str:
    lines = ['# Per-moment top-1 ADE: MTR, doPlan windows, time-stepped guide', '',
             'Fused ADE is the mean over the instructions active at the moment; where a run has no active '
             'instruction the system keeps MTR\'s order (the "as output" row uses the MTR value there).', '',
             '| t (s) | MTR top-1 | ' + ' | '.join(f'{n} (rows, changed)' for n in names) + ' |',
             '|---|---|' + '---|' * len(names)]
    for r in table.itertuples(index=False):
        cells = []
        for n in names:
            v = getattr(r, n) if n.isidentifier() else r[table.columns.get_loc(n)]
            cells.append('-' if pd.isna(v) else f'{v:.2f} ({r[table.columns.get_loc(n + "_n")]}, {r[table.columns.get_loc(n + "_changed")]})')
        lines.append(f'| {r.t_rel_s:.1f} | {r.mtr:.2f} | ' + ' | '.join(cells) + ' |')
    lines += ['', '| mean over moments | MTR top-1 | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
    out = [f'{table.mtr.mean():.3f}'] + [f'{table[n].fillna(table.mtr).mean():.3f}' for n in names]
    lines.append('| as output (MTR where no instruction) | ' + ' | '.join(out) + ' |')
    act = [f'{table.mtr.mean():.3f}'] + [f'{table[n].mean():.3f}' for n in names]
    lines.append('| over moments with an active instruction | ' + ' | '.join(act) + ' |')
    ch = ['-'] + [f'{int(table[n + "_changed"].gt(0).sum())} of {int(table[n + "_n"].gt(0).sum())}' for n in names]
    lines.append('| moments where the top-1 changed | ' + ' | '.join(ch) + ' |')
    return '\n'.join(lines) + '\n'


def plot_guide(tl: pd.DataFrame, stages: list[Stage], texts: dict[str, str], table: pd.DataFrame | None,
               names: list[str], scene_offset_s: float, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, grid = '#0b0b0b', '#e6e5e1'
    series = ['#2a78d6', '#eb6834', '#1baf7a']          # fixed categorical order (validated reference palette): MTR, doPlan windows, guide
    band = {'turn_right': '#f3e6c8', 'turn_left': '#f3e6c8', 'straight': '#e6eef7', 'stop': '#f6dcd6',
            'stop_obstacle': '#f0c9c0', 'proceed': '#e2f0dc'}
    t = tl.ts.to_numpy() - scene_offset_s
    fig, axes = plt.subplots(3 if table is not None else 2, 1, figsize=(11, 8.5), sharex=True,
                             gridspec_kw={'height_ratios': [1.1, 1, 1.2][:3 if table is not None else 2]})
    for ax in axes:
        for s in stages:
            ax.axvspan(s.t_on - scene_offset_s, s.t_off - scene_offset_s, color=band.get(s.kind, '#eeeeee'), lw=0, zorder=0)
        ax.grid(True, color=grid, lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink)
    ax = axes[0]
    ax.plot(t, tl.speed_mps, color=ink, lw=2)
    ax.set_ylabel('ego speed (m/s)', color=ink)
    ymax = float(np.nanmax(tl.speed_mps)) * 1.45 + 0.5
    ax.set_ylim(0, ymax)
    import textwrap
    span = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    for s in stages:
        width = max(10, int(34 * (s.t_off - s.t_on) / span))      # characters per line scale with the band's width
        label = s.kind + '\n' + '\n'.join(textwrap.wrap(f'"{texts[s.kind]}"', width))
        ax.text((s.t_on + s.t_off) / 2 - scene_offset_s, ymax * 0.97, label, ha='center', va='top', fontsize=7.5, color=ink)
    ax = axes[1]
    ax.plot(t, tl.stop_line_m, color=series[1], lw=2, label='stop line ahead')
    ax.plot(t, tl.lead_gap_m, color=series[0], lw=2, label='lead vehicle gap')
    ax.plot(t, tl.ped_dist_m, color=series[2], lw=2, label='nearest pedestrian')
    ax.set_ylabel('distance (m)', color=ink)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    if table is not None:
        ax = axes[2]
        ax.plot(table.t_rel_s, table.mtr, color=series[0], lw=2, marker='o', ms=4, label='MTR top-1')
        for n, c in zip(names, series[1:]):
            ax.plot(table.t_rel_s, table[n].fillna(table.mtr), color=c, lw=2, marker='o', ms=4, label=n)
        ax.set_ylabel('top-1 ADE (m)', color=ink)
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

def _scenario_for_scene(summary: dict, frames, scene) -> tuple[str, float]:
    """(scenario id on the scene's log whose first prediction lands nearest the scene start, its start in
    seconds after the log start)."""
    t0 = log_start_us(frames)
    best = None
    for sid, meta in summary.items():
        if meta.get('log_name') != scene.clip_id:
            continue
        k0 = scenario_start_frame(meta, frames)
        start_s = (int(frames.ts[k0]) - t0) / 1e6
        gap = abs((scene.start_us - t0) / 1e6 - start_s)
        if best is None or gap < best[2]:
            best = (sid, start_s, gap)
    if best is None:
        raise SystemExit(f'{scene.name}: no scenario of log {scene.clip_id} in the database')
    return best[0], best[1]


def build(a) -> dict:
    cfg = GuideConfig()
    scene = {s.name: s for s in read_scenes(a.scenes)}[a.scene]
    summary = load_summary(a.scenarionet)
    frames = load_lidar_frames(find_db(a.nuplan, scene.clip_id))
    sid, scenario_start_log_s = _scenario_for_scene(summary, frames, scene)
    scene_offset_s = (scene.start_us - log_start_us(frames)) / 1e6 - scenario_start_log_s
    sd = load_scenario(a.scenarionet, sid)
    graph = LaneGraph.from_map_features(sd['map_features'])
    tl = timeline(sd, graph, cfg)
    raw = segment_motion(tl.ts, tl.speed_mps, np.radians(tl.heading_deg), tl.stop_line_m, cfg,
                         blocked_m=blocked_distance(tl, cfg))
    stages = guide_stages(raw)
    texts = read_texts(a.texts)
    rows = guide_rows(stages, scene.clip_id, scenario_start_log_s, texts, a.prefix or f'guide_{scene.name}', cfg.frame_s)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tl.to_csv(out / f'{scene.name}_timeline.csv', index=False)
    write_guide_csv(rows, out / f'{scene.name}_guide.csv')
    (out / f'{scene.name}_guide.json').write_text(json.dumps({
        'scene': scene.name, 'clip_id': scene.clip_id, 'scenario_id': sid, 'scenario_start_log_s': scenario_start_log_s,
        'scene_offset_s': scene_offset_s, 'config': asdict(cfg), 'texts': texts,
        'raw_stages': [asdict(s) for s in raw], 'stages': [asdict(s) for s in stages], 'rows': rows}, indent=1),
        encoding='utf-8')
    md = guide_markdown(scene.name, scene.clip_id, tl, raw, stages, texts, rows, scene_offset_s, cfg)
    (out / f'{scene.name}_guide.md').write_text(md, encoding='utf-8')
    plot_guide(tl, stages, texts, None, [], scene_offset_s, out / f'{scene.name}_guide.png',
               f'{scene.name}: what the ego sees and the time-stepped guide')
    if a.merged_csv:
        merge_release(a.csv, rows, scene.clip_id, a.merged_csv)
    print(md)
    return {'scenario_id': sid, 'stages': stages, 'rows': rows}


def compare(a) -> Path:
    runs = dict(spec.split('=', 1) for spec in a.run)
    names = list(runs)
    table = compare_runs({n: Path(p) for n, p in runs.items()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'compare.csv', index=False)
    md = compare_markdown(table, names)
    (out / 'compare.md').write_text(md, encoding='utf-8')
    if a.guide:
        g = json.loads(Path(a.guide).read_text(encoding='utf-8'))
        tl = pd.read_csv(Path(a.guide).with_name(f'{g["scene"]}_timeline.csv'))
        stages = [Stage(**s) for s in g['stages']]
        plot_guide(tl, stages, g['texts'], table, names, g['scene_offset_s'], out / f'{g["scene"]}_guide_compare.png',
                   f'{g["scene"]}: time-stepped guide and per-moment top-1 ADE')
    print(md)
    return out / 'compare.md'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='timeline, stages, guide rows and merged CSV for one scene')
    b.add_argument('--scenarionet', type=Path, required=True)
    b.add_argument('--nuplan', type=Path, required=True)
    b.add_argument('--csv', type=Path, required=True, help='doPlan release_annotationsV1.csv')
    b.add_argument('--scenes', type=Path, required=True, help='CSV with columns scene, clip_id, start_us')
    b.add_argument('--scene', required=True, help='scene name in --scenes')
    b.add_argument('--texts', type=Path, default=None, help='CSV with columns stage, instruction (overrides the defaults)')
    b.add_argument('--out', type=Path, required=True, help='directory for <scene>_timeline.csv, _guide.csv/.json/.md/.png')
    b.add_argument('--merged-csv', type=Path, default=None, help='release CSV with the clip rows replaced by the guide')
    b.add_argument('--prefix', default=None, help='annotation id prefix (default guide_<scene>)')
    b.set_defaults(fn=build)
    c = sub.add_parser('compare', help='per-moment table and figure across runs')
    c.add_argument('--run', action='append', required=True, help='"name=path/to/<scene>.csv" of a scene_report run; repeatable')
    c.add_argument('--guide', type=Path, default=None, help='<scene>_guide.json from build (adds the figure)')
    c.add_argument('--out', type=Path, required=True)
    c.set_defaults(fn=compare)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    main()
