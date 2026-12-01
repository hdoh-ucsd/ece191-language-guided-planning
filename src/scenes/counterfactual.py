"""Same scene, different instructions (spec 2026-12-01, experiment 2).

Each instruction becomes a one-stage guide that is active over the whole scene. In the closed loop the ego
executes the mode the instruction picks every 0.5 s and MTR re-predicts from that history (needs Docker and
the GPU); the open-loop fallback re-ranks the scene's recorded-history predictions with the same rule.

    ./l-mtr counterfactual guides    --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/counterfactual_scene7
    ./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes --arm loop \
        --guide outputs/counterfactual_scene7/guides/<name>.json --out outputs/counterfactual_scene7/<name>
    ./l-mtr counterfactual open-loop --scenarionet data/scenarionet/nuplan_scenes \
        --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/counterfactual_scene7
    ./l-mtr counterfactual summary   --out outputs/counterfactual_scene7 [--scenarionet ... --guide ...]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import Config

INSTRUCTIONS = {
    'straight': 'Keep going straight in this lane.',
    'lane_left': 'Change to the left lane.',
    'stop': 'Slow down and stop.',
    'turn_left': 'Take a left.',
    'lane_left_messy': 'yo get over to the left lane real quick',
}


def one_stage_guide(base: dict, text: str) -> dict:
    """The base guide's identity (scene, scenario) with one stage over the whole scene saying `text`."""
    g = {k: v for k, v in base.items() if k not in ('stages', 'texts', 'raw_stages', 'rows')}
    g['stages'] = [{'kind': 'cf', 't_on': -100.0, 't_off': 100.0, 'trigger': 'counterfactual'}]
    g['texts'] = {'cf': text}
    return g


def write_guides(base_guide: Path, out: Path) -> list[Path]:
    base = json.loads(Path(base_guide).read_text(encoding='utf-8'))
    d = Path(out) / 'guides'
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in INSTRUCTIONS.items():
        p = d / f'{name}.json'
        p.write_text(json.dumps(one_stage_guide(base, text), indent=1), encoding='utf-8')
        paths.append(p)
    return paths


def _truthy(v) -> bool:
    return str(v).strip().lower() in ('true', '1', '1.0')


def _matches(label, stop, intent: str) -> bool:
    return _truthy(stop) if intent == 'stop' else label == intent


def follow_rate(steps: pd.DataFrame) -> dict:
    """Over decisions where the instruction was applied (gate open): how often the chosen mode does the
    instructed action (`stop`: the mode stops), how often MTR's own top-1 already did, and how often any of
    the modes did (`offered`: the most that choosing among MTR's modes can reach)."""
    d = steps[steps.applied.map(_truthy)]
    followed = offered = top1 = 0
    for _, r in d.iterrows():
        followed += _matches(r['chosen_label'], r['chosen_stop'], r['intent'])
        top1 += _matches(r['mtr_top1_label'], r['mtr_top1_stop'], r['intent'])
        offered += any(_matches(r.get(f'label_{m}'), r.get(f'stop_{m}'), r['intent']) for m in range(int(r['n_modes'])))
    return {'decisions': int(len(d)), 'followed': int(followed), 'offered': int(offered), 'mtr_top1_followed': int(top1)}


def open_loop(scenarionet: Path, base_guide: Path, out: Path, step_from: int = 20, step_to: int = 140) -> Path:
    """Fallback without the GPU: each instruction re-ranks the predictions MTR made from the recorded history."""
    from rerank.fusion import load_prediction
    from scenario.lanes import LaneGraph, load_scenario
    from sim.closed_loop import decide
    cfg = Config()
    base = json.loads(Path(base_guide).read_text(encoding='utf-8'))
    sid = base['scenario_id']
    sd = load_scenario(Path(scenarionet), sid)
    graph = LaneGraph.from_map_features(sd.get('map_features', {}))
    ts = np.asarray(sd['metadata']['ts'], dtype=np.float64)
    pt = Path(scenarionet) / 'output_MTR'
    for name, text in INSTRUCTIONS.items():
        rows = []
        for step in range(step_from, step_to + 1, 5):
            f = pt / f'{sid}___ego___{step}___.pt'
            if not f.exists():
                continue
            row = decide(load_prediction(f), graph, text, None, step, cfg)
            row.update({'step': step, 't_rel_s': float(ts[step] - ts[step_from])})
            rows.append(row)
        d = Path(out) / 'open_loop' / name
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(d / 'steps.csv', index=False)
    return Path(out) / 'open_loop'


def summarize(out: Path) -> pd.DataFrame:
    """counterfactual.csv and .md: one row per (loop, instruction)."""
    out = Path(out)
    rows = []
    for mode, sub in (('closed_loop', '{name}/loop'), ('open_loop', 'open_loop/{name}')):
        for name, text in INSTRUCTIONS.items():
            f = out / sub.format(name=name) / 'steps.csv'
            if not f.exists():
                continue
            st = pd.read_csv(f)
            action = st.intent.dropna().iloc[0] if st.intent.notna().any() else None
            r = {'loop': mode, 'name': name, 'instruction': text, 'action': action, **follow_rate(st)}
            ego = f.parent / 'ego.csv'
            if ego.exists():
                e = pd.read_csv(ego)
                r['final_speed_mps'] = float(e.speed_mps.iloc[-1])
                r['collision'] = bool(st.collision.map(_truthy).any()) if 'collision' in st else False
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'counterfactual.csv', index=False)
    lines = ['# Same scene, different instructions', '',
             'decisions = MTR predictions where the instruction was applied (gate open); followed = the chosen mode does '
             'the instructed action; MTR top-1 = MTR alone already did; offered = at least one of the 5 modes did.', '',
             '| loop | instruction | action | decisions | followed | MTR top-1 | offered | final speed (m/s) | collision |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in df.to_dict('records'):
        lines.append(f'| {r["loop"]} | {r["instruction"]} | {r["action"]} | {r["decisions"]} | {r["followed"]} | '
                     f'{r["mtr_top1_followed"]} | {r["offered"]} | {r.get("final_speed_mps", float("nan")):.1f} | '
                     f'{r.get("collision", "-")} |')
    (out / 'counterfactual.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return df


def plot_paths(out: Path, scenarionet: Path, base_guide: Path) -> Path | None:
    """Top-down: the recorded drive and each closed-loop instruction's executed path."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scenario.lanes import draw_map, load_scenario
    out = Path(out)
    runs = {n: out / n / 'loop' / 'ego.csv' for n in INSTRUCTIONS if (out / n / 'loop' / 'ego.csv').exists()}
    if not runs:
        return None
    base = json.loads(Path(base_guide).read_text(encoding='utf-8'))
    sd = load_scenario(Path(scenarionet), base['scenario_id'])
    egos = {n: pd.read_csv(p) for n, p in runs.items()}
    rec = next(iter(egos.values()))
    xs = np.concatenate([e.x.to_numpy() for e in egos.values()])
    ys = np.concatenate([e.y.to_numpy() for e in egos.values()])
    shift = np.zeros(2)
    st = sd['tracks'][sd['metadata'].get('sdc_id', 'ego')]['state']
    origin = np.asarray(st['position'], dtype=np.float64)[0, :2]
    shift = origin                      # ego.csv is relative to the first recorded ego position
    pad = 15.0
    xlim, ylim = (xs.min() - pad, xs.max() + pad), (ys.min() - pad, ys.max() + pad)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    draw_map(ax, sd.get('map_features', {}), shift, xlim, ylim)
    recorded = rec[rec.source == 'recorded'] if 'source' in rec else rec
    ax.plot(recorded.x, recorded.y, color='0.55', lw=5, alpha=0.5, label='recorded driver (history)')
    colours = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']
    for (n, e), c in zip(egos.items(), colours):
        ex = e[e.source != 'recorded'] if 'source' in e else e
        ax.plot(ex.x, ex.y, color=c, lw=2.2, label=f'"{INSTRUCTIONS[n]}"')
        ax.plot(ex.x.iloc[-1:], ex.y.iloc[-1:], 'o', color=c)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.legend(loc='best', fontsize=8)
    ax.set_title('Scene 7, closed loop: same start, different instructions')
    fig.tight_layout()
    p = out / 'paths.png'
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p
