"""Video of one closed-loop arm (closed-loop spec section 6): the environment replayed, the ego at its executed
pose with its trail, at the latest decision the MTR modes (MTR top-1 blue, the chosen mode crimson), the active
instruction with intent and gate, the MTR and fused scores, ego speed and stop mass so far, the guide's stages.

    ./l-mtr closed-loop video --scenarionet data/scenarionet/nuplan_scenes_edit --run outputs/closed_loop_scene7 \
        --arm guard --guide outputs/doplan_scenes_edit/scene7_guide.json --out outputs/videos/scene7_closed_loop_guard.mp4
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.config import Config
from rerank.fusion import load_prediction
from scenes.guide import Stage
from sim.toysim import _corners

AGENT_COLOUR = {'VEHICLE': '0.55', 'PEDESTRIAN': 'tab:orange', 'TRAFFIC_CONE': 'gold', 'TRAFFIC_BARRIER': 'tab:brown'}
STAGE_COLOUR = {'turn_right': '#8fd19e', 'turn_left': '#9ecae1', 'straight': '#d9d9d9', 'stop': '#fcae91',
                'stop_obstacle': '#dadaeb', 'proceed': '#e5e5b0'}
C_MTR, C_CHOSEN, C_OBS, C_EGO = 'tab:blue', 'crimson', 'red', 'k'


def _writer(out: Path, fps: int):
    from matplotlib.animation import FFMpegWriter, PillowWriter
    return PillowWriter(fps=fps) if out.suffix.lower() == '.gif' else FFMpegWriter(fps=fps, bitrate=3000)


def render(scenario: dict, steps: pd.DataFrame, ego: pd.DataFrame, pt_dir: Path, stages: list[Stage], texts: dict[str, str],
           out: Path, title: str, *, t_offset_s: float, obstacle_ids=(), fps: int = 10, stride: int = 1,
           cfg: Config = Config(), dpi: int = 100) -> Path:
    """One frame per `stride` scenario steps from 0 to the ego table's last step. `.mp4` through ffmpeg, `.gif`
    through Pillow. Times shown are seconds from the scene start (scenario time minus `t_offset_s`)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon, Rectangle

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = scenario['metadata']
    sdc = md.get('sdc_id', 'ego')
    ts = np.asarray(md['ts'], dtype=np.float64)
    tracks = scenario['tracks']
    ego_st = tracks[sdc]['state']
    rec_xy = np.asarray(ego_st['position'], dtype=np.float64)[:, :2]
    L = float(np.asarray(ego_st['length']).reshape(-1)[0])
    W = float(np.asarray(ego_st['width']).reshape(-1)[0])
    steps = steps.sort_values('step').reset_index(drop=True)
    ego = ego.sort_values('step').reset_index(drop=True)
    preds = {}
    for r in steps.itertuples(index=False):
        p = pt_dir / str(r.pred_file)
        if p.exists():
            preds[int(r.step)] = load_prediction(p)
    all_x = np.concatenate([rec_xy[:, 0], ego.x.to_numpy()])
    all_y = np.concatenate([rec_xy[:, 1], ego.y.to_numpy()])
    xlim = (all_x.min() - 20, all_x.max() + 30)
    ylim = (all_y.min() - 28, all_y.max() + 28)
    collision_step = int(steps.collision_step.dropna().iloc[0]) if steps.collision.any() else None
    n_modes = int(steps.n_modes.iloc[0]) if len(steps) else 0

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.3, 1], height_ratios=[5, 2.2, 0.9], hspace=0.45, wspace=0.12)
    ax = fig.add_subplot(gs[0:2, 0])
    axb = fig.add_subplot(gs[0, 1])
    axp = fig.add_subplot(gs[1, 1])
    axt = fig.add_subplot(gs[2, :])
    from scenario.lanes import draw_map
    draw_map(ax, scenario.get('map_features', {}), np.zeros(2), xlim, ylim)
    ax.plot(rec_xy[:, 0], rec_xy[:, 1], color='0.75', lw=1, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.grid(alpha=.15)
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    ax.legend(handles=[Line2D([], [], color=C_EGO, lw=6, label='ego (executed pose)'),
                       Line2D([], [], color='0.55', lw=6, label='vehicle'),
                       Line2D([], [], color='tab:orange', lw=6, label='pedestrian'),
                       Line2D([], [], color=C_OBS, lw=6, label='added obstacle'),
                       Line2D([], [], color='0.6', lw=1, label='recorded drive (not followed)'),
                       Line2D([], [], color=C_CHOSEN, lw=2, label='executed path'),
                       Line2D([], [], color=C_MTR, lw=3, label='MTR top-1 (no language)'),
                       Line2D([], [], color=C_CHOSEN, lw=3, ls='--', label='chosen mode (language guide)'),
                       Line2D([], [], color=C_MTR, lw=1, alpha=.4, label='other MTR modes')], fontsize=8, loc='lower right')
    t_end = max(s.t_off for s in stages) - t_offset_s if stages else ts[-1] - t_offset_s
    for s in stages:
        a, b = s.t_on - t_offset_s, s.t_off - t_offset_s
        axt.add_patch(Rectangle((a, 0), b - a, 1, color=STAGE_COLOUR.get(s.kind, '0.9')))
        axt.text((a + b) / 2, 0.5, f'{s.kind}\n"{texts.get(s.kind, "")}"', ha='center', va='center', fontsize=7.5)
    for r in steps.itertuples(index=False):
        if r.changed:
            axt.plot([r.t_rel_s, r.t_rel_s], [0, 0.18], color=C_CHOSEN, lw=2)
    if collision_step is not None:
        axt.plot(ts[collision_step] - t_offset_s, 0.5, 'x', color=C_OBS, ms=14, mew=3)
    axt.set_xlim(min(0.0, ts[0] - t_offset_s), t_end)
    axt.set_ylim(0, 1)
    axt.set_yticks([])
    axt.set_xlabel('scene time (s): guide stages; red ticks = decisions where the language changed the mode', fontsize=9)
    cursor = axt.axvline(ts[0] - t_offset_s, color='k', lw=2)
    dyn = []

    def frame(k: int):
        nonlocal dyn
        for a in dyn:
            a.remove()
        dyn = []
        t_video = ts[k] - t_offset_s
        for tid, tr in tracks.items():
            if str(tid) == str(sdc):
                continue
            st = tr['state']
            if not st['valid'][k] > 0:
                continue
            c = np.asarray(st['position'])[k, :2]
            h = float(np.asarray(st['heading']).reshape(-1)[k])
            ln, wd = float(np.asarray(st['length']).reshape(-1)[k]), float(np.asarray(st['width']).reshape(-1)[k])
            col = C_OBS if str(tid) in obstacle_ids else AGENT_COLOUR.get(tr['type'], '0.3')
            poly = Polygon(_corners(c, h, ln, wd)[0], closed=True, color=col, alpha=0.95 if col == C_OBS else 0.7, zorder=6)
            ax.add_patch(poly)
            dyn.append(poly)
        e = ego.iloc[min(k, len(ego) - 1)]
        poly = Polygon(_corners((e.x, e.y), float(e.heading), L, W)[0], closed=True, color=C_EGO, alpha=0.95, zorder=7)
        ax.add_patch(poly)
        dyn.append(poly)
        tick, = ax.plot([e.x, e.x + 4 * np.cos(e.heading)], [e.y, e.y + 4 * np.sin(e.heading)], color=C_EGO, lw=1.5, zorder=8)
        dyn.append(tick)
        trail = ego[(ego.source == 'executed') & (ego.step <= k)]
        if len(trail):
            ln_, = ax.plot(trail.x, trail.y, color=C_CHOSEN, lw=2, zorder=5)
            dyn.append(ln_)
        rows = steps[steps.step <= k]
        axb.clear()
        axp.clear()
        head = f'{title}\nt = {t_video:+.1f} s'
        if len(rows):
            r = rows.iloc[-1]
            o, c_ = int(r.mtr_top1), int(r.chosen)
            p = preds.get(int(r.step))
            if p is not None:
                trajs = np.asarray(p['pred_trajs'])[:, :, :2]
                for m in range(len(trajs)):
                    if m in (o, c_):
                        continue
                    l_, = ax.plot(trajs[m, :, 0], trajs[m, :, 1], color=C_MTR, lw=1, alpha=.4, zorder=4)
                    dyn.append(l_)
                l_, = ax.plot(trajs[o, :, 0], trajs[o, :, 1], color=C_MTR, lw=3.5, zorder=5)
                dyn.append(l_)
                l_, = ax.plot(trajs[c_, :, 0], trajs[c_, :, 1], color=C_CHOSEN, lw=2.5, ls='--', zorder=6)
                dyn.append(l_)
            mtr = np.array([r[f's_mtr_{m}'] for m in range(n_modes)])
            fused = np.array([r[f's_fused_{m}'] for m in range(n_modes)])
            labels = []
            for m in range(n_modes):
                lab = r[f'label_{m}']
                lab = str(lab) if isinstance(lab, str) else '?'
                labels.append(lab + ('+stop' if bool(r[f'stop_{m}']) else ''))
            instr = r.instruction if isinstance(r.instruction, str) and r.instruction else '(no instruction active)'
            gate = 'open' if bool(r.gated) else 'closed'
            change = (f'MTR top-1 {o} kept ({labels[o]})' if c_ == o
                      else f'CHANGED: MTR top-1 {o} ({labels[o]}) -> mode {c_} ({labels[c_]})')
            gap = f', gap {r.gap_m:.1f} m' if np.isfinite(r.gap_m) else ''
            head += (f'   "{instr}"\nintent {r.intent or "-"}, gate {gate}; {change}; MTR stop mass {r.stop_mass:.2f}; '
                     f'ego {r.ego_speed_mps:.1f} m/s{gap}')
            if collision_step is not None and k >= collision_step:
                head += '   COLLISION'
            x = np.arange(n_modes)
            axb.bar(x - 0.2, mtr, 0.4, color=C_MTR, label='MTR score (normalised)')
            axb.bar(x + 0.2, fused, 0.4, color=C_CHOSEN, label='fused score')
            axb.plot(o - 0.2, mtr[o] + 0.04, marker='v', color=C_MTR, ms=9)
            axb.plot(c_ + 0.2, fused[c_] + 0.04, marker='*', color=C_CHOSEN, ms=12)
            axb.set_xticks(x)
            axb.set_xticklabels([f'mode {m}\n{labels[m]}' for m in range(n_modes)], fontsize=8)
            axb.set_ylim(0, 1.05)
            axb.set_title(f'the MTR modes at the last decision (t = {r.t_rel_s:+.1f} s): score before and after the language term',
                          fontsize=9)
            axb.legend(fontsize=8)
        else:
            axb.set_title('no decision yet: the 2 s of history MTR needs', fontsize=9)
        ax.set_title(head, fontsize=10, color=C_CHOSEN if (len(rows) and rows.iloc[-1].changed) else 'k')
        upto = ego[ego.step <= k]
        axp.plot(ts[:k + 1] - t_offset_s, np.linalg.norm(np.asarray(ego_st['velocity'])[:k + 1, :2], axis=1), color='0.6',
                 lw=1.2, ls='--', label='recorded speed')
        axp.plot(upto.t_rel_s, upto.speed_mps, color=C_EGO, lw=2, label='executed speed (m/s)')
        axp.set_ylim(0, max(8.0, float(ego.speed_mps.max()) * 1.2))
        axp.set_xlim(ts[0] - t_offset_s, ts[len(ego) - 1] - t_offset_s)
        axp.set_ylabel('m/s', fontsize=8)
        ax2 = axp.twinx()
        dyn.append(ax2)
        ax2.plot(rows.t_rel_s, rows.stop_mass, color='tab:purple', lw=2, marker='o', ms=3, label='MTR stop mass')
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel('stop mass', fontsize=8, color='tab:purple')
        h1, l1 = axp.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axp.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper left')
        axp.set_title('ego speed and MTR probability on stopping modes, so far', fontsize=9)
        cursor.set_xdata([t_video, t_video])

    last = int(ego.step.iloc[-1])
    w = _writer(out, fps)
    with w.saving(fig, str(out), dpi=dpi):
        for k in range(0, last + 1, max(1, stride)):
            frame(k)
            w.grab_frame()
    plt.close(fig)
    return out
