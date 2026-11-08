import csv

import numpy as np
import pandas as pd
import pytest

from doplan_lang.scene_guide import (DEFAULT_TEXTS, GuideConfig, Stage, blocked_distance, compare_runs, guide_rows,
                                     guide_stages, instruction_at, merge_release, segment_motion, timeline)
from doplan_lang.lanes import LaneGraph
from doplan_lang.text import first_action_clause, rule_intent, split_clauses

from .conftest import synthetic_scenario


def _synthetic_drive():
    """20 s at 10 Hz: standstill, pull away into a right turn (heading change from 4 s), straight, brake to a
    standstill at 15 s in front of a lane end, wait 1.5 s, move off. stop_line_m is NaN inside the turn."""
    ts = np.round(np.arange(0, 20.05, 0.1), 1)
    speed = np.where(ts < 2, 0.0, np.minimum(6.0, 1 + 2 * (ts - 2)))
    speed = np.where((ts >= 12) & (ts < 15), 6 - (5 / 3) * (ts - 12), speed)   # 1.0 m/s at 15.0 s
    speed = np.where((ts >= 15) & (ts < 16.5), 0.0, speed)
    speed = np.where(ts >= 16.5, 1.0 + 1.5 * (ts - 16.5), speed)
    heading = np.radians(np.clip(-30 * (ts - 4), -90, 0))
    stop_line = np.where(ts < 7, np.nan, np.maximum(9.0, 60 - 6 * (ts - 7)))
    return ts, speed, heading, stop_line


def test_segment_motion_finds_the_stages_of_a_drive():
    ts, speed, heading, stop_line = _synthetic_drive()
    stages = segment_motion(ts, speed, heading, stop_line, GuideConfig())
    assert [(s.kind, s.t_on, s.t_off) for s in stages] == [
        ('stopped', 0.0, 2.0), ('turn_right', 2.0, 6.7), ('straight', 6.7, 11.2),
        ('stop', 11.2, 15.0), ('stopped', 15.0, 16.5), ('proceed', 16.5, 20.0)]
    # the 0.4 s of straight driving between pulling away and the first 10 deg of heading change is merged into the turn
    assert stages[1].trigger.startswith('heading')


def test_segment_motion_without_stop_line_starts_the_stop_at_the_braking_onset():
    ts, speed, heading, _ = _synthetic_drive()
    stages = segment_motion(ts, speed, heading, np.full_like(ts, np.nan), GuideConfig())
    stop = [s for s in stages if s.kind == 'stop'][0]
    assert (stop.t_on, stop.t_off) == (12.0, 15.0)
    assert 'speed' in stop.trigger


def test_segment_motion_left_turn_and_no_stop():
    ts = np.round(np.arange(0, 10.05, 0.1), 1)
    speed = np.full_like(ts, 5.0)
    heading = np.radians(np.clip(21 * (ts - 3), 0, 63))     # 10 deg reached at 3.48 s, done at 6.0 s
    stages = segment_motion(ts, speed, heading, np.full_like(ts, np.nan), GuideConfig())
    assert [s.kind for s in stages] == ['straight', 'turn_left', 'straight']
    # the 2 s look-ahead opens the turn 1.5 s before the heading starts to change
    assert stages[1].t_on == pytest.approx(1.5) and stages[1].t_off == pytest.approx(5.6)


def test_segment_motion_counts_a_rolling_stop_and_coalesces_runs_around_a_blip():
    ts = np.round(np.arange(0, 12.05, 0.1), 1)
    speed = np.full_like(ts, 5.0)
    speed[(ts >= 6.0) & (ts < 6.8)] = 0.3        # 0.8 s under 1 m/s: a rolling stop at a light
    heading = np.zeros_like(ts)
    heading[(ts >= 2.0) & (ts < 2.3)] = np.radians(12.0)    # a 0.3 s heading blip is not a turn
    stop_line = np.where(ts < 1, np.nan, np.maximum(5.0, 30 - 5 * (ts - 1)))
    stages = segment_motion(ts, speed, heading, stop_line, GuideConfig())
    # no stop line is known before 1 s, so the stop stage starts there, not at 0
    assert [(s.kind, s.t_on, s.t_off) for s in stages] == [
        ('straight', 0.0, 1.0), ('stop', 1.0, 6.0), ('stopped', 6.0, 6.8), ('proceed', 6.8, 12.0)]


def test_segment_motion_merges_runs_of_exactly_the_minimum_length():
    ts = np.round(np.arange(0, 10.05, 0.1), 1)
    heading = np.zeros_like(ts)
    heading[(ts >= 2.0) & (ts < 2.5)] = np.radians(12.0)    # 0.5 s blip: a 5-step turn_left run, later a 5-step turn_right run
    stages = segment_motion(ts, np.full_like(ts, 5.0), heading, np.full_like(ts, np.nan), GuideConfig())
    assert [s.kind for s in stages] == ['straight']


def test_guide_stages_absorb_standstills_into_the_instruction_stages():
    raw = [Stage('stopped', 0.0, 2.0, 'speed < 0.5 m/s'), Stage('turn_right', 2.0, 6.7, 'heading'),
           Stage('straight', 6.7, 11.2, 'lane'), Stage('stop', 11.2, 15.0, 'stop line 35 m'),
           Stage('stopped', 15.0, 16.5, 'speed < 0.5 m/s'), Stage('proceed', 16.5, 20.0, 'moving again')]
    out = guide_stages(raw)
    assert [(s.kind, s.t_on, s.t_off) for s in out] == [
        ('turn_right', 0.0, 6.7), ('straight', 6.7, 11.2), ('stop', 11.2, 16.5), ('proceed', 16.5, 20.0)]


def test_instruction_at_uses_half_open_windows():
    stages = [Stage('turn_right', 0.0, 6.7, ''), Stage('straight', 6.7, 11.2, ''), Stage('stop', 11.2, 16.5, '')]
    texts = dict(DEFAULT_TEXTS, turn_right='Take a right at the stop sign.')
    assert instruction_at(stages, 0.0, texts) == ('turn_right', 'Take a right at the stop sign.')
    assert instruction_at(stages, 6.7, texts) == ('straight', DEFAULT_TEXTS['straight'])
    assert instruction_at(stages, 16.49, texts)[0] == 'stop'
    assert instruction_at(stages, 16.5, texts) == (None, '')


def test_guide_rows_are_doplan_rows_with_exclusive_windows():
    stages = [Stage('turn_right', 0.0, 6.7, ''), Stage('straight', 6.7, 11.2, ''), Stage('stop', 11.2, 16.5, ''),
              Stage('proceed', 18.0, 20.0, '')]
    rows = guide_rows(stages, clip_id='logX', scenario_start_log_s=1.6, texts=DEFAULT_TEXTS, prefix='guide7')
    assert [r['annotation_id'] for r in rows] == ['guide7_01', 'guide7_02', 'guide7_03', 'guide7_04']
    # frames floor the log time: 8.3 s -> frame 41 starts the next stage, so the first ends at 40
    assert [(r['start_frame'], r['end_frame']) for r in rows] == [(8, 40), (41, 63), (64, 89), (98, 107)]
    assert rows[0]['passenger_instruction'] == DEFAULT_TEXTS['turn_right']
    assert rows[0]['clip_id'] == 'logX' and rows[0]['is_blank'] == 'false'
    assert rows[0]['window_duration_sec'] == pytest.approx(32 / 5)
    assert set(rows[0]) == {'annotation_id', 'clip_id', 'start_frame', 'end_frame', 'window_duration_sec',
                            'passenger_instruction', 'referential_label', 'is_blank', 'annotator_id'}


def test_merge_release_replaces_only_the_clip_rows(tmp_path):
    header = ['annotation_id', 'clip_id', 'start_frame', 'end_frame', 'window_duration_sec', 'passenger_instruction',
              'referential_label', 'is_blank', 'annotator_id']
    release = tmp_path / 'release.csv'
    with open(release, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerow(dict(zip(header, ['d1', 'logX', 1, 50, 9.8, 'Turn left.', 'Non-Referential', 'false', 'a1'])))
        w.writerow(dict(zip(header, ['d2', 'logY', 5, 60, 11.0, 'Stop here.', 'Non-Referential', 'false', 'a2'])))
        w.writerow(dict(zip(header, ['d3', 'logX', 9, 99, 18.0, '', 'Non-Referential', 'true', 'a2'])))
    rows = guide_rows([Stage('stop', 0.0, 4.0, '')], 'logX', 0.0, DEFAULT_TEXTS, 'g')
    out = merge_release(release, rows, 'logX', tmp_path / 'merged.csv')
    got = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(got.columns) == header
    assert list(got.annotation_id) == ['d2', 'g_01']
    assert got.iloc[0].to_dict() == {'annotation_id': 'd2', 'clip_id': 'logY', 'start_frame': '5', 'end_frame': '60',
                                     'window_duration_sec': '11.0', 'passenger_instruction': 'Stop here.',
                                     'referential_label': 'Non-Referential', 'is_blank': 'false', 'annotator_id': 'a2'}


@pytest.mark.parametrize('kind,intent', [('turn_right', 'turn_right'), ('turn_left', 'turn_left'),
                                         ('straight', 'straight'), ('stop', 'stop'), ('proceed', 'straight'),
                                         ('stop_obstacle', 'stop')])
def test_default_texts_label_as_their_stage(kind, intent):
    text = DEFAULT_TEXTS[kind]
    assert rule_intent(first_action_clause(split_clauses(text))) == intent


def test_timeline_reports_lane_end_lead_and_pedestrian():
    sd = synthetic_scenario()
    tl = timeline(sd, LaneGraph.from_map_features(sd['map_features']), GuideConfig())
    assert len(tl) == 91 and list(tl.ts[:3]) == [0.0, 0.1, 0.2]
    at5 = tl[tl.ts == 5.0].iloc[0]
    assert at5.lane_id == 'S' and at5.lane_kind == 'street'
    assert at5.speed_mps == pytest.approx(6.0) and at5.s_m == pytest.approx(30.0, abs=0.01)
    assert at5.stop_line_m == pytest.approx(30.0, abs=0.5)
    assert at5.lead_id == 'v1' and at5.lead_gap_m == pytest.approx(20.0, abs=0.5) and at5.lead_speed_mps == pytest.approx(6.0)
    assert at5.ped_id == 'p1' and at5.ped_dist_m == pytest.approx(5.0, abs=0.1) and at5.ped_lat_m == pytest.approx(5.0, abs=0.1)
    # a connector has no stop line
    at9 = tl[tl.ts == 9.0].iloc[0]
    assert np.isnan(at9.stop_line_m) or at9.lane_kind == 'street'


def test_compare_runs_averages_the_active_instructions_per_moment(tmp_path):
    base = pd.DataFrame({'t_rel_s': [0.0, 0.0, 0.5, 0.5], 'annotation_id': ['a', 'b', 'a', 'b'],
                         'ade_old': [1.0, 1.0, 2.0, 2.0], 'ade_new': [1.0, 3.0, 2.0, 2.0],
                         'old_top1': [0, 0, 0, 0], 'new_top1': [0, 3, 0, 0]})
    guide = pd.DataFrame({'t_rel_s': [0.0, 0.5], 'annotation_id': ['g', 'g'], 'ade_old': [1.0, 2.0],
                          'ade_new': [0.5, 2.0], 'old_top1': [0, 0], 'new_top1': [1, 0]})
    base.to_csv(tmp_path / 'base.csv', index=False)
    guide.to_csv(tmp_path / 'guide.csv', index=False)
    table = compare_runs({'doplan': tmp_path / 'base.csv', 'guide': tmp_path / 'guide.csv'})
    assert list(table.columns) == ['t_rel_s', 'mtr', 'doplan', 'doplan_n', 'doplan_changed', 'guide', 'guide_n',
                                   'guide_changed']
    assert list(table.t_rel_s) == [0.0, 0.5]
    assert list(table.mtr) == [1.0, 2.0]
    assert list(table.doplan) == [2.0, 2.0] and list(table.doplan_changed) == [1, 0]
    assert list(table.guide) == [0.5, 2.0] and list(table.guide_n) == [1, 1]


def test_segment_motion_stopped_lead_within_range_opens_a_stop_obstacle_stage():
    ts = np.round(np.arange(0, 10.05, 0.1), 1)
    speed = np.full_like(ts, 5.0)                        # the recorded ego never slows down
    blocked = np.where(ts < 2, np.nan, 40 - 5 * (ts - 2))   # a parked car appears 40 m ahead at 2 s, 35 m at 3 s
    stages = segment_motion(ts, speed, np.zeros_like(ts), np.full_like(ts, np.nan), GuideConfig(), blocked_m=blocked)
    assert [(s.kind, s.t_on, s.t_off) for s in stages] == [('straight', 0.0, 3.0), ('stop_obstacle', 3.0, 10.0)]
    assert 'stopped' in stages[1].trigger and 'ahead' in stages[1].trigger


def test_blocked_distance_is_the_gap_to_a_stopped_lead_only():
    tl = pd.DataFrame({'lead_gap_m': [30.0, 20.0, np.nan, 10.0], 'lead_speed_mps': [0.0, 5.0, np.nan, 0.4]})
    out = blocked_distance(tl, GuideConfig())
    assert out[0] == 30.0 and np.isnan(out[1]) and np.isnan(out[2]) and out[3] == 10.0
