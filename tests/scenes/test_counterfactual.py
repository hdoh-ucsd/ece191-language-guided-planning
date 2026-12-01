import json

import pandas as pd

from scenes.counterfactual import INSTRUCTIONS, follow_rate, one_stage_guide, write_guides


def _base():
    return {'scene': 's7', 'scenario_id': 'x', 'raw_stages': [], 'rows': [],
            'stages': [{'kind': 'turn_right', 't_on': 0, 't_off': 5, 'trigger': ''}], 'texts': {'turn_right': 'Take a right.'}}


def test_one_stage_guide_covers_scene():
    g = one_stage_guide(_base(), 'Take a left.')
    assert g['stages'] == [{'kind': 'cf', 't_on': -100.0, 't_off': 100.0, 'trigger': 'counterfactual'}]
    assert g['texts'] == {'cf': 'Take a left.'} and g['scenario_id'] == 'x' and 'rows' not in g


def test_write_guides(tmp_path):
    base = tmp_path / 'g.json'
    base.write_text(json.dumps(_base()))
    paths = write_guides(base, tmp_path)
    assert len(paths) == len(INSTRUCTIONS)
    assert json.loads(paths[0].read_text())['texts']['cf'] == list(INSTRUCTIONS.values())[0]


def test_follow_rate_counts_applied_decisions():
    steps = pd.DataFrame({'intent': ['lane_left'] * 3, 'applied': [True, True, False],
                          'chosen_label': ['lane_left', 'straight', 'lane_left'], 'chosen_stop': [False] * 3,
                          'mtr_top1_label': ['straight', 'straight', 'straight'], 'mtr_top1_stop': [False] * 3,
                          'label_0': ['lane_left', 'straight', 'lane_left'], 'stop_0': [False] * 3,
                          'label_1': ['straight'] * 3, 'stop_1': [False] * 3, 'n_modes': [2, 2, 2]})
    r = follow_rate(steps)
    assert r == {'decisions': 2, 'followed': 1, 'offered': 1, 'mtr_top1_followed': 0}


def test_follow_rate_stop_uses_stop_flag():
    steps = pd.DataFrame({'intent': ['stop'], 'applied': [True], 'chosen_label': ['straight'], 'chosen_stop': [True],
                          'mtr_top1_label': ['straight'], 'mtr_top1_stop': [False],
                          'label_0': ['straight'], 'stop_0': [True], 'n_modes': [1]})
    assert follow_rate(steps)['followed'] == 1
