import json
import pickle

import numpy as np
import pytest

from doplan_lang.scene_edit import (SIZES, ObstacleSpec, add_obstacles, obstacle_clearance, place_obstacle, read_specs,
                                    write_database)

from .conftest import synthetic_scenario


def test_place_static_vehicle_ahead_on_the_ego_path():
    sd = synthetic_scenario()                                   # ego east at 6 m/s from x = 0, 0.1 s steps, 9 s
    spec = ObstacleSpec('obs', 'VEHICLE', t_on=1.0, t_off=5.0, ahead_m=30.0, anchor_t=2.0)
    tr = place_obstacle(sd, spec, scene_offset_s=0.0)
    st = tr['state']
    assert tr['type'] == 'VEHICLE' and tr['metadata'] == {'track_length': 91, 'nuplan_type': 0, 'type': 'VEHICLE',
                                                          'object_id': 'obs', 'nuplan_id': 'obs'}
    assert st['position'].shape == (91, 3) and st['valid'].dtype == np.float64
    assert list(np.where(st['valid'] > 0)[0]) == list(range(10, 51))
    assert st['position'][30, :2] == pytest.approx([42.0, 0.0], abs=0.01)      # ego at x = 12 at 2 s, 30 m ahead
    assert st['position'][10, :2] == pytest.approx([42.0, 0.0], abs=0.01)      # parked: same place at 1 s
    assert st['position'][0].tolist() == [0.0, 0.0, 0.0] and st['velocity'][30].tolist() == [0.0, 0.0]
    assert st['heading'][30] == pytest.approx(0.0) and st['length'][30, 0] == SIZES['VEHICLE'][0]


def test_place_moving_obstacle_with_lateral_offset():
    sd = synthetic_scenario()
    spec = ObstacleSpec('obs', 'PEDESTRIAN', t_on=1.0, t_off=5.0, ahead_m=30.0, lateral_m=3.0, speed_mps=2.0, anchor_t=2.0)
    st = place_obstacle(sd, spec, 0.0)['state']
    assert st['position'][10, :2] == pytest.approx([42.0, 3.0], abs=0.01)
    assert st['position'][30, :2] == pytest.approx([46.0, 3.0], abs=0.01)      # 2 m/s for 2 s along the path
    assert st['velocity'][30] == pytest.approx([2.0, 0.0], abs=1e-6)
    assert st['length'][10, 0] == SIZES['PEDESTRIAN'][0]


def test_place_obstacle_beyond_the_path_end_extrapolates_the_last_heading():
    sd = synthetic_scenario()                                   # the recorded path ends at x = 54
    st = place_obstacle(sd, ObstacleSpec('obs', 'VEHICLE', 1.0, 5.0, ahead_m=100.0, anchor_t=2.0), 0.0)['state']
    assert st['position'][20, :2] == pytest.approx([112.0, 0.0], abs=0.01)


def test_add_obstacles_appends_tracks_and_updates_the_summaries():
    sd = synthetic_scenario()
    sd['metadata']['number_summary'] = {'num_objects': 3, 'object_types': {'VEHICLE', 'PEDESTRIAN'},
                                        'num_objects_each_type': {'VEHICLE': 2, 'PEDESTRIAN': 1}}
    sd['metadata']['object_summary'] = {}
    sd['metadata']['tracks_to_predict'] = {'ego': {'track_index': 0, 'track_id': 'ego', 'difficulty': 0, 'object_type': 'VEHICLE'}}
    out = add_obstacles(sd, [ObstacleSpec('obs', 'VEHICLE', 1.0, 5.0, 30.0, anchor_t=2.0)], 0.0)
    assert list(out['tracks']) == ['ego', 'v1', 'p1', 'obs'] and list(sd['tracks']) == ['ego', 'v1', 'p1']
    ns = out['metadata']['number_summary']
    assert ns['num_objects'] == 4 and ns['num_objects_each_type'] == {'VEHICLE': 3, 'PEDESTRIAN': 1}
    assert out['metadata']['object_summary']['obs']['valid_length'] == 41
    assert out['metadata']['tracks_to_predict'] == sd['metadata']['tracks_to_predict']
    assert out['metadata']['edits'][0]['id'] == 'obs'


def test_write_database_writes_summary_mapping_and_pickle(tmp_path):
    sd = synthetic_scenario()
    sd['metadata']['number_summary'] = {'num_objects': 3, 'object_types': set(), 'num_objects_each_type': {}}
    sd['metadata']['object_summary'] = {}
    p = write_database(sd, tmp_path / 'db', 'sd_nuplan_v1.1_abc.pkl')
    # the converter's nested layout: one shard subdirectory, top-level mapping pointing at it
    assert p == tmp_path / 'db' / 'db_0' / 'sd_nuplan_v1.1_abc.pkl'
    summary = pickle.load(open(tmp_path / 'db' / 'dataset_summary.pkl', 'rb'))
    mapping = pickle.load(open(tmp_path / 'db' / 'dataset_mapping.pkl', 'rb'))
    assert list(summary) == ['sd_nuplan_v1.1_abc.pkl'] and summary['sd_nuplan_v1.1_abc.pkl']['sdc_id'] == 'ego'
    assert mapping == {'sd_nuplan_v1.1_abc.pkl': 'db_0'}
    assert pickle.load(open(tmp_path / 'db' / 'db_0' / 'dataset_mapping.pkl', 'rb')) == {'sd_nuplan_v1.1_abc.pkl': ''}
    assert list(pickle.load(open(tmp_path / 'db' / 'db_0' / 'dataset_summary.pkl', 'rb'))) == ['sd_nuplan_v1.1_abc.pkl']
    back = pickle.load(open(p, 'rb'))
    assert type(back) is dict and list(back['tracks']) == ['ego', 'v1', 'p1']
    # the MTR container runs numpy 1.x: no numpy 2 module paths may appear in any of the files
    for f in (p, tmp_path / 'db' / 'dataset_summary.pkl', tmp_path / 'db' / 'db_0' / 'dataset_summary.pkl'):
        assert b'numpy._core' not in f.read_bytes(), f


def test_obstacle_clearance_is_centre_distance_minus_half_length():
    sd = synthetic_scenario()
    tr = place_obstacle(sd, ObstacleSpec('obs', 'VEHICLE', 1.0, 9.0, 30.0, anchor_t=2.0), 0.0)   # parked at x = 42
    traj = np.stack([np.linspace(12.4, 36.0, 60), np.zeros(60)], 1)                            # 60 future steps from step 20
    assert obstacle_clearance(traj, tr, step0=20) == pytest.approx(6.0 - SIZES['VEHICLE'][0] / 2, abs=0.01)
    short = place_obstacle(sd, ObstacleSpec('obs', 'VEHICLE', 1.0, 5.0, 30.0, anchor_t=2.0), 0.0)
    assert np.isnan(obstacle_clearance(traj, short, step0=60))                                  # obstacle gone after 5 s


def test_read_specs_fills_defaults(tmp_path):
    f = tmp_path / 'obs.json'
    f.write_text(json.dumps([{'id': 'a', 'kind': 'VEHICLE', 't_on': 3.0, 't_off': 18.0, 'ahead_m': 30.0}]))
    (spec,) = read_specs(f)
    assert spec.anchor_t == 3.0 and spec.lateral_m == 0.0 and spec.speed_mps == 0.0
    with pytest.raises(ValueError):
        read_specs(tmp_path / 'bad.json') if not (tmp_path / 'bad.json').write_text('[{"id": "b", "kind": "TRUCK", "t_on": 0, "t_off": 1, "ahead_m": 1}]') else read_specs(tmp_path / 'bad.json')
