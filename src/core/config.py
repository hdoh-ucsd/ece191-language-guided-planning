"""Every tunable number and name used by the doPlan language re-ranking pipeline.

Spec: docs/superpowers/specs/2026-10-23-doplan-word2vec-mtr-rerank-design.md
"""
from __future__ import annotations

from dataclasses import dataclass

# Order matters: geometry.compat_table stacks its columns in this order.
INTENTS = ('turn_left', 'turn_right', 'lane_left', 'lane_right', 'stop', 'straight', 'other')
LATERAL_INTENTS = ('turn_left', 'turn_right', 'lane_left', 'lane_right')

# Evaluation logs (spec section 6). Their text is held out of word2vec and classifier training.
EVAL_LOGS = (
    '2021.10.11.02.57.41_veh-50_00352_00535',
    '2021.10.11.08.31.07_veh-50_01750_01948',
    '2021.10.11.02.57.41_veh-50_01522_02088',
    '2021.08.17.18.54.02_veh-45_00665_01065',
    '2021.08.17.17.17.01_veh-45_02314_02798',
    '2021.08.17.16.57.11_veh-08_01200_01636',
)


@dataclass(frozen=True)
class Config:
    # word2vec (spec 4.2)
    vector_size: int = 100
    window: int = 5
    min_count: int = 2
    epochs: int = 50
    seed: int = 0
    sg: int = 1              # skip-gram
    negative: int = 10       # negative samples
    # timing (spec 4.4)
    doplan_frame_s: float = 0.2   # doPlan frames are 5 per second of drive
    past_len: int = 21            # rows of gt_trajs before the prediction time; row 20 is "now"
    pred_stride_s: float = 0.5    # MTR writes a prediction every 5 steps
    # geometry thresholds (spec 4.5); metres and degrees
    turn_lat_m: float = 2.0
    turn_heading_deg: float = 30.0
    lane_lat_m: float = 1.5
    geom_lane_heading_deg: float = 20.0   # v1 geometric table: a mode turning more than this is no lane change
    straight_lat_m: float = 1.5
    straight_heading_deg: float = 15.0
    stop_path_m: float = 3.0
    compat_floor: float = 0.02
    # gate and fusion (spec 4.6)
    gate_min_score: float = 0.05   # modes below this normalised MTR score do not count as a fork
    gate_endpoint_m: float = 4.0
    gate_heading_deg: float = 20.0
    lam: float = 1.0
    # evaluation (spec 5)
    compliance_m: float = 1.0
    bootstrap_n: int = 1000
    n_example_plots: int = 12
    # lane graph (v2 spec 4.1, 5)
    compat_source: str = 'map'          # 'map' (lane labels) or 'geometry' (v1 sigmoid table)
    lane_assign_m: float = 3.0          # max centreline distance for a lane assignment
    lane_heading_deg: float = 90.0      # a lane heading further than this from the direction of travel is not a candidate
    lane_inside_bonus_m: float = 1.0    # score bonus for a lane polygon that contains the point
    lane_tail_s: float = 2.0            # trajectory tail that disambiguates overlapping lanes
    lane_lateral_cost: float = 1.5      # route cost of a neighbour move (an exit move costs 1)
    lane_route_max_cost: float = 8.0
    stop_speed_mps: float = 1.0         # net speed over the last 0.5 s below which a trajectory "stops"
    # toy simulator (v2 spec 4.6)
    sim_dt: float = 0.1
    sim_max_accel: float = 4.0
    sim_max_curvature: float = 0.2
    sim_lookahead_gain: float = 0.8
    sim_lookahead_min_m: float = 3.0
    sim_lookahead_max_m: float = 10.0
    sim_speed_gain: float = 1.0
    sim_ego_length: float = 5.176
    sim_ego_width: float = 2.297
    offlane_m: float = 2.0              # a step outside every lane polygon AND farther than this from every centreline is off-lane
    # closed-loop safety speed cap (closed-loop spec section 4)
    guard_corridor_m: float = 1.8       # a stopped object this close to the ego's heading line is in its path
    guard_decel: float = 2.0            # m/s^2 the cap assumes for the stop (a comfortable brake, so the history shows it)
    guard_stop_m: float = 3.0           # gap (box to box) at which the ego stops
