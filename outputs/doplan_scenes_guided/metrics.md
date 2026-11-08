# doPlan language re-ranking: results

lambda = 1.0; gate opens when plausible modes (score >= 0.05) spread > 4.0 m at the endpoint or > 20.0 deg in heading; compliance threshold 1.0 m; compatibility from map.

| variant | subset | pairs with future | moments | top-1 ADE before | after | diff [95% CI] | minADE | top-1 FDE before | after |
|---|---|---|---|---|---|---|---|---|---|
| classifier | gated | 36 | 36 | 2.421 | 1.851 | -0.570 [-1.064, -0.204] | 1.112 | 6.389 | 4.388 |
| classifier | all | 39 | 39 | 2.527 | 2.001 | -0.526 [-1.002, -0.181] | 1.112 | 6.876 | 5.029 |
| rules_only | gated | 36 | 36 | 2.421 | 1.851 | -0.570 [-1.064, -0.204] | 1.112 | 6.389 | 4.388 |
| rules_only | all | 39 | 39 | 2.527 | 2.001 | -0.526 [-1.002, -0.181] | 1.112 | 6.876 | 5.029 |
| classifier_geometry | gated | 36 | 36 | 2.421 | 2.284 | -0.138 [-0.375, 0.065] | 1.112 | 6.389 | 5.992 |
| classifier_geometry | all | 39 | 39 | 2.527 | 2.400 | -0.127 [-0.343, 0.065] | 1.112 | 6.876 | 6.510 |

| variant | subset | n | before | after | diff [95% CI] | counterfactual |
|---|---|---|---|---|---|---|
| classifier | gated | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |
| classifier | all | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |
| rules_only | gated | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |
| rules_only | all | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |
| classifier_geometry | gated | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |
| classifier_geometry | all | 11 | 0.909 | 1.000 | 0.091 [0.000, 0.273] | 0.000 |

Lane compliance (population: lateral instructions whose recorded future, by the lane graph, performs the instructed manoeuvre within 6 s; success: the top-1 does too):

| variant | subset | n | before | after | diff [95% CI] | counterfactual |
|---|---|---|---|---|---|---|
| classifier | gated | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |
| classifier | all | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |
| rules_only | gated | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |
| rules_only | all | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |
| classifier_geometry | gated | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |
| classifier_geometry | all | 9 | 0.889 | 1.000 | 0.111 [0.000, 0.333] | 0.000 |

(gated_disagree is empty for: classifier, rules_only, classifier_geometry; for rules_only this is by construction, since its intents are the rule labels.)

39 pairs over 39 ego predictions, 39 distinct 0.5 s moments and 4 annotations (CIs resample moments); gate open on 0.923 of pairs; classifier intent differs from the rule label on 0.000 of pairs ('gated_disagree' rows).

compliance population: rule-labelled lateral instructions with a full 6 s recorded future, counted identically for every variant.

pairs per log: 2021.07.16.21.17.55_veh-26_03772_03842 39

lane labels cover 0.964 of (pair, mode) rows; recorded-future labels: straight 30, turn_right 9

Counterfactual consistency is meaningful on gated pairs only: a closed gate leaves cf_top1 == new_top1.
