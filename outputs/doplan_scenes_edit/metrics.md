# doPlan language re-ranking: results

lambda = 1.0; gate opens when plausible modes (score >= 0.05) spread > 4.0 m at the endpoint or > 20.0 deg in heading; compliance threshold 1.0 m; compatibility from map.

| variant | subset | pairs with future | moments | top-1 ADE before | after | diff [95% CI] | minADE | top-1 FDE before | after |
|---|---|---|---|---|---|---|---|---|---|
| classifier | gated | 37 | 37 | 2.482 | 1.923 | -0.559 [-1.158, -0.076] | 1.093 | 6.760 | 4.601 |
| classifier | all | 40 | 40 | 2.578 | 2.061 | -0.517 [-0.997, -0.025] | 1.050 | 7.182 | 5.185 |
| rules_only | gated | 37 | 37 | 2.482 | 1.923 | -0.559 [-1.158, -0.076] | 1.093 | 6.760 | 4.601 |
| rules_only | all | 40 | 40 | 2.578 | 2.061 | -0.517 [-0.997, -0.025] | 1.050 | 7.182 | 5.185 |
| classifier_geometry | gated | 37 | 37 | 2.482 | 2.449 | -0.034 [-0.240, 0.148] | 1.093 | 6.760 | 6.770 |
| classifier_geometry | all | 40 | 40 | 2.578 | 2.547 | -0.031 [-0.226, 0.133] | 1.050 | 7.182 | 7.191 |

| variant | subset | n | before | after | diff [95% CI] | counterfactual |
|---|---|---|---|---|---|---|
| classifier | gated | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |
| classifier | all | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |
| rules_only | gated | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |
| rules_only | all | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |
| classifier_geometry | gated | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |
| classifier_geometry | all | 10 | 0.900 | 1.000 | 0.100 [0.000, 0.300] | 0.000 |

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

40 pairs over 40 ego predictions, 40 distinct 0.5 s moments and 4 annotations (CIs resample moments); gate open on 0.925 of pairs; classifier intent differs from the rule label on 0.000 of pairs ('gated_disagree' rows).

compliance population: rule-labelled lateral instructions with a full 6 s recorded future, counted identically for every variant.

pairs per log: 2021.07.16.21.17.55_veh-26_03772_03842 40

lane labels cover 0.960 of (pair, mode) rows; recorded-future labels: straight 31, turn_right 9

Counterfactual consistency is meaningful on gated pairs only: a closed gate leaves cf_top1 == new_top1.
