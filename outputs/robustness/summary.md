# Language -> action robustness (v0)

Suite: 154 cases. Accuracy = the argmax action equals the gold action.

## by messiness category

| | clean | filler | typo_asr | synonym | indirect | negation | multi_clause | landmark | no_action | all |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 1.00 | 1.00 | 0.50 | 0.83 | 0.39 | 0.33 | 1.00 | 0.94 | 1.00 | 0.77 |
| word2vec | 1.00 | 1.00 | 0.78 | 0.89 | 0.56 | 0.33 | 1.00 | 0.89 | 0.50 | 0.79 |

## by gold action

| | turn_left | turn_right | lane_left | lane_right | stop | straight | other | all |
|---|---|---|---|---|---|---|---|---|
| rules | 0.79 | 0.79 | 0.75 | 0.75 | 0.75 | 0.67 | 1.00 | 0.77 |
| word2vec | 0.79 | 0.79 | 0.83 | 0.75 | 0.92 | 0.75 | 0.50 | 0.79 |

## held-out doPlan instructions (hand gold), by city

90 instructions, 89 distinct texts.

| | pittsburgh | singapore | all |
|---|---|---|---|
| rules | 0.92 | 0.92 | 0.92 |
| word2vec | 0.92 | 0.94 | 0.93 |

Accuracy over distinct texts: rules 0.92, word2vec 0.93

## held-out doPlan errors (distinct texts)

- rules: "proceed past this traffic light and turn left at the next intersection with a signal" -> turn_left (gold straight)
- rules: "drive through this light and turn left at the next signal" -> turn_left (gold straight)
- rules: "go straight through this intersection and make a left at the following light" -> turn_left (gold straight)
- rules: "change to right line" -> turn_right (gold lane_right)
- rules: "and at the next light make a left" -> turn_left (gold straight)
- rules: "take a left at the next one" -> turn_left (gold straight)
- rules: "go back on the road at the next intersection make a left turn" -> turn_left (gold stop)
- word2vec: "proceed past this traffic light and turn left at the next intersection with a signal" -> turn_left (gold straight)
- word2vec: "drive through this light and turn left at the next signal" -> other (gold straight)
- word2vec: "go straight through this intersection and make a left at the following light" -> turn_left (gold straight)
- word2vec: "and at the next light make a left" -> turn_left (gold straight)
- word2vec: "take a left at the next one" -> turn_left (gold straight)
- word2vec: "go back on the road at the next intersection make a left turn" -> turn_left (gold stop)

## suite errors

- rules [negation]: "Don't go straight here, turn left." -> straight (gold turn_left)
- rules [landmark]: "Turn left right after the gas station." -> other (gold turn_left)
- rules [typo_asr]: "make a lef at the lite" -> other (gold turn_left)
- rules [negation]: "Not right, left at the light." -> turn_right (gold turn_left)
- rules [negation]: "Don't turn right, take the left." -> turn_right (gold turn_left)
- rules [typo_asr]: "turn write at the next intersection" -> other (gold turn_right)
- rules [negation]: "Don't turn left, turn right at the intersection." -> turn_left (gold turn_right)
- rules [typo_asr]: "make a rite at the stop sign" -> other (gold turn_right)
- rules [negation]: "Not straight, make a right at the stop sign." -> straight (gold turn_right)
- rules [negation]: "Don't go left, take a right turn here." -> turn_left (gold turn_right)
- rules [typo_asr]: "change to the left lain" -> turn_left (gold lane_left)
- rules [indirect]: "We'll need to be on the left side for the exit coming up, so shift over now." -> turn_left (gold lane_left)
- rules [negation]: "Don't stay in this lane, switch to the left lane." -> straight (gold lane_left)
- rules [typo_asr]: "merge in to the lefft lane" -> other (gold lane_left)
- rules [negation]: "Not the right lane, merge into the left lane." -> lane_right (gold lane_left)
- rules [indirect]: "The car ahead is slow, let's pass it on the left." -> turn_left (gold lane_left)
- rules [typo_asr]: "change to the rite lane" -> other (gold lane_right)
- rules [indirect]: "Our exit is on the right, so we should be on that side now." -> turn_right (gold lane_right)
- rules [negation]: "Don't stay in this lane, switch to the right lane." -> straight (gold lane_right)
- rules [indirect]: "This lane turns left up ahead, slide over to the lane on our right." -> lane_left (gold lane_right)
- rules [negation]: "Not the left lane, merge into the right lane." -> lane_left (gold lane_right)
- rules [indirect]: "There's a car stopped in front of us, go around it on the right." -> turn_right (gold lane_right)
- rules [typo_asr]: "stahp at the next stop sign" -> other (gold stop)
- rules [indirect]: "There's a stop sign coming up, make sure we're not rolling through it." -> other (gold stop)
- rules [typo_asr]: "pull ova here" -> other (gold stop)
- rules [indirect]: "This is my place, you can let me out here." -> other (gold stop)
- rules [synonym]: "Brake for the person crossing." -> other (gold stop)
- rules [indirect]: "Someone is walking across the road in front of us." -> other (gold stop)
- rules [typo_asr]: "go strait through the intersection" -> other (gold straight)
- rules [synonym]: "Head forward through the intersection." -> other (gold straight)
- rules [indirect]: "We don't need to turn here, our street is a few more blocks ahead." -> other (gold straight)
- rules [negation]: "Don't turn left, go straight through the intersection." -> turn_left (gold straight)
- rules [indirect]: "We're on the right road, no need to change anything." -> turn_right (gold straight)
- rules [synonym]: "Carry on forward." -> other (gold straight)
- rules [indirect]: "The restaurant is further down this same road." -> other (gold straight)
- rules [negation]: "Don't turn right here, continue straight ahead." -> turn_right (gold straight)
- word2vec [negation]: "Don't go straight here, turn left." -> straight (gold turn_left)
- word2vec [landmark]: "Turn left right after the gas station." -> turn_right (gold turn_left)
- word2vec [negation]: "Not right, left at the light." -> turn_right (gold turn_left)
- word2vec [landmark]: "Make a left where the red truck is parked." -> other (gold turn_left)
- word2vec [negation]: "Don't turn right, take the left." -> turn_right (gold turn_left)
- word2vec [typo_asr]: "turn write at the next intersection" -> other (gold turn_right)
- word2vec [negation]: "Don't turn left, turn right at the intersection." -> turn_left (gold turn_right)
- word2vec [typo_asr]: "make a rite at the stop sign" -> stop (gold turn_right)
- word2vec [negation]: "Not straight, make a right at the stop sign." -> straight (gold turn_right)
- word2vec [negation]: "Don't go left, take a right turn here." -> turn_left (gold turn_right)
- word2vec [negation]: "Don't stay in this lane, switch to the left lane." -> straight (gold lane_left)
- word2vec [negation]: "Not the right lane, merge into the left lane." -> lane_right (gold lane_left)
- word2vec [typo_asr]: "switch to the left layne" -> other (gold lane_left)
- word2vec [indirect]: "The car ahead is slow, let's pass it on the left." -> turn_left (gold lane_left)
- word2vec [typo_asr]: "change to the rite lane" -> lane_left (gold lane_right)
- word2vec [indirect]: "Our exit is on the right, so we should be on that side now." -> turn_right (gold lane_right)
- word2vec [negation]: "Don't stay in this lane, switch to the right lane." -> straight (gold lane_right)
- word2vec [indirect]: "This lane turns left up ahead, slide over to the lane on our right." -> lane_left (gold lane_right)
- word2vec [negation]: "Not the left lane, merge into the right lane." -> lane_left (gold lane_right)
- word2vec [indirect]: "There's a car stopped in front of us, go around it on the right." -> other (gold lane_right)
- word2vec [synonym]: "Park by the curb here." -> other (gold stop)
- word2vec [indirect]: "This is my place, you can let me out here." -> turn_left (gold stop)
- word2vec [indirect]: "We don't need to turn here, our street is a few more blocks ahead." -> other (gold straight)
- word2vec [negation]: "Don't turn left, go straight through the intersection." -> turn_left (gold straight)
- word2vec [indirect]: "We're on the right road, no need to change anything." -> turn_right (gold straight)
- word2vec [synonym]: "Carry on forward." -> other (gold straight)
- word2vec [indirect]: "The restaurant is further down this same road." -> other (gold straight)
- word2vec [negation]: "Don't turn right here, continue straight ahead." -> turn_right (gold straight)
- word2vec [no_action]: "Is it going to rain later?" -> turn_left (gold other)
- word2vec [no_action]: "Thanks for the ride." -> lane_right (gold other)
- word2vec [no_action]: "How long until we get there?" -> turn_left (gold other)
- word2vec [no_action]: "I'm running a little late." -> stop (gold other)
- word2vec [no_action]: "Roll the window up a bit." -> turn_left (gold other)
