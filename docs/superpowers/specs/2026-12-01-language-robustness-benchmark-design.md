# Language → action robustness benchmark (degraded v0) and demo deck

Date: 2026-12-01. Deadline: demo presentation 2026-12-02. Final presentation Dec 7–11.

## Goal

Mentor feedback: the novelty is mapping **messy natural language** to a **discrete action set** that drives the
car; showing that this mapping is **robust and generalizable** is what will impress. This spec defines a small
benchmark that measures exactly that on the current system, built so its parts can be upgraded later without
changing the cases or the scoring.

## The degraded v0 system (what is benchmarked)

- **Forecaster:** off-policy MTR, frozen post-trained checkpoint, never trained with language. Offers 5 modes.
- **Interpreter:** instruction → distribution over the action set. Two v0 interpreters:
  `rules` (`language.text.rule_intent` on the first action clause) and `word2vec` (mean word2vec +
  logistic regression, `language.intent`, trained on the rules' weak labels; models from `outputs/doplan_scenes`).
- **Coupler:** the transition matrix `rerank.geometry.compat` (action × mode manoeuvre → compatibility),
  fused with MTR's scores (`rerank.fusion.fuse`, lambda from `Config`).
- **Evaluator:** the existing closed loop (`sim.closed_loop`, MTR server) on Scene 7.

Upgrade slots, named in the deck only (not built now): other interpreters/encoders (LLMs, sentence
encoders) in place of the interpreter; a world model or language-conditioned forecaster in place of MTR +
transition matrix; the nuPlan closed-loop simulator in place of the evaluator.

## Action set

`turn_left, turn_right, lane_left, lane_right, stop, straight, other` — `core.config.INTENTS`, unchanged.
`other` = no driving action. Same labels as the lane graph gives MTR's modes, so an action and a mode compare
directly.

## Experiment 1: robustness suite (headline)

**Cases** `experiments/robustness/cases_v0.csv`, columns `case_id, text, gold, category, base_id`.
For each driving action (6) a few clean base instructions, each rewritten into the messiness categories:

| category | example |
|---|---|
| `clean` | "Turn left at the next intersection." |
| `filler` | "uh so can you like go left up here" |
| `typo_asr` | "tern left at the next intersecshun" |
| `synonym` | "hang a left", "pull over", "hop into the right lane" |
| `indirect` | "my friend's place is on the left down this street" |
| `negation` | "don't turn right, just keep going straight" (gold = the positive action) |
| `multi_clause` | "go straight then turn left at the light" (gold = the first action) |
| `landmark` | "after the black SUV, merge into the left lane" |

About 6 actions × 3 bases × 8 categories ≈ 150 cases, plus ~10 `other` cases ("it's a nice day"). Gold labels
are fixed when the file is written; later interpreters are scored on the same file.

**Generalization set** `experiments/robustness/doplan_eval_gold.csv`: the instructions of the six held-out
evaluation logs (`core.config.EVAL_LOGS`, never in word2vec or classifier training), first action clause,
hand-labelled with a gold action. Columns `annotation_id, clip_id, city, text, first_clause, gold`. The
rules' label is NOT the gold label.

**Scoring** (`src/language/robustness.py`, `l-mtr robustness`): for each interpreter, argmax action per case;
accuracy overall, per category, per gold action, per city (doPlan set); confusion matrix; the headline is the
drop from `clean` to each messy category. Outputs to `outputs/robustness/`: `predictions.csv`,
`summary.json`, `summary.md`, `heatmap.png` (interpreter × category), `confusion_<interp>.png`.

**Bias caveat (stated on a slide):** the cases are written by us (with Claude's help) and labelled by us; a
team member spot-checks the gold labels. No LLM is scored, so there is no self-grading.

## Experiment 2: actions drive the car (Scene 7, closed loop)

Same scene, different instructions. One guide JSON per instruction, built from `scene7_guide.json` with a single
stage covering the scene and the instruction text replaced; run `l-mtr closed-loop run` (arm `loop`, database
`nuplan_scenes`, no obstacle) through the MTR server. Instructions:

1. "Keep going straight in this lane." (straight)
2. "Change to the left lane." (lane_left) — MTR offers this at 4.0–5.5 s
3. "Slow down and stop." (stop)
4. "Take a left." (turn_left) — **negative control**: at the stop sign MTR's 5 modes all turn right, so no
   instruction can produce a left turn.
5. A messy paraphrase of 2 ("yo get over to the left lane") — the robustness check end to end: same action,
   same drive.

Per run: share of decisions whose chosen mode's label equals the instruction's action, final lane, final speed;
one overlay figure of the executed paths. Fallback if Docker fails: the same instructions re-ranked open loop on
the existing Scene 7 predictions (no GPU).

If `closed-loop run` requires `--obstacle`, the smallest change that makes it optional is in scope.

## Deck

claude.ai Slides artifact, ~10 slides, audience professor + TA, one message per slide, detail in notes:
goal · messy language → discrete actions (novelty) · the action set · system v0 (forecaster, interpreter,
transition matrix, evaluator) · the robustness suite · result heatmap · generalization on held-out doPlan ·
closed loop: same scene, different instructions · limits (only modes MTR offers; rules-distilled classifier) ·
upgrade slots and next steps to Dec 7–11.

## Out of scope

nuPlan devkit integration; LLM interpreters; obstacle cases; retraining word2vec or the classifier.

## Testing

Unit tests for the scorer (accuracy per category, confusion on a toy frame) under `tests/language/`;
the case files are validated on load (gold in INTENTS, category in the list, no duplicate case_id).
