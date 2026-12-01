# Language → Action Robustness Benchmark (v0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score how robustly the v0 interpreters (rules, word2vec) map messy instructions to the discrete action set, show on Scene 7 that the action drives the car, and present both in a demo deck by 2026-12-02.

**Architecture:** A scorer module `src/language/robustness.py` (interpreters as `text -> {action: prob}` callables, scoring by category / action / city) behind `l-mtr robustness`; two frozen case files under `experiments/robustness/`; a counterfactual module `src/scenes/counterfactual.py` that writes one-stage guides for `l-mtr closed-loop run` and, as the no-GPU fallback, re-ranks the existing Scene 7 predictions with `sim.closed_loop.decide`.

**Tech Stack:** Python 3.10+, pandas, numpy, matplotlib, gensim, scikit-learn, pytest; existing `l-mtr` dispatcher; claude.ai Slides artifact for the deck.

Spec: `docs/superpowers/specs/2026-12-01-language-robustness-benchmark-design.md`.

---

## File map

| File | Responsibility |
|---|---|
| `src/language/robustness.py` (create) | case loading + validation, interpreters, scoring, outputs |
| `src/commands/robustness.py` (create) | `l-mtr robustness` CLI |
| `l-mtr` (modify line 44) | add `robustness` and `counterfactual` to the host commands |
| `experiments/robustness/cases_v0.csv` (create) | the messy suite, gold labels |
| `experiments/robustness/doplan_eval_gold.csv` (create) | 90 held-out doPlan instructions, hand gold |
| `src/scenes/counterfactual.py` (create) | one-stage guides, open-loop fallback, run summary + overlay plot |
| `src/commands/counterfactual.py` (create) | `l-mtr counterfactual guides|open-loop|summary` |
| `tests/language/test_robustness.py`, `tests/scenes/test_counterfactual.py` (create) | unit tests |

---

### Task 1: Scorer core (load, interpreters, predict, accuracy)

**Files:** Create `src/language/robustness.py`; Test `tests/language/test_robustness.py`

- [ ] **Step 1: failing tests**

```python
import pandas as pd
import pytest

from language.robustness import CATEGORIES, accuracy_by, load_cases, predict, rules_interpreter


def _write(tmp_path, rows):
    p = tmp_path / 'c.csv'
    pd.DataFrame(rows, columns=['case_id', 'text', 'gold', 'category', 'base_id']).to_csv(p, index=False)
    return p


def test_load_cases_validates(tmp_path):
    ok = _write(tmp_path, [['a', 'turn left', 'turn_left', 'clean', 'b1']])
    assert len(load_cases(ok)) == 1
    with pytest.raises(ValueError, match='gold'):
        load_cases(_write(tmp_path, [['a', 'x', 'fly', 'clean', 'b1']]))
    with pytest.raises(ValueError, match='category'):
        load_cases(_write(tmp_path, [['a', 'x', 'stop', 'weird', 'b1']]))
    with pytest.raises(ValueError, match='duplicate'):
        load_cases(_write(tmp_path, [['a', 'x', 'stop', 'clean', 'b1'], ['a', 'y', 'stop', 'clean', 'b1']]))


def test_rules_interpreter_first_action_clause():
    p = rules_interpreter('please stop then turn left')
    assert max(p, key=p.get) == 'stop' and abs(sum(p.values()) - 1) < 1e-9


def test_predict_and_accuracy():
    cases = pd.DataFrame({'case_id': ['a', 'b', 'c'], 'text': ['turn left', 'turn right', 'banana'],
                          'gold': ['turn_left', 'turn_left', 'other'], 'category': ['clean', 'typo_asr', 'clean'],
                          'base_id': ['b1', 'b1', 'b2']})
    df = predict(cases, {'rules': rules_interpreter})
    assert list(df.correct) == [True, False, True]
    acc = accuracy_by(df, 'category')
    assert acc.loc['rules', 'clean'] == 1.0 and acc.loc['rules', 'typo_asr'] == 0.0
    assert 'clean' in CATEGORIES
```

- [ ] **Step 2:** `./l-mtr test tests/language/test_robustness.py` → FAIL (module missing).

- [ ] **Step 3: implementation**

```python
"""Robustness of the language -> action mapping (spec 2026-12-01).

An interpreter maps an instruction to a distribution over the action set (core.config.INTENTS). The v0
interpreters are the weak rules and the word2vec classifier trained on them; later interpreters (LLMs,
other encoders) are new callables scored on the same case files.

    ./l-mtr robustness --cases experiments/robustness/cases_v0.csv \
        --doplan experiments/robustness/doplan_eval_gold.csv --models outputs/doplan_scenes --out outputs/robustness
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from core.config import INTENTS
from language.text import first_action_clause, rule_intent, split_clauses

CATEGORIES = ('clean', 'filler', 'typo_asr', 'synonym', 'indirect', 'negation', 'multi_clause', 'landmark', 'no_action')
Interpreter = Callable[[str], dict]


def load_cases(path: Path, required=('case_id', 'text', 'gold')) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    bad = sorted(set(df.gold) - set(INTENTS))
    if bad:
        raise ValueError(f'{path}: gold labels not in the action set: {bad}')
    if 'category' in df.columns:
        badc = sorted(set(df.category) - set(CATEGORIES))
        if badc:
            raise ValueError(f'{path}: unknown category {badc}')
    dup = df.case_id[df.case_id.duplicated()].tolist()
    if dup:
        raise ValueError(f'{path}: duplicate case_id {dup[:5]}')
    return df


def _clause(text: str) -> str:
    return first_action_clause(split_clauses(text))


def rules_interpreter(text: str) -> dict:
    a = rule_intent(_clause(text))
    return {k: float(k == a) for k in INTENTS}


def word2vec_interpreter(models_dir: Path) -> Interpreter:
    import joblib
    from gensim.models import KeyedVectors
    from language.intent import predict_proba
    kv = KeyedVectors.load(str(Path(models_dir) / 'word2vec.kv'))
    clf = joblib.load(Path(models_dir) / 'intent_clf.joblib')
    return lambda text: predict_proba(clf, kv, _clause(text))


def predict(cases: pd.DataFrame, interpreters: dict[str, Interpreter]) -> pd.DataFrame:
    """Long table: one row per (case, interpreter) with pred, its probability and correct."""
    rows = []
    for name, fn in interpreters.items():
        for r in cases.itertuples(index=False):
            p = fn(r.text)
            pred = max(INTENTS, key=lambda k: p.get(k, 0.0))
            rows.append({**r._asdict(), 'interpreter': name, 'clause': _clause(r.text), 'pred': pred,
                         'p_pred': float(p.get(pred, 0.0)), 'correct': pred == r.gold})
    return pd.DataFrame(rows)


def accuracy_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """interpreter x value of `col`, mean accuracy; column 'all' is the overall accuracy."""
    t = df.pivot_table(index='interpreter', columns=col, values='correct', aggfunc='mean')
    order = [c for c in (CATEGORIES if col == 'category' else INTENTS if col == 'gold' else sorted(t.columns)) if c in t.columns]
    t = t[order]
    t['all'] = df.groupby('interpreter').correct.mean()
    return t.astype(float)


def confusion(df: pd.DataFrame, interpreter: str) -> np.ndarray:
    d = df[df.interpreter == interpreter]
    m = np.zeros((len(INTENTS), len(INTENTS)), dtype=int)
    for g, p in zip(d.gold, d.pred):
        m[INTENTS.index(g), INTENTS.index(p)] += 1
    return m
```

- [ ] **Step 4:** `./l-mtr test tests/language/test_robustness.py` → 3 passed.
- [ ] **Step 5:** commit only when the user asks (repo rule); otherwise leave staged-free.

### Task 2: Outputs (summary.md, heatmap, confusion plots) and the CLI

**Files:** Modify `src/language/robustness.py`; Create `src/commands/robustness.py`; Modify `l-mtr:44`; Test `tests/language/test_robustness.py`

- [ ] **Step 1: failing test**

```python
from language.robustness import write_outputs


def test_write_outputs(tmp_path):
    cases = pd.DataFrame({'case_id': ['a', 'b'], 'text': ['turn left', 'tern left'], 'gold': ['turn_left'] * 2,
                          'category': ['clean', 'typo_asr'], 'base_id': ['b1', 'b1']})
    suite = predict(cases, {'rules': rules_interpreter})
    write_outputs(suite, None, tmp_path)
    for f in ('predictions_suite.csv', 'summary.json', 'summary.md', 'heatmap.png', 'confusion_rules.png'):
        assert (tmp_path / f).exists()
    assert 'typo_asr' in (tmp_path / 'summary.md').read_text()
```

- [ ] **Step 2:** run → FAIL (`write_outputs` missing).

- [ ] **Step 3: implementation** (append to `robustness.py`)

```python
def _md_table(t: pd.DataFrame, fmt='{:.2f}') -> list[str]:
    cols = list(t.columns)
    out = ['| | ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * (len(cols) + 1)]
    for idx, row in t.iterrows():
        out.append(f'| {idx} | ' + ' | '.join('-' if pd.isna(v) else fmt.format(v) for v in row) + ' |')
    return out


def _heatmap(t: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.1 * len(t.columns) + 2, 0.7 * len(t) + 1.6))
    ax.imshow(t.to_numpy(dtype=float), cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(t.columns)), t.columns, rotation=30, ha='right')
    ax.set_yticks(range(len(t)), t.index)
    for i in range(len(t)):
        for j in range(len(t.columns)):
            v = t.iat[i, j]
            ax.text(j, i, '-' if pd.isna(v) else f'{v:.2f}', ha='center', va='center', fontsize=10)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _confusion_plot(m: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(m, cmap='Blues')
    ax.set_xticks(range(len(INTENTS)), INTENTS, rotation=35, ha='right')
    ax.set_yticks(range(len(INTENTS)), INTENTS)
    ax.set_xlabel('predicted')
    ax.set_ylabel('gold')
    for i in range(len(INTENTS)):
        for j in range(len(INTENTS)):
            if m[i, j]:
                ax.text(j, i, str(m[i, j]), ha='center', va='center', fontsize=9)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_outputs(suite: pd.DataFrame, doplan: pd.DataFrame | None, out: Path) -> dict:
    import json
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    suite.to_csv(out / 'predictions_suite.csv', index=False)
    by_cat, by_gold = accuracy_by(suite, 'category'), accuracy_by(suite, 'gold')
    summ = {'suite': {'n': int(suite.case_id.nunique()), 'by_category': by_cat.to_dict('index'),
                      'by_gold': by_gold.to_dict('index')}}
    lines = ['# Language -> action robustness (v0)', '',
             f'Suite: {summ["suite"]["n"]} cases. Accuracy = argmax action equals the gold action.', '',
             '## by messiness category', ''] + _md_table(by_cat) + ['', '## by gold action', ''] + _md_table(by_gold)
    _heatmap(by_cat, out / 'heatmap.png', 'accuracy by messiness category')
    for name in suite.interpreter.unique():
        _confusion_plot(confusion(suite, name), out / f'confusion_{name}.png', f'{name}: messy suite')
    if doplan is not None and len(doplan):
        doplan.to_csv(out / 'predictions_doplan.csv', index=False)
        by_city = accuracy_by(doplan, 'city')
        uniq = doplan.drop_duplicates(['interpreter', 'text'])
        uniq_acc = uniq.groupby('interpreter').correct.mean()
        summ['doplan'] = {'n': int(doplan.case_id.nunique()), 'n_unique_text': int(uniq.text.nunique()),
                          'by_city': by_city.to_dict('index'), 'unique_text_accuracy': uniq_acc.to_dict()}
        lines += ['', '## held-out doPlan instructions (hand gold), by city', '',
                  f'{summ["doplan"]["n"]} instructions, {summ["doplan"]["n_unique_text"]} distinct texts.', ''] \
            + _md_table(by_city) + ['', 'Accuracy over distinct texts: '
                                    + ', '.join(f'{k} {v:.2f}' for k, v in uniq_acc.items())]
        wrong = doplan[~doplan.correct].drop_duplicates(['interpreter', 'text'])
        lines += ['', '## held-out doPlan errors (distinct texts)', '']
        lines += [f'- {r.interpreter}: "{r.clause}" -> {r.pred} (gold {r.gold})' for r in wrong.itertuples()]
    wrong = suite[~suite.correct]
    lines += ['', '## suite errors', ''] + [f'- {r.interpreter} [{r.category}]: "{r.text}" -> {r.pred} (gold {r.gold})'
                                            for r in wrong.itertuples()]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(summ, indent=2, default=float), encoding='utf-8')
    return summ


def run(cases: Path, doplan: Path | None, models: Path, out: Path) -> dict:
    interps = {'rules': rules_interpreter, 'word2vec': word2vec_interpreter(models)}
    suite = predict(load_cases(cases), interps)
    dp = predict(load_cases(doplan), interps) if doplan else None
    summ = write_outputs(suite, dp, out)
    print((Path(out) / 'summary.md').read_text(encoding='utf-8'))
    return summ
```

`src/commands/robustness.py`:

```python
"""l-mtr robustness: the language -> action robustness suite and the held-out doPlan set (language.robustness)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from core import paths
from language import robustness


def main(argv=None) -> None:
    ap = opt.parser(robustness.__doc__)
    ap.add_argument('--cases', type=Path, default=paths.ROOT / 'experiments/robustness/cases_v0.csv')
    ap.add_argument('--doplan', type=Path, default=paths.ROOT / 'experiments/robustness/doplan_eval_gold.csv')
    ap.add_argument('--models', type=Path, default=paths.OUTPUTS / 'doplan_scenes', help='word2vec.kv and intent_clf.joblib')
    ap.add_argument('--out', type=Path, default=paths.OUTPUTS / 'robustness')
    a = ap.parse_args(argv)
    robustness.run(a.cases, a.doplan, a.models, a.out)


if __name__ == '__main__':
    main()
```

(Check `core.paths` for the names `ROOT` and `OUTPUTS`; use whatever the module defines.)

`l-mtr` line 44: append `robustness|counterfactual` to the host-command list.

- [ ] **Step 4:** `./l-mtr test language` → all pass.

### Task 3: The messy suite `experiments/robustness/cases_v0.csv`

- [ ] Write ~150 rows: for each of the 6 driving actions, 3 clean base instructions (`base_id` = `<action>_<n>`), each with one variant per category `filler, typo_asr, synonym, indirect, negation, multi_clause, landmark` (gold = the action the passenger wants first; negation = "don't X, <action>"; multi_clause = "<action phrase> then <other action>"), plus ~10 `no_action` rows with gold `other` ("what a nice day", "turn the music down", "is it going to rain"). `case_id` = `<base_id>_<category>`.
- [ ] `python3 -c "import sys; sys.path.insert(0,'src'); from language.robustness import load_cases; d=load_cases('experiments/robustness/cases_v0.csv'); print(len(d), d.category.value_counts().to_dict())"` → no error, every category present.

### Task 4: Held-out doPlan gold `experiments/robustness/doplan_eval_gold.csv`

- [ ] Script in the scratchpad: load `language.text.load_annotations`, keep `clip_id in EVAL_LOGS`, city from `data/nuplan/doplan_clip_inventory.csv` (column `city`; fall back to vehicle/date: `2021.10.11 veh-50` Singapore, `2021.08.17` Pittsburgh), write `case_id=annotation_id, clip_id, city, text, gold`.
- [ ] Gold rule: the first driving action the passenger asks for, read by a human. Default = the rule label; overrides where a reader disagrees (e.g. "Go straight through this intersection and make a left…" → `straight`; "Change to right line before the white van" → `lane_right`; "Pass this traffic light, then take a left" → `straight`; "Go past this light, and at the next light make a left" → `straight`; "Proceed past this traffic light and turn left…" → `straight`; "Drive through this light and turn left…" → `straight`; "let the 2 cars from behind pass you then…" → `stop`). Overrides listed explicitly in the script and in `experiments/robustness/README.md`.
- [ ] Validate with `load_cases` (category column absent is fine).

### Task 5: Run Experiment 1

- [ ] `./l-mtr robustness` → `outputs/robustness/{summary.md,summary.json,heatmap.png,confusion_rules.png,confusion_word2vec.png,predictions_*.csv}`. Read summary.md; note the clean→messy drop per category and the doPlan per-city / distinct-text accuracy.

### Task 6: Counterfactual Scene 7 (`src/scenes/counterfactual.py`)

**Files:** Create `src/scenes/counterfactual.py`, `src/commands/counterfactual.py`; Test `tests/scenes/test_counterfactual.py`

Instructions (`INSTRUCTIONS`): `straight` "Keep going straight in this lane.", `lane_left` "Change to the left lane.", `stop` "Slow down and stop.", `turn_left` "Take a left.", `lane_left_messy` "yo get over to the left lane real quick".

- [ ] **Step 1: failing tests**

```python
import pandas as pd

from scenes.counterfactual import follow_rate, one_stage_guide


def test_one_stage_guide_covers_scene():
    base = {'scene': 's7', 'scenario_id': 'x', 'stages': [{'kind': 'turn_right', 't_on': 0, 't_off': 5, 'trigger': ''}],
            'texts': {'turn_right': 'Take a right.'}}
    g = one_stage_guide(base, 'Take a left.')
    assert g['stages'] == [{'kind': 'cf', 't_on': -100.0, 't_off': 100.0, 'trigger': 'counterfactual'}]
    assert g['texts'] == {'cf': 'Take a left.'} and g['scenario_id'] == 'x'


def test_follow_rate_counts_gated_decisions():
    steps = pd.DataFrame({'intent': ['lane_left'] * 3, 'applied': [True, True, False],
                          'chosen_label': ['lane_left', 'straight', 'lane_left'],
                          'label_0': ['lane_left', 'straight', 'lane_left'], 'label_1': ['straight'] * 3,
                          'n_modes': [2, 2, 2]})
    r = follow_rate(steps)
    assert r['decisions'] == 2 and r['followed'] == 1 and r['offered'] == 1
```

`follow_rate`: over applied decisions: `followed` = chosen_label == intent (for `stop`: `chosen_stop` true); `offered` = decisions where any mode's label (or stop flag) matches the intent — the most following could achieve.

- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: implementation**

```python
"""Same scene, different instructions (spec 2026-12-01, experiment 2).

    ./l-mtr counterfactual guides  --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/counterfactual_scene7
    ./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes --guide outputs/counterfactual_scene7/guides/<name>.json \
        --arm loop --out outputs/counterfactual_scene7/<name>          (one per instruction; needs Docker)
    ./l-mtr counterfactual open-loop --scenarionet data/scenarionet/nuplan_scenes --out outputs/counterfactual_scene7   (no GPU)
    ./l-mtr counterfactual summary --out outputs/counterfactual_scene7
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import Config
from rerank.fusion import load_prediction
from scenario.lanes import LaneGraph, load_scenario

INSTRUCTIONS = {
    'straight': 'Keep going straight in this lane.',
    'lane_left': 'Change to the left lane.',
    'stop': 'Slow down and stop.',
    'turn_left': 'Take a left.',
    'lane_left_messy': 'yo get over to the left lane real quick',
}


def one_stage_guide(base: dict, text: str) -> dict:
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


def _matches(row, m: int | None, intent: str) -> bool:
    if intent == 'stop':
        return bool(row['chosen_stop'] if m is None else row.get(f'stop_{m}', False))
    return (row['chosen_label'] if m is None else row.get(f'label_{m}')) == intent


def follow_rate(steps: pd.DataFrame) -> dict:
    d = steps[steps.applied.astype(bool)]
    followed = offered = 0
    for _, r in d.iterrows():
        followed += _matches(r, None, r.intent)
        offered += any(_matches(r, m, r.intent) for m in range(int(r.n_modes)))
    return {'decisions': int(len(d)), 'followed': int(followed), 'offered': int(offered)}


def open_loop(scenarionet: Path, base_guide: Path, out: Path, step_from: int = 20, step_to: int = 120) -> None:
    """Fallback without the GPU: each instruction re-ranks the recorded-history predictions of the scene."""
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


def summarize(out: Path) -> pd.DataFrame:
    """One row per (mode, instruction): follow rate, offered rate; closed loop adds final speed and lateral offset."""
    out = Path(out)
    rows = []
    for mode, sub in (('closed_loop', '{name}/loop'), ('open_loop', 'open_loop/{name}')):
        for name, text in INSTRUCTIONS.items():
            f = out / sub.format(name=name) / 'steps.csv'
            if not f.exists():
                continue
            st = pd.read_csv(f)
            r = {'mode': mode, 'name': name, 'instruction': text, 'action': st.intent.dropna().iloc[0] if st.intent.notna().any() else None,
                 **follow_rate(st)}
            ego = f.parent / 'ego.csv'
            if ego.exists():
                e = pd.read_csv(ego)
                r['final_speed_mps'] = float(e.speed_mps.iloc[-1])
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'counterfactual.csv', index=False)
    return df
```

Plus `plot_paths(out, scenarionet, base_guide)`: one top-down figure, recorded ego path in grey, each closed-loop `ego.csv` (x, y) in its own colour with the instruction as legend, lanes from `scenario.lanes.draw_map`. (Only when closed-loop runs exist.)

`src/commands/counterfactual.py`: subcommands `guides --guide --out`, `open-loop --scenarionet --guide --out`, `summary --out [--scenarionet --guide for the plot]`.

- [ ] **Step 4:** `./l-mtr test scenes` → pass.

### Task 7: Run Experiment 2

- [ ] `./l-mtr counterfactual guides --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/counterfactual_scene7`
- [ ] `./l-mtr counterfactual open-loop --scenarionet data/scenarionet/nuplan_scenes --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json --out outputs/counterfactual_scene7` (always; it is the GPU-free baseline).
- [ ] If `docker version` works from WSL: for each of the 5 guides, `./l-mtr closed-loop run --scenarionet data/scenarionet/nuplan_scenes --guide outputs/counterfactual_scene7/guides/<name>.json --arm loop --horizon-s 12 --out outputs/counterfactual_scene7/<name>`; sequentially (one server each). Otherwise ask the user to start Docker Desktop with WSL integration for the distro.
- [ ] `./l-mtr counterfactual summary --out outputs/counterfactual_scene7 --scenarionet data/scenarionet/nuplan_scenes --guide outputs/doplan_scenes/scenes/scene7/scene7_guide.json`

### Task 8: Deck

- [ ] `Artifact quickstart intent=slides`; build ~10 slides per the spec's deck list, audience professor + TA, one message per slide, notes carry detail; figures: `outputs/robustness/heatmap.png`, a confusion plot, `outputs/counterfactual_scene7/paths.png` (or the open-loop follow table), `assets/media/system_overview.png`.
- [ ] Publish; give the user the link.
