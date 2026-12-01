"""Robustness of the language -> action mapping (spec 2026-12-01).

An interpreter maps an instruction to a distribution over the action set (core.config.INTENTS). The v0
interpreters are the weak rules and the word2vec classifier trained on them; later interpreters (LLMs,
other encoders) are new callables scored on the same case files.

    ./l-mtr robustness --cases experiments/robustness/cases_v0.csv \
        --doplan experiments/robustness/doplan_eval_gold.csv --models outputs/doplan_scenes --out outputs/robustness
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from core.config import INTENTS
from language.text import first_action_clause, rule_intent, split_clauses

CATEGORIES = ('clean', 'filler', 'typo_asr', 'synonym', 'indirect', 'negation', 'multi_clause', 'landmark', 'no_action')
Interpreter = Callable[[str], dict]


def load_cases(path: Path, required=('case_id', 'text', 'gold')) -> pd.DataFrame:
    """A case file, validated: gold in the action set, known categories, unique case ids."""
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
    """The rerank pipeline's classifier: mean word2vec of the first action clause -> logistic regression."""
    import joblib
    from gensim.models import KeyedVectors
    from language.intent import predict_proba
    kv = KeyedVectors.load(str(Path(models_dir) / 'word2vec.kv'))
    clf = joblib.load(Path(models_dir) / 'intent_clf.joblib')
    return lambda text: predict_proba(clf, kv, _clause(text))


def predict(cases: pd.DataFrame, interpreters: dict[str, Interpreter]) -> pd.DataFrame:
    """Long table: one row per (case, interpreter) with the clause read, pred, its probability and correct."""
    rows = []
    for name, fn in interpreters.items():
        for r in cases.to_dict('records'):
            p = fn(r['text'])
            pred = max(INTENTS, key=lambda k: p.get(k, 0.0))
            rows.append({**r, 'interpreter': name, 'clause': _clause(r['text']), 'pred': pred,
                         'p_pred': float(p.get(pred, 0.0)), 'correct': pred == r['gold']})
    return pd.DataFrame(rows)


def accuracy_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """interpreter x value of `col`, mean accuracy; column 'all' is the overall accuracy."""
    t = df.pivot_table(index='interpreter', columns=col, values='correct', aggfunc='mean')
    known = CATEGORIES if col == 'category' else INTENTS if col == 'gold' else sorted(t.columns)
    t = t[[c for c in known if c in t.columns]].copy()
    t['all'] = df.groupby('interpreter').correct.mean()
    return t.astype(float)


def confusion(df: pd.DataFrame, interpreter: str) -> np.ndarray:
    d = df[df.interpreter == interpreter]
    m = np.zeros((len(INTENTS), len(INTENTS)), dtype=int)
    for g, p in zip(d.gold, d.pred):
        m[INTENTS.index(g), INTENTS.index(p)] += 1
    return m


# ---------------------------------------------------------------- outputs

def _md_table(t: pd.DataFrame, fmt='{:.2f}') -> list[str]:
    cols = list(t.columns)
    out = ['| | ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * (len(cols) + 1)]
    for idx, row in t.iterrows():
        out.append(f'| {idx} | ' + ' | '.join('-' if pd.isna(v) else fmt.format(v) for v in row) + ' |')
    return out


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _heatmap(t: pd.DataFrame, path: Path, title: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.1 * len(t.columns) + 2, 0.7 * len(t) + 1.8))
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
    plt = _plt()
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
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    suite.to_csv(out / 'predictions_suite.csv', index=False)
    by_cat, by_gold = accuracy_by(suite, 'category'), accuracy_by(suite, 'gold')
    summ = {'suite': {'n': int(suite.case_id.nunique()), 'by_category': by_cat.to_dict('index'),
                      'by_gold': by_gold.to_dict('index')}}
    lines = ['# Language -> action robustness (v0)', '',
             f'Suite: {summ["suite"]["n"]} cases. Accuracy = the argmax action equals the gold action.', '',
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
