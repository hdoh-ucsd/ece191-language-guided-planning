"""Chain text -> word2vec -> intent -> align -> rerank -> evaluate for one ScenarioNet database.

    ./l-mtr rerank --scenarionet data/scenarionet/nuplan_doplan --out outputs/doplan_lang

(--nuplan and --csv default to data/nuplan and the doPlan release CSV in it.) word2vec and the intent
classifier are trained once into --out and reused unless --retrain is given or --exclude-log changes
the hold-out set.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
from gensim.models import KeyedVectors

from language import intent as intent_mod
from language import word2vec
from scenario.align import (build_pairs, find_db, coverage_table, list_ego_predictions, load_lidar_frames, load_summary,
                    prediction_times, sanity_check)
from core.config import Config
from rerank.evaluate import add_errors, plot_examples, summarize, write_metrics
from language.intent import predict_proba
from scenario.lanes import LaneGraph, load_map_features
from rerank.fusion import one_hot, rerank_pairs
from language.text import load_annotations, rule_intent


def run(scenarionet: Path, nuplan: Path, csv: Path, out: Path, *, retrain: bool = False, no_pt: bool = False,
        lam: float | None = None, exclude_log=None, compat: str | None = None) -> dict:
    """The whole chain on one database; returns the metrics that are also written to <out>/metrics.json.
    `exclude_log` REPLACES config.EVAL_LOGS as the hold-out set when given (and forces retraining);
    `compat` ('map' or 'geometry') sets the compatibility source of every variant; `no_pt` skips the
    reranked_pt/ copies (tens of thousands of files on the real run)."""
    scenarionet, nuplan, csv, out = Path(scenarionet), Path(nuplan), Path(csv), Path(out)
    cfg = Config() if lam is None else replace(Config(), lam=lam)
    if compat:
        cfg = replace(cfg, compat_source=compat)
    out.mkdir(parents=True, exist_ok=True)
    kv_path, clf_path = out / 'word2vec.kv', out / 'intent_clf.joblib'
    retrain = retrain or bool(exclude_log)   # a changed hold-out set must never reuse stale vectors
    if retrain or not kv_path.exists():
        word2vec.fit(csv, out, exclude_log)
    if retrain or not clf_path.exists():
        intent_mod.fit(csv, kv_path, out, exclude_log)
    kv, clf = KeyedVectors.load(str(kv_path)), joblib.load(clf_path)

    instructions = load_annotations(csv)
    summary = load_summary(scenarionet)
    pt_dir = scenarionet / 'output_MTR'
    dbs = {log: find_db(nuplan, log) for log in sorted({m['log_name'] for m in summary.values()})}
    frames_by_log = {log: load_lidar_frames(db) for log, db in dbs.items()}
    preds = list_ego_predictions(pt_dir)
    n_preds = Counter(sid for _, sid, _ in preds)     # inference may have been capped to fewer scenarios
    checks = [sanity_check(frames_by_log[m['log_name']], m, pt_dir, cfg, predictions=preds)
              for sid, m in summary.items() if n_preds[sid] >= 2]
    if not checks:
        raise SystemExit(f'no scenario in {scenarionet} has two or more ego predictions in {pt_dir}')
    print(f'alignment check passed for {len(checks)} of {len(summary)} scenarios '
          f'({len(summary) - len(checks)} have no ego predictions); worst displacement error '
          f'{max(c["displacement_error_m"] for c in checks):.3f} m')

    times = prediction_times(preds, summary, frames_by_log, cfg)
    pairs = build_pairs(instructions, times, frames_by_log, cfg)
    pairs.to_csv(out / 'pairs.csv', index=False)
    cov = coverage_table(instructions, times, frames_by_log, cfg)
    cov.to_csv(out / 'coverage.csv', index=False)
    print(f'{len(preds)} ego predictions, {len(pairs)} pairs, {len(cov)} annotations on these logs; '
          f'median window coverage {cov.frac_covered.median():.2f}; '
          f'{int((cov.n_moments == 0).sum())} annotations without any prediction')
    if pairs.empty:
        raise SystemExit('no (prediction, annotation) pairs: output_MTR holds no ego predictions inside any window')

    graphs: dict[str, LaneGraph] = {}

    def graph_for(sid: str) -> LaneGraph:
        if sid not in graphs:
            if len(graphs) >= 2:
                graphs.pop(next(iter(graphs)))
            graphs[sid] = LaneGraph.from_map_features(load_map_features(scenarionet, sid))
        return graphs[sid]

    def clf_fn(c):
        return predict_proba(clf, kv, c)

    variants = {'classifier': (clf_fn, cfg, 'reranked.csv'),
                'rules_only': (lambda c: one_hot(rule_intent(c)), cfg, 'reranked_rules.csv')}
    if cfg.compat_source == 'map':      # the v1 geometric table as an ablation, same classifier
        variants['classifier_geometry'] = (clf_fn, replace(cfg, compat_source='geometry'), 'reranked_geometry.csv')
    metrics = {}
    manoeuvres: dict = {}        # lane labels per prediction, shared by the variants
    for name, (fn, vcfg, fname) in variants.items():
        is_main = name == 'classifier'
        df = rerank_pairs(pairs, pt_dir, vcfg, fn, (None if no_pt else out / 'reranked_pt') if is_main else None,
                          graph_for=graph_for, manoeuvre_cache=manoeuvres)
        df = add_errors(df, pt_dir, vcfg)
        df.to_csv(out / fname, index=False)
        metrics[name] = summarize(df, vcfg)
        if is_main:
            print(f'lane labels cover {metrics[name]["label_coverage"]:.3f} of (pair, mode) rows; '
                  f'{int(df.n_unlabelled.sum())} unlabelled modes over {len(df)} pairs')
            plot_examples(df, pt_dir, out / 'plots', vcfg)
    write_metrics(metrics, out, cfg)
    print((out / 'metrics.md').read_text(encoding='utf-8'))
    return metrics
