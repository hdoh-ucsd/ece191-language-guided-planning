"""l-mtr intent: the intent classifier on mean word2vec vectors, with its cross-validation report (language.intent)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from language import intent


def main(argv=None) -> None:
    ap = opt.parser(intent.__doc__)
    opt.add_csv(ap)
    ap.add_argument('--kv', type=Path, required=True, help='word2vec.kv from `l-mtr word2vec`')
    ap.add_argument('--out-dir', type=Path, required=True, help='where intent_clf.joblib, intent_cv.json and intent_report.md go')
    opt.add_exclude_log(ap)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    intent.fit(a.csv, a.kv, a.out_dir, a.exclude_log, a.seed)


if __name__ == '__main__':
    main()
