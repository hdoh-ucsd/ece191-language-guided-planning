"""l-mtr embedding: probe of the learned embedding space (language.embedding_space)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from language import embedding_space


def main(argv=None) -> None:
    ap = opt.parser(embedding_space.__doc__)
    opt.add_csv(ap)
    ap.add_argument('--kv', type=Path, required=True, help='word2vec.kv')
    ap.add_argument('--clf', type=Path, required=True, help='intent_clf.joblib')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    embedding_space.probe(a.csv, a.kv, a.clf, a.out_dir, a.seed)


if __name__ == '__main__':
    main()
