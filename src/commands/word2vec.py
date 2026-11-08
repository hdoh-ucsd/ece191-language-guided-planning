"""l-mtr word2vec: train skip-gram word2vec on the doPlan instructions (language.word2vec)."""
from __future__ import annotations

from pathlib import Path

from commands import options as opt
from language import word2vec


def main(argv=None) -> None:
    ap = opt.parser(word2vec.__doc__)
    opt.add_csv(ap)
    ap.add_argument('--out-dir', type=Path, required=True, help='where word2vec.kv and word2vec_report.md go')
    opt.add_exclude_log(ap)
    a = ap.parse_args(argv)
    word2vec.fit(a.csv, a.out_dir, a.exclude_log)


if __name__ == '__main__':
    main()
