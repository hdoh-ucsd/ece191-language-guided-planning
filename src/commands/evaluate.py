"""l-mtr evaluate: metrics and example plots of one reranked.csv (`l-mtr rerank` does this itself)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from commands import options as opt
from core.config import Config
from rerank.evaluate import add_errors, plot_examples, summarize, write_metrics


def main(argv=None) -> None:
    ap = opt.parser(__doc__)
    ap.add_argument('--reranked', type=Path, required=True)
    ap.add_argument('--pt-dir', type=Path, required=True, help='the database\'s output_MTR/')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--label', default='classifier', help='the variant name in metrics.md')
    a = ap.parse_args(argv)
    cfg = Config()
    df = add_errors(pd.read_csv(a.reranked), a.pt_dir, cfg)
    metrics = {a.label: summarize(df, cfg)}
    write_metrics(metrics, a.out_dir, cfg)
    plot_examples(df, a.pt_dir, a.out_dir / 'plots', cfg)
    print((a.out_dir / 'metrics.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
