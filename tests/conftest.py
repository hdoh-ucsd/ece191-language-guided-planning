"""pytest setup: `src` and `tests` on sys.path, as `l-mtr test` puts them, so `python3 -m pytest tests`
needs no install step; and the fixtures every area may use."""

import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
for _path in (_TESTS, _TESTS.parent / 'src'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from _fixtures import write_fake_prediction  # noqa: E402


@pytest.fixture
def fake_pred_dir(tmp_path):
    d = tmp_path / 'output_MTR'
    d.mkdir()
    write_fake_prediction(d / 'fake___ego___0___.pt')
    return d
