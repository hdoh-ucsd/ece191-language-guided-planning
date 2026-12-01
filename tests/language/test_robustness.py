import pandas as pd
import pytest

from language.robustness import CATEGORIES, accuracy_by, load_cases, predict, rules_interpreter, write_outputs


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


def test_write_outputs(tmp_path):
    cases = pd.DataFrame({'case_id': ['a', 'b'], 'text': ['turn left', 'tern left'], 'gold': ['turn_left'] * 2,
                          'category': ['clean', 'typo_asr'], 'base_id': ['b1', 'b1']})
    suite = predict(cases, {'rules': rules_interpreter})
    write_outputs(suite, None, tmp_path)
    for f in ('predictions_suite.csv', 'summary.json', 'summary.md', 'heatmap.png', 'confusion_rules.png'):
        assert (tmp_path / f).exists()
    assert 'typo_asr' in (tmp_path / 'summary.md').read_text()
