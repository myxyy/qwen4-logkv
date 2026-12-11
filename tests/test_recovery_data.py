import random

import pytest

from qwen4_logkv.recovery_data import select_records


def records():
    return [{'source_line': i * 10 + j, 'tokens': length, 'turns': 2 if j < multi else 1}
            for i, (length, multi) in enumerate([(300, 1), (800, 5), (1600, 5), (3800, 5)])
            for j in range(10)]


def test_length_and_turn_coverage_without_truncation():
    source = records()
    original = [dict(r) for r in source]
    kwargs = dict(seed=42, max_tokens=4096, length_buckets=[512, 1024, 2048, 4096], balance_turns=True)
    selected = select_records(source, 16, **kwargs)
    assert selected == select_records(source, 16, **kwargs)
    assert source == original
    assert len({r['source_line'] for r in selected}) == 16
    for length, expected_multi in [(300, 1), (800, 2), (1600, 2), (3800, 2)]:
        group = [r for r in selected if r['tokens'] == length]
        assert len(group) == 4
        assert sum(r['turns'] >= 2 for r in group) == expected_multi
        assert all(r in source for r in group)


def test_default_selection_preserves_old_shuffle():
    source = records()
    expected = [r for r in source if r['tokens'] <= 1024]
    random.Random(12).shuffle(expected)
    assert select_records(source, 5, seed=12, max_tokens=1024) == expected[:5]


@pytest.mark.parametrize('bounds,count,balance', [([1024, 512, 4096], 8, False),
    ([512, 512, 4096], 8, False), ([512, 1024], 8, False),
    ([512, 1024, 2048, 4096], 3, False), ([512, 1024, 2048, 4096], 44, False),
    (None, 8, True)])
def test_bad_or_insufficient_strata_are_rejected(bounds, count, balance):
    with pytest.raises(ValueError):
        select_records(records(), count, seed=1, max_tokens=4096,
                       length_buckets=bounds, balance_turns=balance)
