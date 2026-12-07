import json
import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qwen4_logkv.sft_data import convert, candidates, prepare, REVISION, SUBSETS, SPLITS
from qwen4_logkv.settings import Settings
from qwen4_logkv.teacher_cache import encode_record


def message(role, text, channel=None):
    return {'role': role, 'channel': channel, 'content': [{'type': 'text', 'text': text}]}


def test_full_analysis_and_qwen_identity():
    raw = [{'role': 'system', 'content': [{'type': 'system_content',
        'model_identity': 'LLM-jp', 'reasoning_effort': 'Low'}]},
        message('user', 'first'), message('assistant', 'think1', 'analysis'),
        message('assistant', 'answer1', 'final'), message('user', 'next'),
        message('assistant', 'think2', 'analysis'), message('assistant', 'answer2', 'final')]
    output, metadata = convert(raw, 'low')
    assert [m['role'] for m in output] == ['user', 'assistant', 'user', 'assistant']
    assert [m['reasoning_content'] for m in output if m['role'] == 'assistant'] == ['think1', 'think2']
    assert metadata[0]['model_identity'] == 'LLM-jp'
    with pytest.raises(ValueError, match='incomplete'):
        convert(raw[:-1], 'low')
    with pytest.raises(ValueError, match='disagrees'):
        convert(raw, 'high')
    raw[1]['recipient'] = 'tool'
    with pytest.raises(ValueError, match='tool'):
        convert(raw, 'low')


def test_per_record_effort():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['reasoning_effort'] == 'high'
            assert kwargs['preserve_thinking']
            return [1, 2]
    record = {'messages': [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}],
              'reasoning_effort': 'high'}
    assert encode_record(record, Tokenizer(), 'low') == [1, 2]
    with pytest.raises(ValueError, match='effort'):
        encode_record(dict(record, reasoning_effort='medium'), Tokenizer(), 'high')


def test_row_sampling_provenance(tmp_path):
    files = []
    for file in range(2):
        path = tmp_path / f'{file}.parquet'
        pq.write_table(pa.table({'ID': [str(file * 7 + i) for i in range(7)],
                                'messages': ['[]'] * 7}), path, row_group_size=3)
        files.append(path)
    rows, total = candidates(files, 9, random.Random(42))
    assert total == 14 and len(rows) == 9 and len({r['ID'] for r, _, _ in rows}) == 9
    for row, path, index in rows:
        assert int(row['ID']) == int(path.stem) * 7 + index
    again, _ = candidates(files, 9, random.Random(42))
    assert rows == again


def test_prepare_balanced_complete_dataset(tmp_path, monkeypatch):
    source = tmp_path / REVISION
    for subset in SUBSETS:
        (source / subset).mkdir(parents=True)
        for split in SPLITS:
            raw = [message('user', subset + split), message('assistant', 'answer', 'final')]
            pq.write_table(pa.table({'ID': [subset + split], 'messages': [json.dumps(raw)]}),
                           source / subset / f'{split}-00000.parquet')
    class Tokenizer:
        def apply_chat_template(self, *a, **kw):
            return list(range(100))
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **kw: Tokenizer())
    settings = Settings({'DATASET_DIR': tmp_path / 'output', 'MODEL_DIR': tmp_path / 'models'},
                        'test/tiny', 'a' * 40)
    args = SimpleNamespace(source=source, output=settings.paths['DATASET_DIR'] / 'prepared',
                           samples=9, candidates_per_bucket=2, seed=42, max_length=4096)
    prepare(settings, args)
    manifest = json.loads((args.output / 'manifest.json').read_text())
    assert manifest['samples'] == 9 and manifest['turns'] == {'1': 9}
    assert manifest['reasoning_effort_map'] == {'low': 'low', 'medium': 'high', 'high': 'high'}
    assert len(manifest['source_files']) == 9 and len(manifest['buckets']) == 9
    assert not (args.output / 'incomplete.json').exists()
