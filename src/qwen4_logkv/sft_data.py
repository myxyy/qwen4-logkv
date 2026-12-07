"""Prepare complete Qwen conversations from locally pinned public SFT parquet."""
import argparse
from bisect import bisect_left
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess

from .settings import PROJECT_ROOT
from .teacher_cache import encode_record
from .training_runtime import _hash, _json

REVISION = 'cb4210190af6a0000fd91cb5bb8361ad6d6ade01'
SUBSETS = ('llmjp_magpie_sft_v1.0', 'logical_math_coding_wizard8x22b', 'llmjp_extraction_wiki_ja_v0.3')
SPLITS = ('reasoning_low', 'reasoning_medium', 'reasoning_high')
EFFORT_MAP = {'low': 'low', 'medium': 'high', 'high': 'high'}


def convert(messages, effort):
    """Map separate analysis/final messages into Qwen's reasoning_content field."""
    result, analysis, metadata = [], None, []
    expected = 'user'
    for message in messages:
        if message.get('recipient') or message.get('tool_calls') or message.get('name'):
            raise ValueError('tool or named message')
        role, channel = message['role'], message.get('channel')
        content = message['content']
        if not isinstance(content, list):
            raise ValueError('unsupported content')
        text = []
        for part in content:
            if isinstance(part, str):
                text.append(part)
            elif part.get('type') == 'text' and isinstance(part.get('text'), str):
                text.append(part['text'])
            elif role == 'system' and part.get('type') == 'system_content':
                # Retain provenance, not LLM-jp's identity/date/token protocol in Qwen's prompt.
                metadata.append(part)
                if part.get('reasoning_effort', effort).lower() != effort:
                    raise ValueError('reasoning effort disagrees with source split')
            else:
                raise ValueError('unsupported modality')
        text = ''.join(text)
        if role in ('system', 'developer'):
            if result or analysis is not None or channel is not None:
                raise ValueError('noninitial system instruction')
            if text.strip():
                result.append({'role': 'system', 'content': text})
        elif role == 'user' and channel is None and expected == 'user' and analysis is None:
            if not text.strip():
                raise ValueError('empty user')
            result.append({'role': 'user', 'content': text})
            expected = 'assistant'
        elif role == 'assistant' and expected == 'assistant':
            if channel == 'analysis' and analysis is None:
                analysis = text
            elif channel in (None, 'final') and text.strip():
                response = {'role': 'assistant', 'content': text}
                if analysis is not None:
                    response['reasoning_content'] = analysis
                result.append(response)
                analysis, expected = None, 'user'
            else:
                raise ValueError('unsupported assistant sequence')
        else:
            raise ValueError('unsupported role/channel/order')
    if not result or result[-1]['role'] != 'assistant' or analysis is not None:
        raise ValueError('incomplete conversation')
    return result, metadata


def candidates(files, count, rng):
    """Uniform source-row sampling before filtering, independent of parquet order."""
    import pyarrow.parquet as pq
    readers = [pq.ParquetFile(p) for p in files]
    total = sum(r.metadata.num_rows for r in readers)
    chosen = sorted(rng.sample(range(total), min(count, total)))
    rows, offset = [], 0
    for path, reader in zip(files, readers):
        file_start = offset
        for group in range(reader.num_row_groups):
            n = reader.metadata.row_group(group).num_rows
            indices = chosen[bisect_left(chosen, offset):bisect_left(chosen, offset + n)]
            if indices:
                batch = reader.read_row_group(group, columns=['ID', 'messages']).take(
                    [i - offset for i in indices]).to_pylist()
                rows.extend((row, path, index - file_start) for row, index in zip(batch, indices))
            offset += n
    rng.shuffle(rows)
    return rows, total


def prepare(settings, args):
    from transformers import AutoTokenizer
    if args.source.name != REVISION:
        raise ValueError('Expected the pinned dataset revision directory')
    if not args.output.resolve().is_relative_to(settings.paths['DATASET_DIR']):
        raise ValueError('output must be under DATASET_DIR')
    if args.samples < 9 or args.candidates_per_bucket < args.samples // 9 + 1:
        raise ValueError('Need at least nine samples and sufficient candidates per bucket')
    tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True, trust_remote_code=True)
    args.output.mkdir(parents=True, exist_ok=False)
    _json(args.output / 'incomplete.json', {'stage': 'selecting'})
    rng = random.Random(args.seed)
    selected, seen, sources, buckets = [], set(), {}, []
    for bucket, (subset, split) in enumerate((s, p) for s in SUBSETS for p in SPLITS):
        quota = args.samples // 9 + int(bucket < args.samples % 9)
        files = sorted((args.source / subset).glob(f'{split}-*.parquet'))
        if not files:
            raise ValueError(f'Missing source bucket: {subset}/{split}')
        for path in files:
            sources[str(path.relative_to(args.source))] = {'sha256': _hash(path), 'bytes': path.stat().st_size}
        rows, population = candidates(files, args.candidates_per_bucket, rng)
        accepted, rejected = [], Counter()
        for row, path, index in rows:
            try:
                messages, metadata = convert(json.loads(row['messages']), split.removeprefix('reasoning_'))
                group = hashlib.sha256(next(m['content'] for m in messages if m['role'] == 'user').encode()).hexdigest()
                if group in seen:
                    rejected['duplicate_first_prompt'] += 1
                    continue
                record = {'messages': messages, 'reasoning_effort': EFFORT_MAP[split.removeprefix('reasoning_')],
                    'group_hash': group, 'provenance': {'subset': subset, 'split': split, 'id': row['ID'],
                        'source_reasoning_effort': split.removeprefix('reasoning_'),
                        'file': str(path.relative_to(args.source)), 'row': index,
                        'source_system_metadata': metadata}}
            except (ValueError, KeyError, TypeError) as exc:
                rejected[str(exc)] += 1
                continue
            # Template/configuration failures must abort, not silently reject a whole split.
            ids = encode_record(record, tokenizer, record['reasoning_effort'])
            if not 64 <= len(ids) <= args.max_length:
                rejected['length'] += 1
                continue
            seen.add(group)
            record['provenance']['qwen_tokens'] = len(ids)
            accepted.append(record)
            if len(accepted) == quota:
                break
        if len(accepted) != quota:
            raise ValueError(f'Insufficient eligible records in {subset}/{split}: {len(accepted)}/{quota}')
        selected.extend(accepted)
        buckets.append({'subset': subset, 'split': split, 'population': population,
                        'sampled_candidates': len(rows), 'accepted': len(accepted), 'rejected': dict(rejected)})
        print(json.dumps(buckets[-1]), flush=True)
    rng.shuffle(selected)
    output = args.output / 'conversations.jsonl'
    with output.open('x') as f:
        for record in selected:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    turns = Counter(sum(m['role'] == 'assistant' for m in r['messages']) for r in selected)
    manifest = {'dataset_id': 'llm-jp/llm-jp-4.1-thinking-sft-data', 'source_revision': REVISION,
                'model_id': settings.model_id, 'model_revision': settings.model_revision,
                'seed': args.seed, 'samples': len(selected), 'max_length': args.max_length,
                'sampling': 'balanced nine buckets; uniform candidate rows; filter then accept in shuffled order',
                'min_length': 64, 'truncate': False, 'preserve_thinking': True, 'reasoning_effort_map': EFFORT_MAP,
                'system_metadata_policy': 'do not inject LLM-jp identity/date/channel settings into Qwen template',
                'source_files': sources, 'buckets': buckets, 'turns': dict(turns),
                'total_tokens': sum(r['provenance']['qwen_tokens'] for r in selected),
                'input_sha256': _hash(output),
                'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip()}
    _json(args.output / 'manifest.json', manifest)
    (args.output / 'incomplete.json').unlink()
    print(json.dumps({'completed': str(output), 'samples': len(selected), 'turns': dict(turns),
                      'total_tokens': manifest['total_tokens']}), flush=True)


def main():
    from .settings import load_settings
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=int, default=10000)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--candidates-per-bucket', type=int, default=20000)
    p.add_argument('--seed', type=int, default=20261207)
    prepare(settings, p.parse_args())
