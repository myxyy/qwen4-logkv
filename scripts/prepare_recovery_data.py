"""Select complete train/heldout records for a bounded joint-recovery pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from qwen4_logkv.settings import load_settings
from qwen4_logkv.recovery_data import select_records


def main():
    settings = load_settings()
    from transformers import AutoTokenizer
    from qwen4_logkv.teacher_cache import encode_record
    from qwen4_logkv.training_runtime import _hash, _json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='Completed teacher feature directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-examples', type=int, default=128)
    p.add_argument('--validation-examples', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--positions', type=int, default=32)
    p.add_argument('--length-buckets', type=int, nargs='+',
                   help='upper token bounds; equal counts per bucket, ending at max-tokens')
    p.add_argument('--balance-turns', action='store_true',
                   help='target equal single/multi-turn counts within each length bucket')
    p.add_argument('--seed', type=int, default=20261209)
    args = p.parse_args()
    if not args.output.resolve().is_relative_to(settings.paths['DATASET_DIR']):
        raise ValueError('output must be under DATASET_DIR')
    if min(args.train_examples, args.validation_examples, args.max_tokens, args.positions) < 1:
        raise ValueError('Counts must be positive')
    manifest = json.loads((args.data / 'manifest.json').read_text())
    if (args.data / 'incomplete.json').exists() or manifest['revision'] != settings.model_revision:
        raise ValueError('Incomplete or wrong revision feature cache')
    source_path = Path(manifest['source'])
    if _hash(source_path) != manifest['source_sha256']:
        raise ValueError('Source hash mismatch')
    source = [json.loads(line) for line in source_path.read_text().splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(settings.model_path, trust_remote_code=True, local_files_only=True)
    selected = []
    for split, count in [('train', args.train_examples), ('validation', args.validation_examples)]:
        candidates = select_records([r for r in manifest['records'] if r['split'] == split], count,
            seed=args.seed, max_tokens=args.max_tokens, length_buckets=args.length_buckets,
            balance_turns=args.balance_turns)
        for r in candidates:
            ids = encode_record(source[r['source_line'] - 1], tokenizer, 'high')
            if len(ids) != r['tokens'] or hashlib.sha256(json.dumps(ids).encode()).hexdigest() != r['token_sha256']:
                raise ValueError('Source/token provenance mismatch')
            positions = sorted(random.Random(args.seed + r['source_line']).sample(
                range(len(ids) - 1), min(args.positions, len(ids) - 1)))
            selected.append({'source_line': r['source_line'], 'split': split, 'turns': r['turns'],
                             'input_ids': ids, 'positions': positions, 'token_sha256': r['token_sha256']})
    args.output.mkdir(parents=True, exist_ok=False)
    _json(args.output / 'manifest.json', {'format': 'qwen4-logkv-recovery-data-v1',
        'revision': settings.model_revision, 'model_id': settings.model_id,
        'source': str(source_path), 'source_sha256': _hash(source_path),
        'feature_manifest': str(args.data / 'manifest.json'),
        'feature_manifest_sha256': _hash(args.data / 'manifest.json'),
        'selection': dict(vars(args), data=str(args.data), output=str(args.output)),
        'loss_positions': 'uniform without replacement, all roles, excluding final token; no truncation',
        'records': selected})
    print(json.dumps({'output': str(args.output), 'records': len(selected),
                      'tokens': sum(len(r['input_ids']) for r in selected)}))


if __name__ == '__main__':
    main()
