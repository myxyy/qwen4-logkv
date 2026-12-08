"""Layer-wise teacher feature extraction for unpadded, complete text examples."""
import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import time

from .training_runtime import _hash, _json
from .settings import PROJECT_ROOT


def encode_record(record, tokenizer, reasoning_effort):
    reasoning_effort = record.get('reasoning_effort', reasoning_effort)
    if reasoning_effort not in ('low', 'high', 'xhigh', 'off'):
        raise ValueError('unsupported reasoning effort')
    if isinstance(record.get('text'), str) and set(record) == {'text'}:
        if not record['text'].strip():
            raise ValueError('empty text')
        return tokenizer.encode(record['text'])
    messages = record.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('expected text or complete messages')
    expected = 'user'
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) - {'role', 'content', 'reasoning_content'}:
            raise ValueError('unsupported message fields')
        if not isinstance(message.get('content'), str):
            raise ValueError('text-only messages required')
        if 'reasoning_content' in message and (
                message.get('role') != 'assistant' or not isinstance(message['reasoning_content'], str)):
            raise ValueError('unsupported reasoning content')
        role = message.get('role')
        if i == 0 and role == 'system':
            continue
        if role != expected:
            raise ValueError('incomplete or unsupported conversation')
        expected = 'assistant' if role == 'user' else 'user'
    if messages[-1]['role'] != 'assistant':
        raise ValueError('conversation must end with an assistant response')
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
        reasoning_effort=reasoning_effort, preserve_thinking=True)


def _save_tensor(path, value):
    import torch
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def tokenize_records(args, tokenizer, scratch):
    import torch
    records, rejected, seen = [], Counter(), set()
    source_hash = _hash(args.input)
    with args.input.open() as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError('expected JSON object')
                ids = encode_record(raw, tokenizer, args.reasoning_effort)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Invalid record at line {line_no}: {exc}') from exc
            if not 2 <= len(ids) <= args.max_length:
                rejected['length'] += 1
                continue
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            if digest in seen:
                rejected['duplicate'] += 1
                continue
            seen.add(digest)
            group = raw.get('group_hash', digest)
            if not isinstance(group, str) or not re.fullmatch('[0-9a-f]{64}', group):
                raise ValueError('group_hash must be a SHA-256 hex digest')
            split = 'validation' if int(group[:8], 16) / 2**32 < args.validation_fraction else 'train'
            path = f'{len(records):08d}.pt'
            _save_tensor(scratch / path, {'input_ids': torch.tensor([ids], dtype=torch.long)})
            records.append({'path': path, 'tokens': len(ids), 'split': split, 'source_line': line_no,
                            'token_sha256': digest, 'group_hash': group,
                            'reasoning_effort': raw.get('reasoning_effort', args.reasoning_effort),
                            'provenance': raw.get('provenance', {}),
                            'turns': sum(m.get('role') == 'assistant'
                                for m in raw.get('messages', []))})
            if args.max_samples is not None and len(records) >= args.max_samples:
                break
    if not records:
        raise ValueError('No accepted examples; incomplete cache retained for inspection')
    if _hash(args.input) != source_hash:
        raise ValueError('Input changed during tokenization')
    return records, rejected, source_hash


def build_cache(settings, args):
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    from .weights import WeightReader, PREFIX

    output = args.output.resolve()
    if not output.is_relative_to(settings.paths['DATASET_DIR']):
        raise ValueError('output must be under DATASET_DIR')
    if args.max_length < 2 or args.max_samples is not None and args.max_samples < 1:
        raise ValueError('positive max-samples and max-length >= 2 required')
    if not 0 <= args.validation_fraction < 1:
        raise ValueError('validation-fraction must be in [0, 1)')
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' and args.precision == 'bf16' else torch.float32
    reader = WeightReader(settings.model_path)
    reader.check_layer(args.layer)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True, trust_remote_code=True)
    output.mkdir(parents=True, exist_ok=False)
    scratch = output / 'working'
    scratch.mkdir()
    _json(output / 'incomplete.json', {'stage': 'tokenize', 'source': str(args.input.resolve())})
    records, rejected, source_hash = tokenize_records(args, tokenizer, scratch)
    tokens = sum(r['tokens'] for r in records)
    # Intermediate four-stream states dominate disk. Include final X/Y features and headroom.
    estimate = tokens * reader.config.hidden_size * (reader.config.hc_count + 2) * dtype.itemsize * 1.2
    if shutil.disk_usage(output).free < estimate:
        raise ValueError(f'Insufficient disk: estimated feature workspace {estimate / 2**30:.1f} GiB')
    print(json.dumps({'stage': 'embedding', 'samples': len(records), 'tokens': tokens,
                      'estimated_workspace_gib': estimate / 2**30}), flush=True)
    started = time.monotonic()
    with torch.inference_mode():
        embedding = reader.tensor(PREFIX + 'embed_tokens.weight')  # CPU mmap
        for record in records:
            path = scratch / record['path']
            data = torch.load(path, weights_only=True)
            hidden = torch.nn.functional.embedding(data['input_ids'], embedding).to(dtype)
            data['hidden'] = hidden.repeat(1, 1, reader.config.hc_count)
            _save_tensor(path, data)
            done = int(record['path'].split('.')[0]) + 1
            if done % 50 == 0 or done == len(records):
                progress = {'stage': 'embedding', 'samples': done, 'total_samples': len(records),
                            'elapsed_seconds': time.monotonic() - started}
                _json(output / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
        del embedding
        rotary = Qwen4MoeTextRotaryEmbedding(reader.config).to(device)
        for layer_idx in range(args.layer + 1):
            _json(output / 'incomplete.json', {'stage': 'teacher', 'layer': layer_idx})
            print(json.dumps({'stage': 'load_layer', 'layer': layer_idx}), flush=True)
            layer = reader.decoder(layer_idx, device=device, dtype=dtype)
            for i, record in enumerate(records):
                path = scratch / record['path']
                data = torch.load(path, weights_only=True)
                hidden = data['hidden'].to(device)
                ids = data['input_ids'].to(device)
                positions = torch.arange(ids.shape[1], device=device).view(1, 1, -1)
                rope = rotary(hidden, positions)
                mask = torch.arange(ids.shape[1] + 1, device=device).unsqueeze(0)
                if layer_idx == args.layer:
                    if layer.ple is not None:
                        hidden = hidden + layer.ple(hidden, ids, None)
                    x, _, _ = layer.attn_hyper_connection(hidden)
                    y = layer.self_attn(x, rope, attention_mask=mask)[0]
                    if not all(torch.isfinite(t).all() for t in (x, y)):
                        raise ValueError('Nonfinite teacher features')
                    final = output / record['path']
                    _save_tensor(final, {'hidden_states': x.cpu(), 'target': y.cpu(),
                                        'cos': rope[0].cpu(), 'sin': rope[1].cpu()})
                    record['sha256'] = _hash(final)
                else:
                    data['hidden'] = layer(hidden, rope, attention_mask=mask, cache=None,
                                           ple_input_ids=ids).cpu()
                    _save_tensor(path, data)
                if (i + 1) % 50 == 0 or i + 1 == len(records):
                    progress = {'stage': 'teacher', 'layer': layer_idx, 'samples': i + 1,
                                'total_samples': len(records),
                                'elapsed_seconds': time.monotonic() - started}
                    _json(output / 'progress.json', progress)
                    print(json.dumps(progress), flush=True)
            del layer
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    manifest = {'format': 'qwen4-logkv-attention-cache-v1', 'model_id': settings.model_id,
                'revision': settings.model_revision, 'layer': args.layer,
                'source': str(args.input.resolve()), 'source_sha256': source_hash,
                'config_sha256': _hash(settings.model_path / 'config.json'),
                'weight_index_sha256': _hash(settings.model_path / 'model.safetensors.index.json'),
                'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                       cwd=PROJECT_ROOT, text=True).strip(),
                'dtype': str(dtype), 'max_length': args.max_length, 'max_samples': args.max_samples,
                'reasoning_effort': args.reasoning_effort, 'preserve_thinking': True,
                'reasoning_effort_counts': dict(Counter(r['reasoning_effort'] for r in records)),
                'validation_fraction': args.validation_fraction, 'rejected': dict(rejected),
                'records': records}
    _json(output / 'manifest.json', manifest)
    shutil.rmtree(scratch)
    (output / 'incomplete.json').unlink()
    _json(output / 'progress.json', {'stage': 'completed', 'samples': len(records),
                                    'elapsed_seconds': time.monotonic() - started})
    print(f'Completed teacher cache: {output}', flush=True)
    return manifest


def main():
    from .settings import load_settings
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='JSONL: complete messages or text')
    parser.add_argument('--output', type=Path, required=True)
    layers = parser.add_mutually_exclusive_group()
    layers.add_argument('--layer', type=int, default=3, help='zero-based QSA layer (legacy layout)')
    layers.add_argument('--layers', type=int, nargs='+', help='QSA layers extracted in one teacher pass')
    parser.add_argument('--layer-group-size', type=int, default=4, help='resident blocks for --layers')
    parser.add_argument('--resume-boundary', type=Path, help='completed grouped extraction boundary; new output required')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16', help='CPU always uses fp32')
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--validation-fraction', type=float, default=0.05)
    parser.add_argument('--reasoning-effort', choices=['low', 'high', 'xhigh', 'off'], default='high')
    args = parser.parse_args()
    if args.layers:
        from .grouped_teacher_cache import build_grouped_cache
        build_grouped_cache(settings, args)
    elif args.resume_boundary:
        parser.error('--resume-boundary requires --layers')
    else:
        build_cache(settings, args)
