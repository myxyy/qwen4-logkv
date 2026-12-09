"""Finite, matched local and cumulative QSA validation (not training)."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from qwen4_logkv.settings import load_settings, PROJECT_ROOT

settings = load_settings()

import torch
from transformers import AutoTokenizer
from qwen4_logkv.full_inference import FullTextInference
from qwen4_logkv.teacher_cache import encode_record
from qwen4_logkv.training_runtime import _hash, _json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--previous-checkpoint', type=Path, action='append', default=[],
                   help='earlier trained QSA; adds previous-only and combined comparisons')
    p.add_argument('--recovery-checkpoint', type=Path,
                   help='joint checkpoint; compares native, combined initial and recovered')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--expert-cache-gib', type=float, default=6)
    p.add_argument('--max-new-tokens', type=int, default=96)
    p.add_argument('--prefix-examples', type=int, default=4)
    p.add_argument('--prefix-max-tokens', type=int, default=512)
    p.add_argument('--long-prefix-examples', type=int, default=0)
    p.add_argument('--long-prefix-min-tokens', type=int, default=3584)
    p.add_argument('--local-validation', action='store_true')
    args = p.parse_args()
    if not args.output.resolve().is_relative_to(settings.paths['LOG_DIR']):
        p.error('output must be under LOG_DIR')
    if min(args.max_new_tokens, args.prefix_examples, args.prefix_max_tokens) < 1:
        p.error('positive limits required')
    if args.long_prefix_examples < 0 or args.long_prefix_min_tokens < 1:
        p.error('nonnegative long example count and positive length required')
    args.output.mkdir(parents=True, exist_ok=False)
    def emit(event):
        value = {'time_unix': time.time(), **event}
        with (args.output / 'events.jsonl').open('a') as f:
            f.write(json.dumps(value, ensure_ascii=False) + '\n')
        print(json.dumps(value, ensure_ascii=False), flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = {'arguments': {k: [str(x) for x in v] if isinstance(v, list)
                             else str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'model_id': settings.model_id, 'revision': settings.model_revision,
        'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
        'code_sha256': {str(f.relative_to(PROJECT_ROOT)): _hash(f) for f in
                       list((PROJECT_ROOT / 'src/qwen4_logkv').glob('*.py')) + [Path(__file__).resolve()]},
        'torch': torch.__version__, 'dtype': 'float32', 'tf32': False,
        'routing': 'actual student top-k; router/experts frozen',
        'sampling': 'greedy', 'reasoning_effort': 'off',
        'dialogue_history': 'official template, re-prefill each short turn',
        'data_manifest_sha256': _hash(args.data / 'manifest.json')}
    _json(args.output / 'metadata.json', metadata)
    manifest = json.loads((args.data / 'manifest.json').read_text())
    if manifest['model_id'] != settings.model_id or manifest['revision'] != settings.model_revision:
        raise ValueError('Feature cache model/revision mismatch')
    if (args.data / 'incomplete.json').exists():
        raise ValueError('Incomplete feature cache')
    tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True, trust_remote_code=True)
    engine = FullTextInference(settings.model_path, checkpoint=args.checkpoint, layer=manifest['layer'],
        previous_checkpoints=args.previous_checkpoint,
        recovery_checkpoint=args.recovery_checkpoint,
        device=args.device, expert_cache_gib=args.expert_cache_gib, progress=emit)
    modes = ['base', 'untrained', 'distilled'] + (['previous', 'combined'] if args.previous_checkpoint else [])
    if args.recovery_checkpoint:
        modes = ['base', 'combined' if args.previous_checkpoint else 'distilled', 'recovered']
        _json(args.output / 'recovery-checkpoint.json', engine.recovery_metadata)
    _json(args.output / 'checkpoint.json', engine.checkpoint_metadata)
    _json(args.output / 'previous-checkpoints.json', engine.previous_metadata)
    emit({'event': 'loaded', 'allocated_gib': torch.cuda.memory_allocated(args.device) / 2**30})
    records = [r for r in manifest['records'] if r['split'] == 'validation']
    if args.local_validation:
        totals = {mode: {'squared': 0., 'energy': 0., 'count': 0} for mode in ('untrained', 'distilled')}
        with torch.inference_mode():
            for i, record in enumerate(records):
                path = args.data / record['path']
                if _hash(path) != record['sha256']:
                    raise ValueError('Feature hash mismatch')
                data = torch.load(path, map_location=args.device, weights_only=True)
                x, target = data['hidden_states'].float(), data['target'].float()
                rope = (data['cos'].float(), data['sin'].float())
                for mode in totals:
                    output = getattr(engine, mode).adapter(x, rope).float()
                    totals[mode]['squared'] += (output - target).square().sum().item()
                    totals[mode]['energy'] += target.square().sum().item()
                    totals[mode]['count'] += target.numel()
                if (i + 1) % 25 == 0:
                    emit({'event': 'local_progress', 'examples': i + 1})
        for mode, sums in totals.items():
            emit({'event': 'local_validation', 'mode': mode, 'examples': len(records),
                'mse': sums['squared'] / sums['count'],
                'relative_mse': sums['squared'] / max(sums['energy'], sums['count'] * 1e-8)})
        del data, x, target, output

    eligible = [r for r in records if r['tokens'] <= args.prefix_max_tokens]
    # First eligible per subset/turn-count, then fill in source order. No quality selection.
    selected, groups = [], set()
    for r in eligible:
        key = (r['provenance']['subset'], r['turns'])
        if key not in groups:
            selected.append(r)
            groups.add(key)
    selected = (selected + [r for r in eligible if r not in selected])[:args.prefix_examples]
    long_records = [r for r in records if args.long_prefix_min_tokens <= r['tokens'] <= 4096
                    and r['turns'] >= 2 and r not in selected][:args.long_prefix_examples]
    if len(long_records) != args.long_prefix_examples:
        raise ValueError('Not enough eligible long multi-turn validation examples')
    selected += long_records
    wanted = {r['source_line'] for r in selected}
    with Path(manifest['source']).open() as f:
        source = {i: json.loads(line) for i, line in enumerate(f, 1) if i in wanted}
    comparisons = []
    for record in selected:
        ids = encode_record(source[record['source_line']], tokenizer, 'high')
        if len(ids) != record['tokens']:
            raise ValueError('Tokenizer/source provenance mismatch')
        import hashlib
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != record['token_sha256']:
            raise ValueError('Token hash mismatch')
        item = {'record': record, 'input_ids': ids, 'results': {},
                'group': 'long' if record in long_records else 'short'}
        reference_logits = reference_trace = None
        for mode in modes:
            engine.set_mode(mode)
            tick = time.monotonic()
            logits, trace = engine.forward_tokens(torch.tensor([ids]), logits_to_keep=32, trace=True)
            logits = logits.cpu()
            if mode == 'base':
                reference_logits, reference_trace = logits, trace
                continue
            teacher_logp, student_logp = reference_logits.log_softmax(-1), logits.log_softmax(-1)
            routing = []
            for layer, teacher in reference_trace['routers'].items():
                student = trace['routers'][layer]
                overlap = (teacher['indices'][..., None] == student['indices'][:, None, :]).any(-1).float().mean()
                routing.append({'layer': layer, 'topk_overlap': overlap.item(),
                    'input_relative_mse': ((teacher['input'] - student['input']).square().sum()
                                          / teacher['input'].square().sum().clamp_min(1e-8)).item()})
            result = {'kl_teacher_student_last32': (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1).mean().item(),
                'top1_agreement_last32': (reference_logits.argmax(-1) == logits.argmax(-1)).float().mean().item(),
                'attention_relative_mse': ((trace['attention'] - reference_trace['attention']).square().sum()
                                         / reference_trace['attention'].square().sum().clamp_min(1e-8)).item(),
                'routing': routing, 'seconds': time.monotonic() - tick}
            item['results'][mode] = result
            emit({'event': 'prefix_comparison', 'mode': mode, 'source_line': record['source_line'], **result})
        comparisons.append(item)
        _json(args.output / 'prefix-comparisons.json', comparisons)

    prompts = [
        ('arithmetic', ['17 + 28 はいくつですか。答えの数字だけを書いてください。']),
        ('format', ['赤、青、緑の3色を、この順番でJSONの配列として出力してください。説明は不要です。']),
        ('dialogue', ['今日は雨で家にいます。家で気分転換する方法を、短い箇条書きで2つ教えてください。',
                      'ありがとう。今度は晴れた日に、外でできることを1つだけ、短く提案してください。']),
    ]
    eos = set(json.loads((settings.model_path / 'generation_config.json').read_text())['eos_token_id'])
    generations = []
    for mode in modes:
        engine.set_mode(mode)
        for name, questions in prompts:
            messages = []
            for turn, question in enumerate(questions, 1):
                messages.append({'role': 'user', 'content': question})
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    reasoning_effort='off', preserve_thinking=False)
                state = engine.new_state()
                tick = time.monotonic()
                logits, _ = engine.forward_tokens(torch.tensor([ids]), state=state)
                generated = []
                for i in range(args.max_new_tokens):
                    token = logits[0, -1].argmax().item()
                    generated.append(token)
                    if token in eos:
                        break
                    if (i + 1) % 16 == 0:
                        emit({'event': 'generation_progress', 'mode': mode, 'prompt': name, 'turn': turn,
                              'tokens': len(generated), 'seconds': time.monotonic() - tick})
                    if i + 1 < args.max_new_tokens:
                        logits, _ = engine.forward_tokens(torch.tensor([[token]]), state=state)
                value = {'mode': mode, 'prompt': name, 'turn': turn, 'messages': list(messages),
                    'input_ids': ids, 'output_ids': generated, 'text': tokenizer.decode(generated, skip_special_tokens=True),
                    'raw_text': tokenizer.decode(generated), 'stop_reason': 'eos' if generated[-1] in eos else 'max_new_tokens',
                    'seconds': time.monotonic() - tick}
                generations.append(value)
                _json(args.output / 'generations.json', generations)
                emit({'event': 'generation', **value})
                messages.append({'role': 'assistant', 'content': value['text']})
                del state
    _json(args.output / 'completed.json', {'reason': 'completed', 'prefix_examples': len(comparisons),
        'responses': len(generations), 'peak_allocated_gib': torch.cuda.max_memory_allocated(args.device) / 2**30,
        'expert_cache_hits': engine.weight_cache.hits, 'expert_cache_misses': engine.weight_cache.misses})
    emit({'event': 'completed'})


if __name__ == '__main__':
    main()
