"""Small FP32 joint-QSA logit-KL recovery with frozen native MoE/DeltaNet."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from .full_inference import FullTextInference
from .recovery import enable_recovery, forward_hidden, logit_kl, resolve_trainable_layers
from .settings import PROJECT_ROOT
from .training_runtime import TrainingRun, restore_rng, _hash, _json


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, action='append', required=True)
    p.add_argument('--trainable-layers', type=int, nargs='+',
                   help='update only these converted layers; all checkpoints remain active (default: all)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--expert-cache-gib', type=float, default=2)
    p.add_argument('--learning-rate', type=float, default=1e-6)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--num-epochs', type=int, default=1)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-hours', type=float)
    p.add_argument('--save-every', type=int, default=16)
    p.add_argument('--eval-every', type=int, default=32)
    p.add_argument('--max-checkpoints', type=int, default=2)
    p.add_argument('--resume', choices=['latest'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--skip-initial-validation', action='store_true', help='For resource smoke only')
    return p


def train(settings, args):
    for name in ('num_epochs', 'save_every', 'eval_every', 'max_checkpoints'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    for name in ('learning_rate', 'max_grad_norm'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError('max-steps must be positive')
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours <= 0):
        raise ValueError('max-hours must be finite and positive')
    if not math.isfinite(args.expert_cache_gib) or args.expert_cache_gib < 0:
        raise ValueError('Invalid expert cache size')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((args.data / 'manifest.json').read_text())
    if (manifest['format'] != 'qwen4-logkv-recovery-data-v1' or
            manifest['revision'] != settings.model_revision or manifest['model_id'] != settings.model_id):
        raise ValueError('Recovery data provenance mismatch')
    records = manifest['records']
    seen = set()
    for r in records:
        if (r['split'] not in ('train', 'validation') or r['source_line'] in seen or not r['positions']
                or len(set(r['positions'])) != len(r['positions'])
                or not all(0 <= i < len(r['input_ids']) - 1 for i in r['positions'])
                or hashlib.sha256(json.dumps(r['input_ids']).encode()).hexdigest() != r['token_sha256']):
            raise ValueError('Invalid or overlapping recovery data')
        seen.add(r['source_line'])
    train_records = [r for r in records if r['split'] == 'train']
    validation = [r for r in records if r['split'] == 'validation']
    if not train_records or not validation:
        raise ValueError('Need both train and validation examples')
    sources = []
    for path in args.checkpoint:
        meta = json.loads((path / 'complete.json').read_text())
        if _hash(path / 'state.pt') != meta['sha256']:
            raise ValueError('Initial checkpoint hash mismatch')
        sources.append({'layer': meta['signature']['layer'], 'path': str(path.resolve()), 'sha256': meta['sha256']})
    sources.sort(key=lambda s: s['layer'])
    if len({s['layer'] for s in sources}) != len(sources):
        raise ValueError('Duplicate checkpoint layers')
    selected = resolve_trainable_layers([s['layer'] for s in sources], args.trainable_layers)
    signature = {'stage': 'joint-logit-kl-v1', 'model_id': settings.model_id,
        'revision': settings.model_revision, 'data_sha256': _hash(args.data / 'manifest.json'),
        'initial_checkpoints': sources, 'layers': [s['layer'] for s in sources],
        'precision': 'fp32', 'tf32': False, 'learning_rate': args.learning_rate,
        'max_grad_norm': args.max_grad_norm, 'seed': args.seed, 'scheduler': 'constant',
        'weight_decay': 0., 'loss': 'full-vocabulary KL(teacher || student), T=1, sampled positions',
        'world_size': 1, 'trainable': 'converted Q/K/V/O only; native student routing'}
    # Preserve signatures of earlier all-layer recovery runs for resume compatibility.
    if selected != signature['layers']:
        signature['trainable_layers'] = selected
    with TrainingRun(settings, args.run_name, signature=signature, resume=args.resume,
                     max_checkpoints=args.max_checkpoints) as run:
        _json(run.session_path / 'arguments.json', {**{k: str(v) if isinstance(v, Path) else v
               for k, v in vars(args).items() if k != 'checkpoint'}, 'checkpoint': [str(p) for p in args.checkpoint],
            'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
            'code_sha256': {str(p.relative_to(PROJECT_ROOT)): _hash(p)
                           for p in (PROJECT_ROOT / 'src/qwen4_logkv').glob('*.py')}})
        log_path = settings.paths['LOG_DIR'] / args.run_name / 'training.log'
        def emit(event):
            line = json.dumps(event, allow_nan=False)
            print(line, flush=True)
            with log_path.open('a') as f:
                f.write(line + '\n')
        emit({'event': 'initializing', 'signature': signature})
        engine = FullTextInference(settings.model_path, layer=sources[-1]['layer'],
            checkpoint=Path(sources[-1]['path']), previous_checkpoints=[Path(s['path']) for s in sources[:-1]],
            device=args.device, expert_cache_gib=args.expert_cache_gib, progress=emit)
        adapters = enable_recovery(engine, selected)
        mode = engine.mode
        parameters = [p for p in adapters.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0., foreach=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        cursor = {'epoch': 0, 'offset': 0, 'tokens': 0}
        if run.state is not None:
            adapters.load_state_dict(run.state['model'], strict=True)
            optimizer.load_state_dict(run.state['optimizer'])
            scheduler.load_state_dict(run.state['scheduler'])
            cursor = dict(run.state['data_state'])
            restore_rng(run.state['rng'])
            run.state = None
        step, last_saved = run.step, run.step if args.resume else -1
        target_dir = run.root / 'teacher-targets'
        target_dir.mkdir(exist_ok=True)
        target_index_path = target_dir / 'index.json'
        target_index = json.loads(target_index_path.read_text()) if target_index_path.exists() else {}
        emit({'event': 'ready', 'step': step, 'trainable_parameters': sum(p.numel() for p in parameters),
              'converted_layers': signature['layers'], 'trainable_layers': selected,
              'train_examples': len(train_records), 'validation_examples': len(validation)})
        started = time.monotonic()
        last_evaluated = -1

        def target(record):
            key = str(record['source_line'])
            path = target_dir / f'{key}.pt'
            if key in target_index:
                if _hash(path) != target_index[key]:
                    raise ValueError('Teacher target hash mismatch')
                return torch.load(path, map_location='cpu', weights_only=True)
            if path.exists():
                raise ValueError('Unpublished teacher target; preserve and inspect before resume')
            engine.set_mode('base')
            with torch.no_grad():
                hidden = forward_hidden(engine, torch.tensor([record['input_ids']]), checkpoint_blocks=False)
                logp = engine.head(hidden[:, record['positions']]).float().log_softmax(-1).cpu()
            engine.set_mode(mode)
            if not torch.isfinite(logp).all():
                raise ValueError('Nonfinite teacher target')
            torch.save(logp, path)
            target_index[key] = _hash(path)
            _json(target_index_path, target_index)
            return logp

        def state():
            return {'model': adapters.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'data_state': dict(cursor)}

        def save(reason):
            nonlocal last_saved
            if last_saved != step:
                run.save(step, state(), reason=reason)
                last_saved = step
            elif reason == 'save_and_exit':
                _json(run.session_path / 'saved-and-exiting.json', {'step': step,
                    'checkpoint': str(run.checkpoints / f'step-{step:09d}')})
                (run.root / 'control.cmd').unlink(missing_ok=True)

        def evaluate():
            nonlocal last_evaluated
            total, count = 0., 0
            for record in validation:
                if run.stop_requested():
                    return
                teacher = target(record)
                with torch.no_grad():
                    hidden = forward_hidden(engine, torch.tensor([record['input_ids']]), checkpoint_blocks=False)
                    value = logit_kl(engine, hidden, teacher, record['positions'])
                total += value * len(record['positions'])
                count += len(record['positions'])
                emit({'event': 'validation_progress', 'step': step, 'source_line': record['source_line'], 'kl': value})
            metrics = {'validation/logit_kl': total / count}
            run.log(step, metrics)
            emit({'event': 'validation', 'step': step, **metrics})
            last_evaluated = step

        if not args.resume and not args.skip_initial_validation:
            evaluate()
        reason = 'num_epochs'
        while cursor['epoch'] < args.num_epochs:
            if run.stop_requested():
                reason = 'save_and_exit'
                break
            if args.max_steps is not None and step >= args.max_steps:
                reason = 'max_steps'
                break
            order = torch.randperm(len(train_records), generator=torch.Generator().manual_seed(args.seed + cursor['epoch'])).tolist()
            record = train_records[order[cursor['offset']]]
            tick = time.monotonic()
            emit({'event': 'step_start', 'step': step + 1, 'source_line': record['source_line'], 'tokens': len(record['input_ids'])})
            teacher = target(record)
            optimizer.zero_grad(set_to_none=True)
            hidden = forward_hidden(engine, torch.tensor([record['input_ids']]))
            loss = logit_kl(engine, hidden, teacher, record['positions'], backward=True)
            norms = {}
            for layer, adapter in adapters.items():
                grads = [p.grad for p in adapter.parameters() if p.requires_grad]
                if not grads:
                    continue
                if any(g is None or not torch.isfinite(g).all() for g in grads):
                    raise ValueError(f'Missing or nonfinite gradient at layer {layer}')
                norms[f'grad/layer_{layer}'] = sum(g.square().sum().item() for g in grads)**0.5
            if any(p.grad is not None for p in engine.parameters() if not p.requires_grad):
                raise ValueError('Frozen parameter received gradient')
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            cursor['offset'] += 1
            cursor['tokens'] += len(record['input_ids'])
            if cursor['offset'] == len(order):
                cursor['epoch'] += 1
                cursor['offset'] = 0
            if engine.device.type == 'cuda':
                torch.cuda.synchronize(engine.device)
            metrics = {'loss/logit_kl': loss, 'optim/grad_norm': norm.item(),
                'optim/learning_rate': optimizer.param_groups[0]['lr'],
                'progress/tokens': cursor['tokens'], 'performance/step_seconds': time.monotonic() - tick, **norms}
            if engine.device.type == 'cuda':
                metrics['memory/gpu/peak_allocated_gib'] = torch.cuda.max_memory_allocated(engine.device) / 2**30
            run.log(step, metrics)
            emit({'event': 'step', 'step': step, **metrics})
            if run.stop_requested():
                reason = 'save_and_exit'
                break
            if args.max_hours is not None and time.monotonic() - started >= args.max_hours * 3600:
                reason = 'max_hours'
                break
            if step % args.eval_every == 0:
                evaluate()
            if run.stop_requested():
                reason = 'save_and_exit'
                break
            if step % args.save_every == 0:
                save('periodic')
        if reason != 'save_and_exit':
            if last_evaluated != step:
                evaluate()
            if run.stop_requested():
                reason = 'save_and_exit'
        save(reason)
        result = {'reason': reason, 'step': step, 'data_state': cursor, 'seconds': time.monotonic() - started}
        _json(run.root / 'completed.json', result)
        _json(run.session_path / 'completed.json', result)
        emit({'event': 'completed', **result})
        return result


def main(settings):
    train(settings, parser().parse_args())
