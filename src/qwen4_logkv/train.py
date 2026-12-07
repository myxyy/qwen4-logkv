"""Stage 1: full-projection QSA-to-LogKV distillation on frozen teacher inputs.

No FFN/router parameters or model logits are trained at this stage.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import subprocess
import time

from .training_runtime import TrainingRun, restore_rng, _hash, _json
from .settings import PROJECT_ROOT


class FeatureDataset:
    def __init__(self, path, settings):
        self.path = path.resolve()
        if (self.path / 'incomplete.json').exists():
            raise ValueError('Teacher cache is incomplete')
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        m = self.manifest
        if (m['format'] != 'qwen4-logkv-attention-cache-v1' or m['revision'] != settings.model_revision
                or m['model_id'] != settings.model_id
                or m['config_sha256'] != _hash(settings.model_path / 'config.json')):
            raise ValueError('Cache/model provenance mismatch')
        self.train, self.validation = [], []
        print(json.dumps({'event': 'verify_cache', 'records': len(m['records'])}), flush=True)
        checked = time.monotonic()
        for index, record in enumerate(m['records'], 1):
            p = self.path / record['path']
            if not p.resolve().is_relative_to(self.path) or p.is_symlink():
                raise ValueError('Cache record escapes dataset')
            if _hash(p) != record['sha256']:
                raise ValueError(f'Cache hash mismatch: {p.name}')
            if record['split'] not in ('train', 'validation'):
                raise ValueError('Invalid split')
            getattr(self, record['split']).append(record)
            if time.monotonic() - checked >= 30 or index == len(m['records']):
                print(json.dumps({'event': 'verify_cache', 'checked': index,
                                  'records': len(m['records'])}), flush=True)
                checked = time.monotonic()
        if not self.train:
            raise ValueError('Cache contains no training examples')

    def load(self, record, device):
        import torch
        data = torch.load(self.path / record['path'], weights_only=True, map_location='cpu')
        x, y = data['hidden_states'], data['target']
        if x.shape != y.shape or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] != record['tokens']:
            raise ValueError('Invalid feature shapes')
        if not all(torch.isfinite(t).all() for t in data.values()):
            raise ValueError('Nonfinite cached features')
        return {k: v.to(device=device, dtype=torch.float32) for k, v in data.items()}


def train(settings, args):
    import numpy as np
    import torch
    from .qwen_attention import QwenLogKVAttention
    from .weights import WeightReader

    for name in ('num_epochs', 'gradient_accumulation', 'save_every', 'eval_every'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    for name in ('learning_rate', 'max_grad_norm'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if args.chunk_size < 2 or args.max_steps is not None and args.max_steps < 1:
        raise ValueError('chunk-size >= 2 and positive max-steps required')
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours <= 0):
        raise ValueError('max-hours must be finite and positive')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA are supported')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    use_bf16 = device.type == 'cuda' and args.precision == 'bf16'
    dataset = FeatureDataset(args.data, settings)
    signature = {'stage': 'attention-local-v1', 'model_id': settings.model_id,
                 'revision': settings.model_revision, 'data_sha256': _hash(args.data / 'manifest.json'),
                 'layer': dataset.manifest['layer'], 'chunk_size': args.chunk_size,
                 'no_level_bias': args.no_level_bias, 'learning_rate': args.learning_rate,
                 'gradient_accumulation': args.gradient_accumulation, 'seed': args.seed,
                 'max_grad_norm': args.max_grad_norm, 'loss': args.loss,
                 'precision': 'bf16-autocast-fp32-optimizer' if use_bf16 else 'fp32',
                 'scheduler': 'constant', 'world_size': 1}
    with TrainingRun(settings, args.run_name, signature=signature, resume=args.resume,
                     max_checkpoints=args.max_checkpoints) as run:
        _json(run.session_path / 'arguments.json', dict(vars(args), data=str(args.data),
            code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                 cwd=PROJECT_ROOT, text=True).strip()))
        log_path = settings.paths['LOG_DIR'] / args.run_name / 'training.log'
        def emit(event):
            line = json.dumps(event, allow_nan=False)
            print(line, flush=True)
            with log_path.open('a') as stream:
                stream.write(line + '\n')
        emit({'event': 'initializing', 'step': run.step, 'layer': signature['layer'],
              'train_examples': len(dataset.train), 'validation_examples': len(dataset.validation)})
        reader = WeightReader(settings.model_path)
        teacher = reader.attention(signature['layer'])
        model = QwenLogKVAttention(teacher, chunk_size=args.chunk_size,
                                  no_level_bias=args.no_level_bias).to(device)
        del teacher
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        cursor = {'epoch': 0, 'offset': 0, 'tokens': 0}
        if run.state is not None:
            model.load_state_dict(run.state['model'])
            optimizer.load_state_dict(run.state['optimizer'])
            scheduler.load_state_dict(run.state['scheduler'])
            cursor = dict(run.state['data_state'])
            restore_rng(run.state['rng'])
            run.state = None  # Release duplicate CPU checkpoint tensors.
        step = run.step
        last_saved = step if args.resume else -1
        started = time.monotonic()
        emit({'event': 'ready', 'trainable_parameters': sum(p.numel() for p in parameters),
              'step': step, 'data_state': cursor})

        def context():
            return torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()

        def state():
            return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'data_state': dict(cursor)}

        def stop_at_boundary():
            if not run.stop_requested():
                return False
            if last_saved != step:
                run.save(step, state(), reason='save_and_exit')
            else:
                # No optimizer/data changes since this completed checkpoint.
                checkpoint = run.checkpoints / f'step-{step:09d}'
                _json(run.session_path / 'saved-and-exiting.json',
                      {'step': step, 'checkpoint': str(checkpoint)})
                (run.root / 'control.cmd').unlink(missing_ok=True)
            return True

        def evaluate():
            if not dataset.validation:
                return
            squared, energy, count = 0.0, 0.0, 0
            model.eval()
            with torch.no_grad():
                for record in dataset.validation:
                    if run.stop_requested():
                        model.train()
                        return  # Never log an incomplete validation average.
                    data = dataset.load(record, device)
                    with context():
                        prediction = model(data['hidden_states'], (data['cos'], data['sin']))
                    squared += (prediction.float() - data['target']).square().sum().item()
                    energy += data['target'].square().sum().item()
                    count += data['target'].numel()
            metrics = {'validation/attention_mse': squared / count,
                       'validation/relative_mse': squared / max(energy, count * 1e-8)}
            run.log(step, metrics)
            emit({'event': 'validation', 'step': step, **metrics})
            model.train()

        reason = 'num_epochs'
        model.train()
        while cursor['epoch'] < args.num_epochs:
            if stop_at_boundary():
                last_saved, reason = step, 'save_and_exit'
                break
            if args.max_steps is not None and step >= args.max_steps:
                reason = 'max_steps'
                break
            generator = torch.Generator().manual_seed(args.seed + cursor['epoch'])
            order = torch.randperm(len(dataset.train), generator=generator).tolist()
            start = cursor['offset']
            selected = order[start:start + args.gradient_accumulation]
            records = [dataset.train[i] for i in selected]
            if not records:
                raise ValueError('Invalid checkpoint data cursor')
            # Accumulation must not retain all microbatches in GPU memory.
            batch = [dataset.load(r, 'cpu') for r in records]
            count = sum(d['target'].numel() for d in batch)
            energy = sum(d['target'].square().sum().item() for d in batch)
            denominator = count if args.loss == 'attention-mse' else max(energy, count * 1e-8)
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            squared = 0.0
            for cpu_data in batch:
                data = {key: value.to(device) for key, value in cpu_data.items()}
                with context():
                    prediction = model(data['hidden_states'], (data['cos'], data['sin']))
                error = (prediction.float() - data['target']).square().sum()
                (error / denominator).backward()
                squared += error.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            ntokens = sum(r['tokens'] for r in records)
            cursor['tokens'] += ntokens
            cursor['offset'] += len(records)
            if cursor['offset'] == len(order):
                cursor['epoch'] += 1
                cursor['offset'] = 0
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            duration = time.monotonic() - tick
            metrics = {'loss/total': squared / denominator, 'loss/attention_mse': squared / count,
                       'loss/relative_mse': squared / max(energy, count * 1e-8),
                       'optim/learning_rate': optimizer.param_groups[0]['lr'], 'optim/grad_norm': norm.item(),
                       'progress/epoch': cursor['epoch'] + cursor['offset'] / len(order),
                       'progress/tokens': cursor['tokens'], 'performance/step_seconds': duration,
                       'performance/tokens_per_second': ntokens / max(duration, 1e-9)}
            if device.type == 'cuda':
                metrics.update({'memory/gpu/allocated_gib': torch.cuda.memory_allocated(device) / 2**30,
                                'memory/gpu/peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30})
            run.log(step, metrics)
            emit({'event': 'step', 'step': step, **metrics})
            if stop_at_boundary():
                last_saved, reason = step, 'save_and_exit'
                break
            if args.max_hours is not None and time.monotonic() - started >= args.max_hours * 3600:
                reason = 'max_hours'
                break
            if step % args.eval_every == 0:
                evaluate()
                if stop_at_boundary():
                    last_saved, reason = step, 'save_and_exit'
                    break
            if step % args.save_every == 0:
                run.save(step, state())
                last_saved = step
        if reason != 'save_and_exit':
            evaluate()
            if stop_at_boundary():
                reason = 'save_and_exit'
            elif last_saved != step:
                run.save(step, state(), reason=reason)
        result = {'reason': reason, 'step': step, 'data_state': cursor}
        _json(run.session_path / 'completed.json', result)
        _json(run.root / 'completed.json', result)
        emit({'event': 'completed', **result})
        return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--resume', choices=['latest'])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16', help='CPU always uses fp32')
    p.add_argument('--num-epochs', type=int, default=1, help='total epochs including before resume')
    p.add_argument('--max-hours', type=float, help='optional per-launch time limit; unlimited by default')
    p.add_argument('--max-steps', type=int, help='optional total optimizer step limit')
    p.add_argument('--max-checkpoints', type=int, default=2)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--gradient-accumulation', type=int, default=1)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--chunk-size', type=int, default=4)
    p.add_argument('--no-level-bias', action='store_true')
    p.add_argument('--loss', choices=['relative-mse', 'attention-mse'], default='relative-mse')
    p.add_argument('--seed', type=int, default=42)
    return p


def main():
    from .settings import load_settings
    settings = load_settings()
    train(settings, parser().parse_args())
