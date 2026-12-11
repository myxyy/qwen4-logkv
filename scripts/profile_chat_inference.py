"""Profile one chat model without changing server settings or checkpoint weights.

Uses the WebUI loader, real greedy tokens, separate uninstrumented timings and
synchronized component attribution. Detailed traces are diagnostic (not speed
measurements). All outputs go to a new directory under LOG_DIR.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
from zoneinfo import ZoneInfo

from qwen4_logkv.settings import load_settings, PROJECT_ROOT

settings = load_settings()

import torch
from qwen4_logkv.chat_server import load_application, parse_args
from qwen4_logkv.training_runtime import _hash, _json

PROMPT = '週末に友人と過ごす午後の計画を考えてください。公園の散歩、本屋、喫茶店を組み合わせ、移動の理由も添えてください。'


class Measurements:
    def __init__(self, model):
        self.model = model
        self.enabled = False
        self.synchronize = False
        self.stack = []
        self.rows = defaultdict(lambda: dict(calls=0, inclusive_seconds=0., exclusive_seconds=0.))
        self.transfers = dict(requests=0, misses=0, source_bytes=0, destination_bytes=0)
        self.originals = []
        self.instrument()

    def sync(self):
        torch.cuda.synchronize(self.model.device)

    @contextmanager
    def scope(self, name):
        if not self.enabled:
            yield
            return
        if self.synchronize:
            self.sync()
        start, entry = time.perf_counter(), [0.]
        self.stack.append(entry)
        try:
            with torch.profiler.record_function('component::' + name):
                yield
        finally:
            if self.synchronize:
                self.sync()
            elapsed = time.perf_counter() - start
            self.stack.pop()
            row = self.rows[name]
            row['calls'] += 1
            row['inclusive_seconds'] += elapsed
            row['exclusive_seconds'] += elapsed - entry[0]
            if self.stack:
                self.stack[-1][0] += elapsed

    def wrap(self, owner, method, name):
        original = getattr(owner, method)
        self.originals.append((owner, method, original))
        def wrapped(*args, **kwargs):
            with self.scope(name):
                return original(*args, **kwargs)
        setattr(owner, method, wrapped)

    def instrument(self):
        self.wrap(self.model, 'forward_tokens', 'model')
        for block in self.model.layers:
            self.wrap(block, 'forward', 'block')
            if hasattr(block, 'linear_attn'):
                self.wrap(block.linear_attn, 'forward', 'gated_deltanet')
            else:
                self.wrap(block.self_attn, 'forward', 'logkv')
            self.wrap(block.mlp, 'forward', 'moe')
            self.wrap(block.mlp.experts, 'forward', 'routed_experts')
            self.wrap(block.mlp.gate, 'forward', 'router')
            self.wrap(block.mlp.shared_expert, 'forward', 'shared_expert')
            self.wrap(block.attn_hyper_connection, 'forward', 'residual_mixer')
            self.wrap(block.mlp_hyper_connection, 'forward', 'residual_mixer')
            if block.ple is not None:
                self.wrap(block.ple, 'forward', 'ple')
                self.wrap(block.ple.ple_embedding.ngram_embedding, 'forward', 'ple_lookup')
        self.wrap(self.model.mixer, 'forward', 'final_mixer')
        self.wrap(self.model.head, 'forward', 'lm_head')
        cache = self.model.weight_cache
        original = cache.get
        self.originals.append((cache, 'get', original))
        def get(key, gate_up, down, device, dtype):
            miss = (*key, str(device), str(dtype)) not in cache.entries
            self.transfers['requests'] += 1
            if miss:
                self.transfers['misses'] += 1
                self.transfers['source_bytes'] += sum(t.numel() * t.element_size() for t in (gate_up, down))
                self.transfers['destination_bytes'] += sum(t.numel() * dtype.itemsize for t in (gate_up, down))
            with self.scope('expert_weight_get'):
                return original(key, gate_up, down, device, dtype)
        cache.get = get

    def restore(self):
        for owner, method, original in reversed(self.originals):
            setattr(owner, method, original)

    def clear(self, gib):
        cache = self.model.weight_cache
        cache.entries.clear()
        cache.bytes = cache.hits = cache.misses = 0
        cache.max_bytes = int(gib * 2**30)
        self.sync()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.model.device)

    @contextmanager
    def phase(self, label, output):
        self.rows.clear()
        before = dict(self.transfers)
        self.sync()
        start = time.perf_counter()
        yield
        self.sync()
        wall = time.perf_counter() - start
        transfers = {k: self.transfers[k] - before[k] for k in before}
        transfers['hit_rate'] = 1 - transfers['misses'] / max(transfers['requests'], 1)
        output.update(label=label, seconds=wall, expert_weights=transfers,
            allocated_gib=torch.cuda.memory_allocated(self.model.device) / 2**30,
            reserved_gib=torch.cuda.memory_reserved(self.model.device) / 2**30,
            peak_allocated_gib=torch.cuda.max_memory_allocated(self.model.device) / 2**30,
            components={k: dict(v) for k, v in self.rows.items()})


def summarize_decode(steps):
    times = [s['seconds'] for s in steps]
    return dict(steps=len(steps), seconds=sum(times), tokens_per_second=len(times) / sum(times),
        median_seconds=statistics.median(times), min_seconds=min(times), max_seconds=max(times),
        requests=sum(s['expert_weights']['requests'] for s in steps),
        misses=sum(s['expert_weights']['misses'] for s in steps),
        source_gib_per_token=sum(s['expert_weights']['source_bytes'] for s in steps) / len(times) / 2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-name', default='recovery-10qsa-all-64step-20261211-a')
    parser.add_argument('--cache-gib', type=float, nargs='+', default=[4., 12., 4.])
    parser.add_argument('--decode-tokens', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(settings.paths['LOG_DIR']) or args.decode_tokens < 1 or args.repeats < 1:
        parser.error('Use a new LOG_DIR output, positive decode tokens and repeats')
    if any(not 0 <= gib <= 12 for gib in args.cache_gib):
        parser.error('Cache sizes must be in [0,12] GiB for this 24 GiB profiling setup')
    chat_args = parse_args(['--run-name', args.run_name, '--device', args.device,
                           '--expert-cache-gib', str(args.cache_gib[0])])
    if len(chat_args.devices) != 1 or not chat_args.devices[0].startswith('cuda:'):
        parser.error('This cache-comparison profiler requires one CUDA GPU with FP32 expert offload')
    out.mkdir(parents=True, exist_ok=False)
    app, checkpoints = load_application(settings, chat_args)
    model, framing = app.engine.model, app.engine.framing
    short = framing.prompt(PROMPT, 'off', continued=False)
    long = framing.prompt(PROMPT + '\n' + '友人は静かな場所と新しい発見が好きです。雨の日の代案も含めてください。' * 12,
                          'off', continued=False)
    report = {'started_jst': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(), 'arguments': vars(args) | {'output': str(out)},
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
        'code_sha256': {str(p.relative_to(PROJECT_ROOT)): _hash(p) for p in
            [Path(__file__).resolve(), *sorted((PROJECT_ROOT / 'src/qwen4_logkv').glob('*.py'))]},
        'model_revision': settings.model_revision, 'checkpoints': [{'path': str(p), 'metadata': m} for p, m in checkpoints],
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(model.device),
        'cpu_threads': torch.get_num_threads(), 'dtype': str(model.dtype),
        'short_input_ids': short, 'long_input_ids': long, 'prompt': PROMPT,
        'prefill_chunk_size': chat_args.prefill_chunk_size, 'cases': []}
    meter = Measurements(model)

    def consume(ids, state):
        return model.forward_tokens(torch.tensor([ids]), state=state)[0]

    def prefill(ids, state):
        for start in range(0, len(ids), chat_args.prefill_chunk_size):
            logits = consume(ids[start:start + chat_args.prefill_chunk_size], state)
        return logits

    def save():
        _json(out / 'report.json', report)

    with torch.cuda.device(model.device), torch.inference_mode():
        # Warm libraries/kernels/filesystem mappings separately from measured phases.
        warm = model.new_state()
        logits = prefill(short, warm)
        consume([logits[0, -1].argmax().item()], warm)
        del warm, logits
        reference_tokens, reference_logits = [], []
        for case_index, gib in enumerate(args.cache_gib):
            for repeat in range(args.repeats):
                meter.clear(gib)
                state = model.new_state()
                case = dict(cache_gib=gib, repeat=repeat, prefill={}, decode=[])
                with meter.phase('short_prefill', case['prefill']):
                    logits = prefill(short, state)
                case['prefill']['tokens'] = len(short)
                max_error = 0.
                for step in range(args.decode_tokens):
                    token = int(logits[0, -1].argmax())
                    row = {'step': step, 'token': token}
                    if not case_index and not repeat:
                        reference_tokens.append(token)
                    else:
                        assert token == reference_tokens[step], 'Cache size changed greedy tokens'
                    with meter.phase('decode', row):
                        logits = consume([token], state)
                    current = logits.detach().cpu()
                    if not case_index and not repeat:
                        reference_logits.append(current)
                    else:
                        max_error = max(max_error, (current - reference_logits[step]).abs().max().item())
                    case['decode'].append(row)
                case['decode_summary'] = summarize_decode(case['decode'])
                case['max_logit_difference'] = max_error
                case['eos_in_fixed_step_replay'] = any(t in framing.eos_ids for t in reference_tokens)
                case['state_fork'] = {}
                with meter.phase('state_fork', case['state_fork']):
                    branch = state.fork()
                del branch, state, logits
                report['cases'].append(case)
                save()
                print(json.dumps({'case': case_index, 'repeat': repeat, 'cache_gib': gib,
                    'prefill_seconds': case['prefill']['seconds'], **case['decode_summary']}, ensure_ascii=False), flush=True)
        report['generated_tokens'] = reference_tokens
        report['generated_text'] = framing.tokenizer.decode(reference_tokens)
        # A longer prefill exposes a different expert-union / transfer pattern.
        report['long_prefill'] = []
        for gib in sorted(set(args.cache_gib)):
            meter.clear(gib)
            state = model.new_state()
            row = dict(cache_gib=gib, tokens=len(long))
            with meter.phase('long_prefill', row):
                prefill(long, state)
            report['long_prefill'].append(row)
            del state
            save()
            print(json.dumps({'long_prefill': row}), flush=True)
        # Synchronization at nested component boundaries prevents asynchronous
        # GPU work from being charged to a later CPU transfer or scalar read.
        meter.clear(args.cache_gib[0])
        meter.enabled = meter.synchronize = True
        state = model.new_state()
        report['attribution'] = {'prefill': {}, 'decode': []}
        with meter.phase('attributed_prefill', report['attribution']['prefill']):
            prefill(short, state)
        for token in reference_tokens[:4]:
            row = {}
            with meter.phase('attributed_decode', row):
                consume([token], state)
            report['attribution']['decode'].append(row)
        save()
        if args.trace:
            meter.synchronize = False
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                  torch.profiler.ProfilerActivity.CUDA]) as prof:
                consume([reference_tokens[4 % len(reference_tokens)]], state)
            prof.export_chrome_trace(str(out / 'decode-trace.json'))
            (out / 'profiler-cpu.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=35))
            (out / 'profiler-cuda.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total', row_limit=35))
            report['trace_saved'] = True
        meter.restore()
        report['completed_jst'] = datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()
        save()
    print(f'Completed: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
