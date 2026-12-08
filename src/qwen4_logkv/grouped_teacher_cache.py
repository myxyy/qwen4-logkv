"""Native teacher pass with multiple QSA taps and committed block boundaries.

Feature subdirectories retain the v1 training format. Restart always writes a new
output root; a source boundary is immutable. Only boundaries created by this call
are retired, after the next complete boundary has been published.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from .settings import PROJECT_ROOT
from .teacher_cache import _save_tensor, tokenize_records
from .training_runtime import _hash, _json


def _record_path(root, record):
    name = record['path']
    if Path(name).name != name or not name.endswith('.pt'):
        raise ValueError('Invalid boundary record path')
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Boundary record escapes directory')
    return path


def _check_state(data, record, config, dtype):
    import torch
    ids, hidden = data['input_ids'], data['hidden']
    if (ids.dtype != torch.long or ids.shape != (1, record['tokens'])
            or hidden.shape != (1, record['tokens'], config.hidden_size * config.hc_count)
            or hidden.dtype != dtype or not torch.isfinite(hidden).all()):
        raise ValueError('Invalid boundary tensor shape/dtype/finite values')
    if hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest() != record['token_sha256']:
        raise ValueError('Boundary token hash mismatch')


def load_boundary(path, signature, config, dtype, progress=None):
    """Validate all state files before any continuation is allowed."""
    import torch
    path = path.resolve()
    manifest_path = path / 'manifest.json'
    marker = json.loads((path / 'complete.json').read_text())
    if (path / 'incomplete.json').exists() or marker['manifest_sha256'] != _hash(manifest_path):
        raise ValueError('Incomplete or corrupt boundary manifest')
    manifest = json.loads(manifest_path.read_text())
    if manifest['format'] != 'qwen4-logkv-block-boundary-v1' or manifest['signature'] != signature:
        raise ValueError('Boundary provenance/settings mismatch')
    idx = manifest['after_layer']
    if not isinstance(idx, int) or not 0 <= idx < config.num_hidden_layers:
        raise ValueError('Invalid boundary layer')
    records = manifest['records']
    if not records or len({r['path'] for r in records}) != len(records):
        raise ValueError('Empty or duplicate boundary records')
    for i, r in enumerate(records, 1):
        p = _record_path(path, r)
        if _hash(p) != r['state_sha256']:
            raise ValueError('Boundary state hash mismatch')
        _check_state(torch.load(p, weights_only=True, map_location='cpu'), r, config, dtype)
        if progress and (i % 50 == 0 or i == len(records)):
            progress('verify_boundary', samples=i, total_samples=len(records))
    return manifest


def build_grouped_cache(settings, args):
    import torch
    import transformers
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as native
    from .weights import WeightReader, PREFIX

    targets = sorted(set(args.layers))
    if not targets or len(targets) != len(args.layers) or args.layer_group_size < 1:
        raise ValueError('Distinct layers and positive layer-group-size required')
    if args.max_length < 2 or (args.max_samples is not None and args.max_samples < 1):
        raise ValueError('Invalid max-length/max-samples')
    if not 0 <= args.validation_fraction < 1:
        raise ValueError('Invalid validation-fraction')
    output = args.output.resolve()
    if not output.is_relative_to(settings.paths['DATASET_DIR'].resolve()):
        raise ValueError('output must be under DATASET_DIR')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA supported')
    dtype = torch.bfloat16 if device.type == 'cuda' and args.precision == 'bf16' else torch.float32
    reader = WeightReader(settings.model_path)
    for idx in targets:
        reader.check_layer(idx)
    # Keep numeric semantics pinned when carrying a state into a different launch.
    signature = dict(model_id=settings.model_id, revision=settings.model_revision,
        config_sha256=_hash(settings.model_path / 'config.json'),
        weight_index_sha256=_hash(settings.model_path / 'model.safetensors.index.json'),
        source_sha256=_hash(args.input), dtype=str(dtype), max_length=args.max_length,
        max_samples=args.max_samples, validation_fraction=args.validation_fraction,
        reasoning_effort=args.reasoning_effort, preserve_thinking=True,
        torch_version=str(torch.__version__), transformers_version=transformers.__version__,
        native_sha256=_hash(Path(native.__file__)),
        reader_sha256=_hash(PROJECT_ROOT / 'src/qwen4_logkv/weights.py'),
        extractor_sha256=_hash(Path(__file__)),
        tokenizer_pipeline_sha256=_hash(PROJECT_ROOT / 'src/qwen4_logkv/teacher_cache.py'),
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    _json(output / 'incomplete.json', {'stage': 'initializing'})
    def progress(stage, **kw):
        data = dict(stage=stage, elapsed_seconds=time.monotonic()-started, **kw)
        _json(output / 'progress.json', data)
        print(json.dumps(data), flush=True)
    common = dict(signature, source=str(args.input.resolve()),
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
        layer_group_size=args.layer_group_size)
    own_boundary = None
    boundary_records = None
    if args.resume_boundary:
        source = args.resume_boundary.resolve()
        manifest = load_boundary(source, signature, reader.config, dtype, progress)
        start_layer = manifest['after_layer'] + 1
        if targets[0] < start_layer:
            raise ValueError('Requested layer precedes resume boundary')
        boundary_records = manifest['records']
        records = [{k:v for k,v in r.items() if k != 'state_sha256'} for r in boundary_records]
        rejected = manifest['rejected']
        common['resume_boundary'] = dict(path=str(source), manifest_sha256=_hash(source/'manifest.json'))
    else:
        source = output / 'tokens'
        source.mkdir()
        tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True,
                                                  trust_remote_code=True)
        records, rejected, source_hash = tokenize_records(args, tokenizer, source)
        if source_hash != signature['source_sha256']:
            raise ValueError('Input changed before tokenization')
        del tokenizer
        start_layer = 0
    common['rejected'] = dict(rejected)
    common['reasoning_effort_counts'] = dict(Counter(r['reasoning_effort'] for r in records))
    tokens = sum(r['tokens'] for r in records)
    # Two complete state generations plus features for every selected QSA, with headroom.
    estimate = tokens * (2*reader.config.hc_count*reader.config.hidden_size +
                        len(targets)*(2*reader.config.hidden_size+2*reader.config.head_dim)+8) * dtype.itemsize * 1.2
    if shutil.disk_usage(output).free < estimate:
        raise ValueError(f'Insufficient disk: estimated additional workspace {estimate/2**30:.1f} GiB')
    _json(output / 'launch.json', dict(common, targets=targets, tokens=tokens, samples=len(records),
                                      estimated_workspace_gib=estimate/2**30))
    feature_records = {i: [] for i in targets}
    for i in targets:
        folder = output / f'layer-{i:04d}'
        folder.mkdir()
        _json(folder / 'incomplete.json', {'layer': i})
    boundaries = output / 'boundaries'
    boundaries.mkdir()
    completed = []
    with torch.inference_mode():
        embedding = reader.tensor(PREFIX+'embed_tokens.weight') if start_layer == 0 else None
        rotary = native.Qwen4MoeTextRotaryEmbedding(reader.config).to(device)
        for first in range(start_layer, targets[-1]+1, args.layer_group_size):
            last = min(first+args.layer_group_size-1, targets[-1])
            progress('load_group', first_layer=first, last_layer=last)
            layers = [reader.decoder(i, device=device, dtype=dtype) for i in range(first,last+1)]
            pending = boundaries / f'.after-{last:04d}.pending'
            pending.mkdir()
            _json(pending / 'incomplete.json', {'after_layer': last})
            new_records = []
            group_started = time.monotonic()
            for n, r in enumerate(records):
                p = _record_path(source, r)
                # Recheck at use, including resumed files (protect against changed source).
                if boundary_records is not None and _hash(p) != boundary_records[n]['state_sha256']:
                    raise ValueError('Boundary changed during extraction')
                data = torch.load(p, weights_only=True, map_location='cpu')
                ids = data['input_ids'].to(device)
                if first == 0:
                    hidden = torch.nn.functional.embedding(data['input_ids'], embedding).to(dtype)
                    hidden = hidden.repeat(1,1,reader.config.hc_count).to(device)
                else:
                    hidden = data['hidden'].to(device)
                positions = torch.arange(ids.shape[1],device=device).view(1,1,-1)
                mask = torch.arange(ids.shape[1]+1,device=device).unsqueeze(0)
                for i, layer in zip(range(first,last+1), layers, strict=True):
                    rope = rotary(hidden, positions)
                    captured = {}
                    if i in feature_records:
                        def capture(module, positional, result):
                            captured.update(hidden_states=positional[0].cpu(), target=result[0].cpu(),
                                            cos=positional[1][0].cpu(), sin=positional[1][1].cpu())
                        handle = layer.self_attn.register_forward_hook(capture)
                    try:
                        hidden = layer(hidden, rope, attention_mask=mask, cache=None, ple_input_ids=ids)
                    finally:
                        if i in feature_records:
                            handle.remove()
                    if i in feature_records:
                        if not all(torch.isfinite(t).all() for t in captured.values()) or len(captured)!=4:
                            raise ValueError('Invalid teacher features')
                        path = output / f'layer-{i:04d}' / r['path']
                        _save_tensor(path, captured)
                        feature_records[i].append(dict(r, sha256=_hash(path)))
                state = {'hidden':hidden.cpu(), 'input_ids':data['input_ids']}
                _check_state(state, r, reader.config, dtype)
                _save_tensor(pending/r['path'], state)
                new_records.append(dict(r, state_sha256=_hash(pending/r['path'])))
                if (n+1)%50 == 0 or n+1 == len(records):
                    progress('teacher_group', first_layer=first, last_layer=last, samples=n+1,
                             total_samples=len(records), group_elapsed_seconds=time.monotonic()-group_started)
            if _hash(args.input) != signature['source_sha256']:
                raise ValueError('Input changed during extraction')
            # Publish one immutable complete generation before retiring the old one.
            bm = dict(format='qwen4-logkv-block-boundary-v1', signature=signature, after_layer=last,
                      records=new_records, rejected=dict(rejected), code_commit=common['code_commit'])
            _json(pending/'manifest.json', bm)
            _json(pending/'complete.json', {'manifest_sha256':_hash(pending/'manifest.json')})
            (pending/'incomplete.json').unlink()
            committed = boundaries / f'after-{last:04d}'
            pending.rename(committed)
            _json(output/'latest-boundary.json', {'path':str(committed), 'after_layer':last,
                                                'manifest_sha256':_hash(committed/'manifest.json')})
            for i in targets:
                if first <= i <= last:
                    fm = dict(common, format='qwen4-logkv-attention-cache-v1', layer=i, records=feature_records[i])
                    folder = output/f'layer-{i:04d}'
                    _json(folder/'manifest.json', fm)
                    (folder/'incomplete.json').unlink()
                    completed.append(i)
            old = own_boundary
            source, own_boundary, boundary_records = committed, committed, new_records
            if old is not None:
                shutil.rmtree(old)
            if first == 0:
                shutil.rmtree(output/'tokens')
                del embedding
            del layers, layer, hidden, state, data, captured
            if device.type=='cuda':
                torch.cuda.empty_cache()
            progress('group_completed', first_layer=first, last_layer=last, completed_layers=completed,
                     boundary=str(committed), group_elapsed_seconds=time.monotonic()-group_started)
    result = dict(common, layers=targets, samples=len(records), tokens=tokens,
                  latest_boundary=str(own_boundary), elapsed_seconds=time.monotonic()-started,
                  peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0)
    _json(output/'complete.json',result)
    (output/'incomplete.json').unlink()
    progress('completed', **{k:result[k] for k in ('layers','samples','tokens','latest_boundary','peak_allocated_gib')})
    return result
