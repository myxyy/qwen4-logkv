"""Text-only, batch-one evaluation of native Qwen4 with selected LogKV QSAs.

Inference only. Experts can reside with their assigned GPU layer or use a bounded
CPU-backed weight cache. Uses native residual/PLE/DeltaNet/router modules.
"""
from collections import OrderedDict
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import json

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding,
)

from .qwen_attention import QwenLogKVAttention
from .inference_placement import parse_devices, plan_layers
from .training_runtime import _hash
from .weights import PREFIX, WeightReader


class ExpertWeightCache:
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.bytes = 0
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key, gate_up, down, device, dtype):
        key = (*key, str(device), str(dtype))
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self.misses += 1
        size = (gate_up.numel() + down.numel()) * dtype.itemsize
        while self.entries and self.bytes + size > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            self.bytes -= sum(t.numel() * t.element_size() for t in old)
        pair = (gate_up.to(device=device, dtype=dtype), down.to(device=device, dtype=dtype))
        if size <= self.max_bytes:
            self.entries[key] = pair
            self.bytes += size
        return pair


class OffloadedExperts(nn.Module):
    def __init__(self, gate_up, down, act_fn, layer, weight_cache):
        super().__init__()
        # Deliberately not Parameters/buffers: module.to() must not move all experts.
        self.gate_up = gate_up.detach().cpu()
        self.down = down.detach().cpu()
        self.act_fn = act_fn
        self.layer = layer
        self.weight_cache = weight_cache
        self.num_experts = gate_up.shape[0]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled():
            raise RuntimeError('Expert offload supports inference only')
        output = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hits = (mask.sum(dim=(-1, -2)) > 0).nonzero().flatten().tolist()
        for expert in hits:
            if expert == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[expert])
            gate_up, down = self.weight_cache.get((self.layer, expert), self.gate_up[expert],
                self.down[expert], hidden_states.device, hidden_states.dtype)
            gate, up = F.linear(hidden_states[token_idx], gate_up).chunk(2, -1)
            values = F.linear(self.act_fn(gate) * up, down)
            values = values * top_k_weights[token_idx, top_k_pos, None]
            output.index_add_(0, token_idx, values.to(output.dtype))
        return output


class ConvertedAttention(nn.Module):
    def __init__(self, adapter, layer):
        super().__init__()
        self.adapter, self.layer = adapter, layer

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if cache is None:
            return self.adapter(hidden_states, position_embeddings), None
        if not hasattr(cache, 'logkv_states'):
            cache.logkv_states = {}
        output, state = self.adapter.forward_stream(hidden_states, position_embeddings,
                                                    cache.logkv_states.get(self.layer))
        cache.logkv_states[self.layer] = state
        return output, None


@dataclass
class InferenceState:
    mode: str
    cache: object
    offset: int = 0

    def fork(self):
        """Isolate all in-place DeltaNet/PLE/native/LogKV cache updates for a turn."""
        return copy.deepcopy(self)


class FullTextInference(nn.Module):
    def __init__(self, snapshot, *, layer=3, device='cuda:0', dtype=torch.float32,
                 expert_cache_gib=6, checkpoint=None, progress=None, previous_checkpoints=None,
                 recovery_checkpoint=None, single_mode=None, devices=None,
                 expert_placement='offload', memory_reserve_gib=1.):
        super().__init__()
        if single_mode not in (None, 'base', 'initial', 'recovered'):
            raise ValueError('Single model mode must be base, initial, or recovered')
        self.single_mode = single_mode
        self.reader = reader = WeightReader(snapshot)
        reader.check_layer(layer)
        self.config, self.layer = reader.config, layer
        names = parse_devices(','.join(map(str, devices)) if devices is not None else str(device))
        self.devices = [torch.device(name) for name in names]
        self.device, self.output_device, self.dtype = self.devices[0], self.devices[-1], dtype
        if (len(names) > 1 or expert_placement != 'offload') and single_mode is None:
            raise ValueError('Model partitioning/resident experts require a single model mode')
        if memory_reserve_gib < 0 or expert_placement not in ('auto', 'resident', 'offload'):
            raise ValueError('Invalid expert placement or memory reserve')
        for target in self.devices:
            if target.type == 'cuda' and (not torch.cuda.is_available() or target.index >= torch.cuda.device_count()):
                raise ValueError(f'Unavailable CUDA device: {target}')
            if target.type == 'cuda' and dtype == torch.bfloat16:
                with torch.cuda.device(target):
                    if not torch.cuda.is_bf16_supported():
                        raise ValueError(f'BF16 is not supported on {target}')
        self.trace = None
        self.mode = single_mode or 'base'
        specifications, recovered_weights = {}, None
        if single_mode is not None:
            specifications, recovered_weights = self._single_model_sources(
                checkpoint, previous_checkpoints, recovery_checkpoint)
        self.layer_devices = [self.device] * self.config.num_hidden_layers
        self.resident_layers = set()
        self.placement = None
        self.embedding_on_device = len(names) > 1 or expert_placement != 'offload'
        cache_limits = {name: int(expert_cache_gib * 2**30) for name in names}
        if single_mode is not None:
            sizes = reader.inference_sizes(dtype, specifications)
            if not self.embedding_on_device:
                sizes['front_bytes'] = 0
            cpu_budget = sum(sizes['dense_bytes']) + sum(sizes['expert_bytes']) + sizes['front_bytes'] + sizes['tail_bytes'] + cache_limits[names[0]] + 1
            capacities = [int(torch.cuda.mem_get_info(target)[0] - memory_reserve_gib * 2**30)
                          if target.type == 'cuda' else cpu_budget for target in self.devices]
            self.placement = plan_layers(**sizes, capacities=capacities,
                cache_bytes=int(expert_cache_gib * 2**30), policy=expert_placement)
            self.layer_devices = [self.devices[i] for i in self.placement['layer_devices']]
            self.resident_layers = set(self.placement['resident_layers'])
            for name, segment in zip(names, self.placement['segments']):
                segment['device'] = name
                cache_limits[name] = segment['cache_bytes']
            self.placement.update(dtype=str(dtype), policy=expert_placement,
                memory_reserve_gib=memory_reserve_gib, ple_storage='cpu',
                embedding_device=str(self.device) if self.embedding_on_device else 'cpu',
                output_device=str(self.output_device), offloaded_layers=[i for i in range(self.config.num_hidden_layers)
                    if i not in self.resident_layers])
            if progress:
                progress({'event': 'placement', **self.placement})
        self.weight_caches = {name: ExpertWeightCache(limit) for name, limit in cache_limits.items()}
        self.weight_cache = self.weight_caches[names[0]]  # Legacy single-device evaluator API.
        embedding = reader.tensor(PREFIX + 'embed_tokens.weight')
        self.embedding_weight = embedding.to(device=self.device, dtype=dtype) if self.embedding_on_device else embedding
        self.layers = nn.ModuleList()
        for index in range(self.config.num_hidden_layers):
            target = self.layer_devices[index]
            def transform(module, index=index):
                if index not in self.resident_layers:
                    prefix = f'{PREFIX}layers.{index}.mlp.experts.'
                    module.mlp.experts = OffloadedExperts(reader.tensor(prefix + 'gate_up_proj'),
                        reader.tensor(prefix + 'down_proj'), module.mlp.experts.act_fn, index,
                        self.weight_caches[str(self.layer_devices[index])])
            block = reader.decoder(index, device=target, dtype=dtype, transform=transform)
            if index in specifications:
                path, meta = specifications[index]
                sig = meta['signature']
                adapter = QwenLogKVAttention(block.self_attn, chunk_size=sig['chunk_size'],
                                             no_level_bias=sig['no_level_bias'])
                if recovered_weights is None:
                    weights = torch.load(path / 'state.pt', map_location='cpu', weights_only=True,
                                         mmap=True)['model']
                else:
                    prefix = f'{index}.'
                    weights = {k[len(prefix):]: v for k, v in recovered_weights.items() if k.startswith(prefix)}
                adapter.load_state_dict(weights, strict=True)
                # Replace immediately: do not retain native/initial/other recovery banks.
                block.self_attn = ConvertedAttention(adapter, index)
            self.layers.append(block)
            block.mlp.gate.register_forward_hook(self._router_hook(index))
            if progress:
                progress({'event': 'load_layer', 'layer': index, 'device': str(target),
                          'experts': 'resident' if index in self.resident_layers else 'offload'})
        self.rotary = Qwen4MoeTextRotaryEmbedding(self.config).to(self.device)
        self.mixer = reader.module(lambda: Qwen4MoeTextGatedResidual(self.config, use_combine=False),
            PREFIX + 'hyper_connection_mixer.', device=self.output_device, dtype=dtype)
        self.head = reader.module(lambda: nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False),
                                  'lm_head.', device=self.output_device, dtype=dtype)
        if single_mode is not None:
            self.layers[layer].self_attn.register_forward_hook(self._attention_hook)
            self.requires_grad_(False).eval()
            return
        self.native_attention = self.layers[layer].self_attn
        self.checkpoint_metadata = None
        chunk_size, no_level_bias = 4, False
        saved = None
        if checkpoint is not None:
            meta, saved = self._read_checkpoint(checkpoint, layer)
            signature = meta['signature']
            chunk_size, no_level_bias = signature['chunk_size'], signature['no_level_bias']
            self.checkpoint_metadata = meta
        def adapter():
            return QwenLogKVAttention(self.native_attention, chunk_size=chunk_size, no_level_bias=no_level_bias)
        self.untrained = ConvertedAttention(adapter(), layer)
        self.distilled = ConvertedAttention(adapter(), layer) if saved is not None else None
        if saved is not None:
            self.distilled.adapter.load_state_dict(saved['model'], strict=True)
        self.previous_native = nn.ModuleDict()
        self.previous_distilled = nn.ModuleDict()
        self.previous_metadata = {}
        for path in previous_checkpoints or []:
            meta = json.loads((path / 'complete.json').read_text())
            index = meta['signature']['layer']
            reader.check_layer(index)
            if index >= layer or str(index) in self.previous_native:
                raise ValueError('Previous checkpoints must identify distinct earlier QSA layers')
            meta, state = self._read_checkpoint(path, index)
            sig = meta['signature']
            native = self.layers[index].self_attn
            converted = ConvertedAttention(QwenLogKVAttention(native, chunk_size=sig['chunk_size'],
                no_level_bias=sig['no_level_bias']), index)
            converted.adapter.load_state_dict(state['model'], strict=True)
            self.previous_native[str(index)] = native
            self.previous_distilled[str(index)] = converted
            self.previous_metadata[str(index)] = meta
        for attention in (self.native_attention, self.untrained, self.distilled):
            if attention is not None:
                attention.register_forward_hook(self._attention_hook)
        self.requires_grad_(False).eval()
        self.recovered = nn.ModuleDict()
        self.recovery_metadata = None
        self.recovery_variants = nn.ModuleDict()
        self.recovery_metadata_by_mode = {}
        if recovery_checkpoint is not None:
            self.load_recovery(recovery_checkpoint)

    def load_recovery(self, path, *, mode='recovered'):
        """Load a separate joint checkpoint while preserving all comparison modes."""
        if self.single_mode is not None:
            raise ValueError('Single-model inference cannot load additional model banks')
        if (not mode or '.' in mode or mode in ('base', 'untrained', 'distilled', 'previous', 'combined')
                or mode in self.recovery_variants):
            raise ValueError('Recovery mode must be a new, nonreserved module name')
        expected = {int(k): v['sha256'] for k, v in self.previous_metadata.items()}
        if self.checkpoint_metadata is not None:
            expected[self.layer] = self.checkpoint_metadata['sha256']
        meta = self._recovery_metadata(path, expected)
        originals = {**dict(self.previous_distilled.items()), str(self.layer): self.distilled}
        recovered = nn.ModuleDict({k: ConvertedAttention(copy.deepcopy(v.adapter), int(k))
                                   for k, v in originals.items()})
        adapters = nn.ModuleDict({k: v.adapter for k, v in recovered.items()})
        state = torch.load(path / 'state.pt', map_location='cpu', weights_only=True)
        adapters.load_state_dict(state['model'], strict=True)
        recovered.requires_grad_(False).eval()
        recovered[str(self.layer)].register_forward_hook(self._attention_hook)
        self.recovery_variants[mode] = recovered
        self.recovery_metadata_by_mode[mode] = meta
        if mode == 'recovered':
            self.recovered = recovered
            self.recovery_metadata = meta

    def _recovery_metadata(self, path, expected):
        meta = json.loads((path / 'complete.json').read_text())
        sig = meta['signature']
        actual = {s['layer']: s['sha256'] for s in sig.get('initial_checkpoints', [])}
        if (sig.get('stage') != 'joint-logit-kl-v1' or sig['revision'] != self.reader.snapshot.name
                or actual != expected or sorted(sig['layers']) != sorted(expected)
                or _hash(path / 'state.pt') != meta['sha256']):
            raise ValueError('Recovery checkpoint provenance mismatch')
        return meta

    def _checkpoint_metadata(self, path, layer):
        meta = json.loads((path / 'complete.json').read_text())
        if _hash(path / 'state.pt') != meta['sha256']:
            raise ValueError('Checkpoint hash mismatch')
        signature = meta['signature']
        if (signature['layer'] != layer or signature['revision'] != self.reader.snapshot.name
                or signature['stage'] != 'attention-local-v1'):
            raise ValueError('Checkpoint/model/layer mismatch')
        return meta

    def _read_checkpoint(self, path, layer):
        return self._checkpoint_metadata(path, layer), torch.load(path / 'state.pt', map_location='cpu', weights_only=True)

    def _single_model_sources(self, checkpoint, previous_checkpoints, recovery_checkpoint):
        """Validate provenance before GPU allocation; load only the chosen weights."""
        if self.single_mode == 'base':
            if checkpoint is not None or previous_checkpoints or recovery_checkpoint is not None:
                raise ValueError('Single base model does not use checkpoints')
            return {}, None
        if checkpoint is None:
            raise ValueError('Single converted model requires an initial checkpoint')
        specs = {self.layer: (checkpoint, self._checkpoint_metadata(checkpoint, self.layer))}
        for path in previous_checkpoints or []:
            index = json.loads((path / 'complete.json').read_text())['signature']['layer']
            self.reader.check_layer(index)
            if index >= self.layer or index in specs:
                raise ValueError('Previous checkpoints must identify distinct earlier QSA layers')
            specs[index] = (path, self._checkpoint_metadata(path, index))
        self.checkpoint_metadata = specs[self.layer][1]
        self.previous_metadata = {str(k): v[1] for k, v in specs.items() if k != self.layer}
        if self.single_mode == 'initial':
            if recovery_checkpoint is not None:
                raise ValueError('Single initial model does not use recovery weights')
            return specs, None
        if recovery_checkpoint is None:
            raise ValueError('Single recovered model requires a recovery checkpoint')
        self.recovery_metadata = self._recovery_metadata(recovery_checkpoint,
            {k: v[1]['sha256'] for k, v in specs.items()})
        # mmap also avoids reading optimizer tensors into RAM for inference.
        weights = torch.load(recovery_checkpoint / 'state.pt', map_location='cpu',
                             weights_only=True, mmap=True)['model']
        if {k.split('.')[0] for k in weights} != {str(k) for k in specs}:
            raise ValueError('Recovery weights do not match selected layers')
        return specs, weights

    def _router_hook(self, layer):
        def hook(module, args, output):
            if self.trace is not None:
                self.trace['routers'][layer] = {'input': args[0].detach().float().cpu(),
                    'logits': output[0].detach().float().cpu(), 'indices': output[2].detach().cpu()}
        return hook

    def _attention_hook(self, module, args, output):
        if self.trace is not None:
            self.trace['attention'] = output[0].detach().float().cpu()

    def set_mode(self, mode):
        if self.single_mode is not None:
            if mode != self.single_mode:
                raise ValueError('Single-model inference mode is fixed at startup')
            return
        options = {'base': self.native_attention, 'untrained': self.untrained, 'distilled': self.distilled}
        if self.previous_native:
            options.update(previous=self.native_attention, combined=self.distilled)
        options.update({name: bank[str(self.layer)] for name, bank in self.recovery_variants.items()})
        if mode not in options or options[mode] is None:
            raise ValueError('Unavailable model mode')
        self.layers[self.layer].self_attn = options[mode]
        for index, native in self.previous_native.items():
            self.layers[int(index)].self_attn = (self.recovery_variants[mode][index] if mode in self.recovery_variants else
                self.previous_distilled[index] if mode in ('previous', 'combined') else native)
        self.mode = mode

    def new_state(self):
        return InferenceState(self.mode, DynamicCache(config=self.config))

    def synchronize(self):
        for device in self.devices:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)

    @torch.inference_mode()
    def forward_tokens(self, ids, *, state=None, logits_to_keep=1, trace=False):
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
            raise ValueError('Only nonempty, unpadded batch-one text is supported')
        if state is not None and state.mode != self.mode:
            raise ValueError('State belongs to a different model mode')
        offset = 0 if state is None else state.offset
        cache = None if state is None else state.cache
        ids = ids.to(self.device)
        hidden = F.embedding(ids.to(self.embedding_weight.device), self.embedding_weight).to(device=self.device, dtype=self.dtype)
        rope = self.rotary(hidden, torch.arange(offset, offset + ids.shape[1], device=self.device).view(1, 1, -1))
        # Native QSA cache at the replaced layer remains unused. Use explicit total
        # positions, not cache.get_seq_length() inferred from that first QSA layer.
        mask = torch.arange(offset + ids.shape[1] + 1, device=self.device).unsqueeze(0)
        hidden = hidden.repeat(1, 1, self.config.hc_count)
        self.trace = {'routers': {}} if trace else None
        try:
            inputs = {self.device: (ids, rope, mask)}
            for block, device in zip(self.layers, self.layer_devices):
                with torch.cuda.device(device) if device.type == 'cuda' else nullcontext():
                    hidden = hidden.to(device)
                    if device not in inputs:
                        inputs[device] = (ids.to(device), tuple(t.to(device) for t in rope), mask.to(device))
                    local_ids, local_rope, local_mask = inputs[device]
                    hidden = block(hidden, local_rope, attention_mask=local_mask, cache=cache, ple_input_ids=local_ids)
            hidden = self.mixer(hidden)
            if logits_to_keep:
                hidden = hidden[:, -logits_to_keep:]
            logits = self.head(hidden).float()
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite model logits')
            if state is not None:
                state.offset += ids.shape[1]
            return logits, self.trace
        finally:
            self.trace = None
