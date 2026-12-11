"""Read only the required modules from the pinned safetensors snapshot."""
import json
import math
import re

import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention, Qwen4MoeTextDecoderLayer,
)

PREFIX = 'model.language_model.'


class ShardedEmbedding(nn.Module):
    """Frozen exact CPU lookup without concatenating the ~41 GB PLE table.

    Only requested rows cross to the execution device. Tensor files are memory
    mapped; the operating system can reclaim pages between lookups.
    """
    def __init__(self, snapshot, shards, *, dtype):
        super().__init__()
        self.snapshot, self.shards, self.dtype = snapshot, shards, dtype
        self.register_buffer('weight', torch.empty(0, dtype=dtype), persistent=False)
        self.ranges = []
        start = 0
        for name, filename in shards:
            with safe_open(snapshot / filename, framework='pt', device='cpu') as f:
                rows, width = f.get_slice(name).get_shape()
            self.ranges.append((start, start + rows, width, name, filename))
            start += rows
        self.num_embeddings = start

    def forward(self, ids):
        flat = ids.detach().cpu().reshape(-1)
        if flat.numel() and (flat.min() < 0 or flat.max() >= self.num_embeddings):
            raise ValueError('Embedding ID out of bounds')
        out = torch.empty(flat.numel(), self.ranges[0][2], dtype=self.dtype)
        for start, end, _, name, filename in self.ranges:
            selected = ((flat >= start) & (flat < end)).nonzero().flatten()
            if selected.numel():
                with safe_open(self.snapshot / filename, framework='pt', device='cpu') as f:
                    out[selected] = f.get_tensor(name).index_select(0, flat[selected] - start).to(self.dtype)
        return out.reshape(*ids.shape, -1).to(ids.device)


class WeightReader:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.config = AutoConfig.from_pretrained(snapshot, local_files_only=True).text_config
        self.config._attn_implementation = 'eager'
        self.config._experts_implementation = 'eager'
        self.index = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']

    def tensor(self, name):
        with safe_open(self.snapshot / self.index[name], framework='pt', device='cpu') as f:
            return f.get_tensor(name)

    def inference_sizes(self, dtype, converted_layers=()):
        """Read shapes only; exclude CPU PLE storage and unused native QSA weights."""
        dense = [0] * self.config.num_hidden_layers
        experts = [0] * self.config.num_hidden_layers
        front = tail = 0
        groups = {}
        for name, filename in self.index.items():
            groups.setdefault(filename, []).append(name)
        kept = ('q_proj.', 'k_proj.', 'v_proj.', 'o_proj.', 'q_norm.', 'k_norm.')
        integer_sizes = {'BOOL': 1, 'U8': 1, 'I8': 1, 'I16': 2, 'I32': 4, 'I64': 8,
                         'U16': 2, 'U32': 4, 'U64': 8}
        for filename, names in groups.items():
            with safe_open(self.snapshot / filename, framework='pt', device='cpu') as f:
                for name in names:
                    match = re.fullmatch(re.escape(PREFIX) + r'layers\.(\d+)\.(.+)', name)
                    if match:
                        index, key = int(match[1]), match[2]
                        if index >= len(dense) or '.ngram_embedding.' in key:
                            continue
                        if index in converted_layers and key.startswith('self_attn.'):
                            if not key[len('self_attn.'):].startswith(kept):
                                continue
                        view = f.get_slice(name)
                        itemsize = integer_sizes.get(view.get_dtype(), dtype.itemsize)
                        size = math.prod(view.get_shape()) * (4 if key.endswith('A_log') else itemsize)
                        (experts if key.startswith('mlp.experts.') else dense)[index] += size
                    elif name == PREFIX + 'embed_tokens.weight':
                        front += math.prod(f.get_slice(name).get_shape()) * dtype.itemsize
                    elif name.startswith(('lm_head.', PREFIX + 'hyper_connection_mixer.')):
                        tail += math.prod(f.get_slice(name).get_shape()) * dtype.itemsize
        return {'dense_bytes': dense, 'expert_bytes': experts, 'front_bytes': front, 'tail_bytes': tail}

    def module(self, factory, prefix, *, device, dtype, transform=None):
        with torch.device('meta'):
            module = factory()
        # Replace only the storage/lookup of the PLE table. Native hash, norm,
        # convolution and four-stream gating are executed unchanged.
        for name, child in list(module.named_modules()):
            if name.endswith('ngram_embedding'):
                pattern = re.compile(re.escape(prefix + name) + r'\.shard_(\d+)\.weight$')
                shards = [(int(m[1]), key, value) for key, value in self.index.items()
                          if (m := pattern.fullmatch(key))]
                if not shards:
                    raise ValueError('No PLE embedding shards found')
                module.set_submodule(name, ShardedEmbedding(self.snapshot,
                    [(key, value) for _, key, value in sorted(shards)], dtype=dtype))
        if transform is not None:
            transform(module)
        state = {}
        for key in module.state_dict():
            value = self.tensor(prefix + key)
            # DeltaNet's log decay is evaluated in FP32 by the native model.
            target_dtype = torch.float32 if key.endswith('A_log') else dtype
            state[key] = value.to(device=device, dtype=target_dtype if value.is_floating_point() else value.dtype)
        module.load_state_dict(state, strict=True, assign=True)
        module.to(device=device).requires_grad_(False).eval()
        return module

    def attention(self, layer, *, device='cpu', dtype=torch.float32):
        self.check_layer(layer)
        return self.module(lambda: Qwen4MoeTextAttention(self.config, layer),
                           f'{PREFIX}layers.{layer}.self_attn.', device=device, dtype=dtype)

    def decoder(self, layer, *, device, dtype, transform=None):
        return self.module(lambda: Qwen4MoeTextDecoderLayer(self.config, layer),
                           f'{PREFIX}layers.{layer}.', device=device, dtype=dtype, transform=transform)

    def check_layer(self, layer):
        if not 0 <= layer < self.config.num_hidden_layers or self.config.layer_types[layer] != 'indexed_attention':
            raise ValueError('layer must identify a QSA layer (zero-based, e.g. 3, 7, 11)')
