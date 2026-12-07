"""Qwen4 QSA projection adapter. Load settings before importing this module.

Preserves Qwen's query gate, Q/K RMSNorm and supplied partial M-RoPE.
The caller owns streaming state; this is not a Transformers Cache replacement.
"""
from dataclasses import dataclass
import copy

import torch
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb, repeat_kv

from .logkv.attention import LogKV


@dataclass
class AttentionState:
    offset: int
    payload: object


class QwenLogKVAttention(nn.Module):
    def __init__(self, source, *, chunk_size=4, no_level_bias=False):
        super().__init__()
        if source.attention_dropout:
            raise ValueError('Only zero attention dropout is supported')
        self.heads = source.config.num_attention_heads
        self.head_dim = source.head_dim
        self.groups = source.num_key_value_groups
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            setattr(self, name, copy.deepcopy(getattr(source, name)))
        # Norms remain frozen; all projection parameters (including Q gate) train.
        self.requires_grad_(True)
        self.q_norm.requires_grad_(False)
        self.k_norm.requires_grad_(False)
        with torch.device('meta'):
            self.core = LogKV(self.heads * self.head_dim, chunk_size, num_heads=self.heads,
                              self_slot=True, no_level_bias=no_level_bias)
        for name in ('lq', 'lk', 'lv', 'lo'):
            setattr(self.core, name, nn.Identity())

    def _project(self, x, position_embeddings):
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError('Expected nonempty unpadded [batch, sequence, hidden]')
        b, n, _ = x.shape
        q, gate = self.q_proj(x).view(b, n, self.heads, 2 * self.head_dim).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, n, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, n, -1, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        # Higher-level compressed states are query-dependent: Q heads, not KV heads.
        q, k, v = [t.reshape(b * self.heads, n, self.head_dim) for t in
                   (q, repeat_kv(k, self.groups), repeat_kv(v, self.groups))]
        return q, k, v, gate.reshape(b, n, -1)

    def _output(self, out, gate):
        b, n, _ = gate.shape
        out = out.view(b, self.heads, n, self.head_dim).transpose(1, 2).reshape(b, n, -1)
        return self.o_proj(out * torch.sigmoid(gate))

    def forward(self, x, position_embeddings):
        q, k, v, gate = self._project(x, position_embeddings)
        contexts = []
        nq, nk, nv = q, k, v
        c = self.core.chunk_size
        while nq.shape[1]:
            contexts.append((0, nk, nv))
            chunks = nq.shape[1] // c
            if not chunks:
                break
            shape = (q.shape[0] * chunks, c, self.head_dim)
            nq, nk, nv = self.core.compressor(*[
                t[:, :chunks * c].reshape(shape) for t in (nq, nk, nv)])
            nq, nk, nv = [t.reshape(q.shape[0], chunks, self.head_dim) for t in (nq, nk, nv)]
        return self._output(self.core._attend_full_contexts(q, k, v, contexts), gate)

    def forward_stream(self, x, position_embeddings, state=None):
        """Positions supplied by caller must start at state.offset (zero initially)."""
        q, k, v, gate = self._project(x, position_embeddings)
        out, payload = self.core._attend(q, k, v, None if state is None else state.payload)
        return self._output(out, gate), AttentionState(
            (0 if state is None else state.offset) + x.shape[1], payload)
