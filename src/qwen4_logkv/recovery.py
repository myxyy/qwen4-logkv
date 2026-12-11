"""Joint QSA recovery with frozen native blocks and actual student routing.

Expert VJPs are recomputed one expert at a time. CPU-backed weights are never
saved on the autograd tape, so cache eviction also bounds backward GPU storage.
Load settings before importing this module.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .full_inference import OffloadedExperts


class _FrozenExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, indices, scores, module):
        ctx.module = module
        ctx.save_for_backward(hidden, indices, scores)
        return OffloadedExperts.forward(module, hidden, indices, scores)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, indices, scores = ctx.saved_tensors
        module = ctx.module
        grad_hidden, grad_scores = torch.zeros_like(hidden), torch.zeros_like(scores)
        # Same discrete routing as forward; differentiate the selected scores.
        for expert in indices.unique().tolist():
            if expert == module.num_experts:
                continue
            token, slot = torch.where(indices == expert)
            gate_up, down = module.weight_cache.get((module.layer, expert),
                module.gate_up[expert], module.down[expert], hidden.device, hidden.dtype)
            with torch.enable_grad():
                x = hidden[token].detach().requires_grad_(True)
                w = scores[token, slot].detach().requires_grad_(True)
                gate, up = F.linear(x, gate_up).chunk(2, -1)
                output = F.linear(module.act_fn(gate) * up, down) * w[:, None]
                dx, dw = torch.autograd.grad(output, (x, w), grad_output[token])
            grad_hidden.index_add_(0, token, dx)
            grad_scores[token, slot] = dw
        return grad_hidden, None, grad_scores, None


class RecoveryExperts(OffloadedExperts):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            return _FrozenExperts.apply(hidden_states, top_k_index, top_k_weights, self)
        return super().forward(hidden_states, top_k_index, top_k_weights)


def resolve_trainable_layers(converted_layers, trainable_layers=None):
    available = sorted(converted_layers)
    selected = available if trainable_layers is None else sorted(trainable_layers)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available):
        raise ValueError('Trainable layers must be a nonempty, unique subset of converted layers')
    return selected


def enable_recovery(engine, trainable_layers=None):
    """Keep all converted attention active, updating only selected Q/K/V/O."""
    if engine.distilled is None:
        raise ValueError('Recovery requires trained attention checkpoints')
    selected = resolve_trainable_layers(
        [engine.layer] + [int(k) for k in engine.previous_distilled], trainable_layers)
    for block in engine.layers:
        old = block.mlp.experts
        block.mlp.experts = RecoveryExperts(old.gate_up, old.down, old.act_fn,
                                           old.layer, old.weight_cache)
    engine.requires_grad_(False)
    adapters = nn.ModuleDict({**{k: v.adapter for k, v in engine.previous_distilled.items()},
                              str(engine.layer): engine.distilled.adapter})
    for layer in selected:
        adapter = adapters[str(layer)]
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            getattr(adapter, name).requires_grad_(True)
    engine.recovery_trainable_layers = tuple(selected)
    engine.set_mode('combined' if engine.previous_native else 'distilled')
    return adapters


def forward_hidden(engine, ids, *, checkpoint_blocks=True):
    """Full differentiable, unpadded prefill; no inference KV state is reused."""
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError('Expected nonempty batch-one input IDs')
    ids = ids.to(engine.device)
    hidden = F.embedding(ids.cpu(), engine.embedding_weight).to(engine.device, engine.dtype)
    rope = engine.rotary(hidden, torch.arange(ids.shape[1], device=engine.device).view(1, 1, -1))
    mask = torch.arange(ids.shape[1] + 1, device=engine.device).unsqueeze(0)
    hidden = hidden.repeat(1, 1, engine.config.hc_count)
    first = min(getattr(engine, 'recovery_trainable_layers',
                        [engine.layer] + [int(k) for k in engine.previous_distilled]))
    for index, block in enumerate(engine.layers):
        def execute(value, block=block):
            return block(value, rope, attention_mask=mask, cache=None, ple_input_ids=ids)
        if index < first:
            with torch.no_grad():
                hidden = execute(hidden)
        elif checkpoint_blocks and torch.is_grad_enabled():
            # Reentrant checkpoint needs a grad-carrying input at the first trainable block.
            if index == first:
                hidden = hidden.detach().requires_grad_(True)
            hidden = checkpoint(execute, hidden, use_reentrant=True)
        else:
            hidden = execute(hidden)
    return engine.mixer(hidden)


def logit_kl(engine, hidden, teacher_logp, positions, *, chunk_size=8, backward=False):
    """Exact full-vocabulary KL at selected positions, with bounded head workspace.

    When backward=True, accumulate dLoss/dHidden per chunk then backpropagate once
    through the decoder. This equals a single mean KL, without retaining V logits.
    """
    selected = hidden[:, positions]
    leaf = selected.detach().requires_grad_(True) if backward else selected
    total = 0.0
    count = len(positions)
    for start in range(0, count, chunk_size):
        logits = engine.head(leaf[:, start:start + chunk_size]).float()
        target = teacher_logp[:, start:start + chunk_size].to(logits.device)
        loss = (target.exp() * (target - logits.log_softmax(-1))).sum() / count
        total += loss.detach().item()
        if backward:
            loss.backward()
    if backward:
        selected.backward(leaf.grad)
    return total
