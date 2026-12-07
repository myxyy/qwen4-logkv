"""Short attention-only smoke; random inputs do not measure language quality."""
import argparse
from contextlib import nullcontext
import json
import time

from qwen4_logkv.settings import load_settings

settings = load_settings()

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextAttention, Qwen4MoeTextRotaryEmbedding
from qwen4_logkv.qwen_attention import QwenLogKVAttention
from qwen4_logkv.weights import WeightReader

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--device', default='cuda:0')
p.add_argument('--layer', type=int, default=3)
p.add_argument('--length', type=int, default=4096)
p.add_argument('--random-weights', action='store_true', help='architecture/resource smoke only')
p.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
args = p.parse_args()
torch.manual_seed(42)
reader = WeightReader(settings.model_path)
reader.check_layer(args.layer)
source = (Qwen4MoeTextAttention(reader.config, args.layer) if args.random_weights
          else reader.attention(args.layer)).to(args.device).eval().requires_grad_(False)
student = QwenLogKVAttention(source).to(args.device)
x = torch.randn(1, args.length, reader.config.hidden_size, device=args.device)
rotary = Qwen4MoeTextRotaryEmbedding(reader.config).to(args.device)
rope = rotary(x, torch.arange(args.length, device=args.device).view(1, 1, -1))
mask = torch.arange(args.length + 1, device=args.device).view(1, -1)
dtype = torch.bfloat16 if args.precision == 'bf16' and torch.device(args.device).type == 'cuda' else torch.float32
def context():
    return torch.autocast('cuda', dtype=dtype) if dtype == torch.bfloat16 else nullcontext()
with torch.no_grad(), context():
    target = source(x, rope, attention_mask=mask)[0].float()
    full = student(x, rope)
    pieces, state = [], None
    for start in range(0, args.length, 257):
        value, state = student.forward_stream(x[:, start:start+257],
            tuple(t[:, start:start+257] for t in rope), state)
        pieces.append(value)
    streamed = torch.cat(pieces, 1)
    error = (full.float() - streamed.float()).abs().max().item()
    # Report BF16 tolerance failures explicitly; do not loosen thresholds to pass.
    # FP32 must pass; independent FP64 checks also live in tests.
    rtol, atol = (0.05, 0.02) if dtype == torch.bfloat16 else (1e-4, 1e-5)
    mismatches = (~torch.isclose(full, streamed, rtol=rtol, atol=atol)).sum().item()
    relative_l2 = ((full.float() - streamed.float()).norm() / full.float().norm().clamp_min(1e-8)).item()
    if dtype == torch.float32:
        torch.testing.assert_close(full, streamed, rtol=rtol, atol=atol)
    elif mismatches:
        print(json.dumps({'warning': 'BF16 streaming pointwise tolerance exceeded',
                          'mismatches': mismatches, 'elements': full.numel()}), flush=True)
optimizer = torch.optim.AdamW([v for v in student.parameters() if v.requires_grad], lr=1e-5)
losses = []
tick = time.monotonic()
for _ in range(3):
    optimizer.zero_grad(set_to_none=True)
    with context():
        output = student(x, rope)
    loss = (output.float() - target).square().mean() / target.square().mean().clamp_min(1e-8)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    losses.append(loss.item())
if not losses[-1] < losses[0]:
    raise AssertionError(f'Smoke loss did not decrease: {losses}')
print(json.dumps({'real_weights': not args.random_weights, 'random_inputs': True,
    'language_quality_evaluated': False, 'layer': args.layer, 'length': args.length,
    'precision': str(dtype), 'relative_mse': losses, 'streaming_max_abs_error': error,
    'streaming_tolerance': {'rtol': rtol, 'atol': atol},
    'streaming_elementwise_close': mismatches == 0, 'streaming_mismatches': mismatches,
    'streaming_elements': full.numel(), 'streaming_relative_l2_error': relative_l2,
    'train_seconds': time.monotonic() - tick,
    'peak_allocated_gib': torch.cuda.max_memory_allocated(args.device) / 2**30
        if torch.device(args.device).type == 'cuda' else None,
    'revision': settings.model_revision}, indent=2))
