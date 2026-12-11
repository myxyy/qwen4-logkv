import json

import pytest
import torch

from test_full_inference import model
from qwen4_logkv.chat_server import parse_args
from qwen4_logkv.full_inference import FullTextInference, OffloadedExperts
from qwen4_logkv.inference_placement import parse_devices, plan_layers
from qwen4_logkv.qwen_attention import QwenLogKVAttention
from qwen4_logkv.training_runtime import _hash


@pytest.mark.parametrize('value,expected', [('0,1,2', ['cuda:0', 'cuda:1', 'cuda:2']),
    ('cuda:2, 00', ['cuda:2', 'cuda:0']), ('cpu', ['cpu']), ('cuda', ['cuda:0'])])
def test_device_parser(value, expected):
    assert parse_devices(value) == expected


@pytest.mark.parametrize('value', ['', '0,', '0,cuda:0', 'cpu,0', 'cpu,cpu', '-1', 'cuda:-1', 'mps'])
def test_invalid_device_lists(value):
    with pytest.raises(ValueError):
        parse_devices(value)


def test_chat_precision_and_placement_defaults():
    single = parse_args([])
    assert single.devices == ['cuda:0'] and single.dtype == 'float32' and single.expert_placement == 'offload'
    multiple = parse_args(['--device', '2,0'])
    assert multiple.devices == ['cuda:2', 'cuda:0'] and multiple.dtype == 'bfloat16'
    assert multiple.expert_placement == 'auto'
    explicit = parse_args(['--device', '0,1', '--dtype', 'fp32', '--expert-placement', 'resident'])
    assert explicit.dtype == 'float32' and explicit.expert_placement == 'resident'


def test_placement_respects_end_weights_and_minimizes_offload():
    full = plan_layers([2] * 4, [10] * 4, [30, 27], front_bytes=6, tail_bytes=3, cache_bytes=2)
    assert full['layer_devices'] == [0, 0, 1, 1]
    assert full['resident_layers'] == list(range(4))
    assert [s['used_bytes'] for s in full['segments']] == [30, 27]
    assert all(s['cache_bytes'] == 0 for s in full['segments'])
    partial = plan_layers([2] * 4, [10] * 4, [18, 18], cache_bytes=2)
    assert len(partial['resident_layers']) == 2
    assert sum(s['offloaded_bytes'] for s in partial['segments']) == 20
    assert all(s['used_bytes'] <= s['budget_bytes'] for s in partial['segments'])
    offload = plan_layers([2] * 4, [10] * 4, [18, 18], cache_bytes=2, policy='offload')
    assert not offload['resident_layers'] and all(s['cache_bytes'] == 2 for s in offload['segments'])
    with pytest.raises(ValueError, match='does not fit'):
        plan_layers([2] * 4, [10] * 4, [18, 18], cache_bytes=2, policy='resident')


def local_checkpoints(old, root):
    paths = []
    for layer in (3, 7):
        path = root / f'local-{layer}'
        path.mkdir()
        adapter = QwenLogKVAttention(old.reader.attention(layer))
        torch.save({'model': adapter.state_dict()}, path / 'state.pt')
        (path / 'complete.json').write_text(json.dumps({'sha256': _hash(path / 'state.pt'),
            'signature': {'layer': layer, 'revision': old.reader.snapshot.name,
                          'stage': 'attention-local-v1', 'chunk_size': 4, 'no_level_bias': False}}))
        paths.append(path)
    return dict(layer=7, checkpoint=paths[1], previous_checkpoints=paths[:1])


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', ['base', 'initial'])
@torch.inference_mode()
def test_resident_experts_match_offload_and_keep_decay_fp32(model, tmp_path, dtype, mode):
    old, _, _ = model
    kwargs = local_checkpoints(old, tmp_path) if mode == 'initial' else {}
    engines = [FullTextInference(tmp_path, device='cpu', dtype=dtype, single_mode=mode,
        expert_placement=policy, expert_cache_gib=0, **kwargs) for policy in ('offload', 'resident')]
    resident = engines[1]
    assert len(resident.resident_layers) == 8
    assert not any(isinstance(m, OffloadedExperts) for m in resident.modules())
    for name, parameter in resident.named_parameters():
        assert parameter.dtype == (torch.float32 if name.endswith('A_log') else dtype)
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    states = [e.new_state() for e in engines]
    for start, end in ((0, 5), (5, 8), (8, 11)):
        outputs = [e.forward_tokens(ids[:, start:end], state=s)[0] for e, s in zip(engines, states)]
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert resident.weight_cache.hits == resident.weight_cache.misses == 0
    sizes = resident.reader.inference_sizes(dtype, (3, 7) if mode == 'initial' else ())
    actual = sum(t.numel() * t.element_size() for block in resident.layers for t in block.state_dict().values())
    assert actual == sum(sizes['dense_bytes']) + sum(sizes['expert_bytes'])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', ['base', 'initial'])
@torch.inference_mode()
def test_two_gpu_state_continuation_matches_one_gpu(model, tmp_path, dtype, mode):
    old, _, _ = model
    kwargs = local_checkpoints(old, tmp_path) if mode == 'initial' else {}
    common = dict(dtype=dtype, single_mode=mode, expert_placement='resident', expert_cache_gib=0, **kwargs)
    # Reverse the list deliberately: preserve user order and return logits on the final GPU.
    divided = FullTextInference(tmp_path, devices=['cuda:1', 'cuda:0'], **common)
    reference = FullTextInference(tmp_path, device='cuda:1', **common)
    assert divided.layer_devices[0] == torch.device('cuda:1')
    assert divided.layer_devices[-1] == torch.device('cuda:0')
    assert divided.head.weight.device == torch.device('cuda:0')
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    state, expected = divided.new_state(), reference.new_state()
    for start, end in ((0, 5), (5, 8), (8, 11)):
        a = divided.forward_tokens(ids[:, start:end], state=state)[0]
        b = reference.forward_tokens(ids[:, start:end], state=expected)[0]
        assert a.device == torch.device('cuda:0')
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=1e-6, rtol=1e-5)
    branch = state.fork()
    a = divided.forward_tokens(ids[:, :2], state=branch)[0]
    assert state.offset == 11
    b = divided.forward_tokens(ids[:, :2], state=state)[0]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    for i, block in enumerate(divided.layers):
        assert next(block.parameters()).device == divided.layer_devices[i]
        layer_cache = state.cache.layers[i]
        for value in [getattr(layer_cache, 'keys', None), *getattr(layer_cache, 'conv_states', []),
                      *getattr(layer_cache, 'recurrent_states', [])]:
            if isinstance(value, torch.Tensor):
                assert value.device == divided.layer_devices[i]
    for index, logkv in getattr(state.cache, 'logkv_states', {}).items():
        for level in logkv.payload[0]:
            assert all(t.device == divided.layer_devices[index] for t in level)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
@torch.inference_mode()
def test_two_gpu_partial_offload_keeps_per_device_caches(model, tmp_path, monkeypatch):
    old, _, _ = model
    sizes = old.reader.inference_sizes(torch.float32)
    capacity = (sum(sizes['dense_bytes']) + sizes['front_bytes'] + sizes['tail_bytes']) // 2
    # Find the smallest symmetric budget that fits the dense layers and some experts.
    for capacity in range(capacity, capacity + sum(sizes['expert_bytes']), 256):
        try:
            plan = plan_layers(**sizes, capacities=[capacity] * 2)
        except ValueError:
            continue
        if 0 < len(plan['resident_layers']) < 8:
            break
    else:
        raise AssertionError('No mixed placement budget found')
    reference = FullTextInference(tmp_path, device='cuda:0', single_mode='base', expert_cache_gib=0)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *args: (capacity, capacity))
    divided = FullTextInference(tmp_path, devices=['cuda:0', 'cuda:1'], single_mode='base',
        expert_placement='auto', expert_cache_gib=0, memory_reserve_gib=0)
    assert 0 < len(divided.resident_layers) < 8
    assert set(divided.weight_caches) == {'cuda:0', 'cuda:1'}
    ids = torch.tensor([[2, 3, 5, 8, 9]])
    torch.testing.assert_close(divided.forward_tokens(ids)[0].cpu(),
        reference.forward_tokens(ids)[0].cpu(), rtol=1e-5, atol=1e-6)
    assert sum(c.misses for c in divided.weight_caches.values()) > 0
    for i, block in enumerate(divided.layers):
        if isinstance(block.mlp.experts, OffloadedExperts):
            assert block.mlp.experts.weight_cache is divided.weight_caches[str(divided.layer_devices[i])]
