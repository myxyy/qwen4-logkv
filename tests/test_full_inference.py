import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

from test_qwen_training import tiny_config
from qwen4_logkv.full_inference import FullTextInference, ExpertWeightCache
from qwen4_logkv.weights import PREFIX
from qwen4_logkv.qwen_attention import QwenLogKVAttention
from qwen4_logkv.training_runtime import _hash


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(17)
    config = tiny_config()
    # A second native QSA must keep working after replacing the first cache layer.
    config.num_hidden_layers = 8
    config.layer_types = ['linear_attention'] * 3 + ['indexed_attention']
    config.layer_types *= 2
    native = Qwen4MoeTextModel(config).eval().requires_grad_(False)
    head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False).eval()
    Qwen4MoeConfig(text_config=config.to_dict()).save_pretrained(tmp_path)
    tensors = {}
    for key, value in native.state_dict().items():
        if key.endswith('ngram_embedding.weight'):
            for i, part in enumerate(value.chunk(3)):
                tensors[PREFIX + key[:-7] + f'.shard_{i}.weight'] = part.contiguous()
        else:
            tensors[PREFIX + key] = value.contiguous()
    tensors['lm_head.weight'] = head.weight.detach()
    save_file(tensors, tmp_path / 'model.safetensors')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {key: 'model.safetensors' for key in tensors}}))
    engine = FullTextInference(tmp_path, device='cpu', expert_cache_gib=0.00001)
    return engine, native, head


@torch.inference_mode()
def test_native_equivalence_and_actual_router_traces(model):
    engine, native, head = model
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    expected = head(native(ids, use_cache=False).last_hidden_state)
    actual, trace = engine.forward_tokens(ids, logits_to_keep=0, trace=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert len(trace['routers']) == 8
    assert trace['routers'][7]['indices'].shape == (11, 2)
    assert engine.weight_cache.bytes <= engine.weight_cache.max_bytes
    assert engine.weight_cache.misses > 0


@pytest.mark.parametrize('mode', ['base', 'untrained'])
@torch.inference_mode()
def test_streaming_with_first_qsa_replaced(model, mode):
    engine, _, _ = model
    engine.set_mode(mode)
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    full, _ = engine.forward_tokens(ids, logits_to_keep=0)
    state = engine.new_state()
    outputs = []
    for start, end in [(0, 3), (3, 8), (8, 9), (9, 11)]:
        output, _ = engine.forward_tokens(ids[:, start:end], state=state, logits_to_keep=0)
        outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs, 1), full, rtol=1e-4, atol=1e-5)
    assert state.offset == 11
    engine.set_mode('untrained' if mode == 'base' else 'base')
    with pytest.raises(ValueError, match='different model mode'):
        engine.forward_tokens(ids, state=state)


def test_expert_cache_evicts_and_reuses():
    cache = ExpertWeightCache(32)
    x = torch.ones(2, 2)
    first = cache.get((0, 0), x, x, 'cpu', torch.float32)
    assert cache.get((0, 0), x, x, 'cpu', torch.float32) is first
    cache.get((0, 1), x, x, 'cpu', torch.float32)
    assert len(cache.entries) == 1 and cache.bytes == 32
    assert (cache.hits, cache.misses) == (1, 2)


@pytest.mark.parametrize('mode', ['base', 'untrained'])
@torch.inference_mode()
def test_state_fork_isolates_native_deltanet_ple_and_logkv_updates(model, mode):
    engine, _, _ = model
    engine.set_mode(mode)
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    state = engine.new_state()
    engine.forward_tokens(ids[:, :5], state=state)
    branch = state.fork()
    branch_logits, _ = engine.forward_tokens(ids[:, 5:9], state=branch)
    assert state.offset == 5 and branch.offset == 9
    original_logits, _ = engine.forward_tokens(ids[:, 5:9], state=state)
    torch.testing.assert_close(branch_logits, original_logits, rtol=0, atol=0)
    full, _ = engine.forward_tokens(ids[:, :9])
    torch.testing.assert_close(full, original_logits, rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_two_checkpoints_composition_streaming_and_mode_reset(model, tmp_path):
    old_engine, native, head = model
    snapshot = old_engine.reader.snapshot
    paths = []
    for layer in (3, 7):
        path = tmp_path / f'checkpoint-{layer}'
        path.mkdir()
        adapter = QwenLogKVAttention(old_engine.reader.attention(layer))
        adapter.o_proj.weight.mul_(0.9)
        torch.save({'model': adapter.state_dict()}, path / 'state.pt')
        (path / 'complete.json').write_text(json.dumps({'sha256': _hash(path / 'state.pt'),
            'signature': {'layer': layer, 'revision': snapshot.name, 'stage': 'attention-local-v1',
                          'chunk_size': 4, 'no_level_bias': False}}))
        paths.append(path)
    engine = FullTextInference(snapshot, layer=7, checkpoint=paths[1],
        previous_checkpoints=[paths[0]], device='cpu', expert_cache_gib=0.00001)
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    outputs = {}
    for mode in ('base', 'untrained', 'distilled', 'previous', 'combined', 'base'):
        engine.set_mode(mode)
        full, _ = engine.forward_tokens(ids, logits_to_keep=0)
        if mode == 'base':
            torch.testing.assert_close(full, head(native(ids, use_cache=False).last_hidden_state),
                                       rtol=1e-5, atol=1e-6)
        outputs[mode] = full
        if mode == 'combined':
            state = engine.new_state()
            chunks = [engine.forward_tokens(ids[:, a:b], state=state, logits_to_keep=0)[0]
                      for a, b in [(0, 3), (3, 8), (8, 9), (9, 11)]]
            torch.testing.assert_close(torch.cat(chunks, 1), full, rtol=1e-4, atol=1e-5)
            assert set(state.cache.logkv_states) == {3, 7}
            assert all(s.offset == 11 for s in state.cache.logkv_states.values())
        if mode in ('previous', 'combined'):
            assert engine.layers[3].self_attn is engine.previous_distilled['3']
        else:
            assert engine.layers[3].self_attn is engine.previous_native['3']
    assert not torch.equal(outputs['previous'], outputs['combined'])
    assert not torch.equal(outputs['distilled'], outputs['combined'])
    # Reject misleading or duplicated checkpoint composition.
    with pytest.raises(ValueError, match='distinct earlier'):
        FullTextInference(snapshot, layer=7, device='cpu', checkpoint=paths[1],
                          previous_checkpoints=[paths[1]])


@pytest.mark.parametrize('mode', ['base', 'initial', 'recovered'])
@torch.inference_mode()
def test_single_model_loads_only_active_weights_and_matches_comparison(model, tmp_path, monkeypatch, mode):
    old, _, _ = model
    paths, metadata, joint = [], [], {}
    for layer in (3, 7):
        path = tmp_path / f'local-{layer}'
        path.mkdir()
        adapter = QwenLogKVAttention(old.reader.attention(layer))
        adapter.o_proj.weight.mul_(0.9)
        torch.save({'model': adapter.state_dict()}, path / 'state.pt')
        meta = {'sha256': _hash(path / 'state.pt'), 'signature': {'layer': layer,
            'revision': tmp_path.name, 'stage': 'attention-local-v1', 'chunk_size': 4, 'no_level_bias': False}}
        (path / 'complete.json').write_text(json.dumps(meta))
        metadata.append({'layer': layer, 'sha256': meta['sha256']})
        adapter.o_proj.weight.mul_(0.8)
        joint.update({f'{layer}.{k}': v for k, v in adapter.state_dict().items()})
        paths.append(path)
    recovery = tmp_path / 'recovery'
    recovery.mkdir()
    torch.save({'model': joint, 'optimizer': {'unused': torch.ones(10)}}, recovery / 'state.pt')
    (recovery / 'complete.json').write_text(json.dumps({'sha256': _hash(recovery / 'state.pt'),
        'signature': {'stage': 'joint-logit-kl-v1', 'revision': tmp_path.name,
                      'layers': [3, 7], 'initial_checkpoints': metadata}}))
    comparison = FullTextInference(tmp_path, layer=7, device='cpu', expert_cache_gib=0,
        checkpoint=paths[1], previous_checkpoints=paths[:1], recovery_checkpoint=recovery)
    comparison.set_mode('combined' if mode == 'initial' else mode)
    loads = []
    original_load = torch.load
    def load(path, **kwargs):
        loads.append(path)
        assert kwargs['map_location'] == 'cpu' and kwargs['mmap']
        return original_load(path, **kwargs)
    monkeypatch.setattr(torch, 'load', load)
    engine = FullTextInference(tmp_path, layer=7, device='cpu', expert_cache_gib=0, single_mode=mode,
        **({} if mode == 'base' else {'checkpoint': paths[1], 'previous_checkpoints': paths[:1],
            'recovery_checkpoint': recovery if mode == 'recovered' else None}))
    assert set(loads) == (set() if mode == 'base' else
        {recovery / 'state.pt'} if mode == 'recovered' else {p / 'state.pt' for p in paths})
    # Every registered parameter belongs to an active block/head/mixer, not an inactive bank.
    active = {id(p) for module in (engine.layers, engine.head, engine.mixer, engine.rotary)
              for p in module.parameters()}
    assert {id(p) for p in engine.parameters()} == active
    assert sum(isinstance(m, QwenLogKVAttention) for m in engine.modules()) == (0 if mode == 'base' else 2)
    assert not any(p.requires_grad for p in engine.parameters())
    assert not hasattr(engine, 'native_attention') and not hasattr(engine, 'recovery_variants')
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    engine.set_mode(mode)
    torch.testing.assert_close(engine.forward_tokens(ids, logits_to_keep=0)[0],
        comparison.forward_tokens(ids, logits_to_keep=0)[0], atol=0, rtol=0)
    state, reference_state = engine.new_state(), comparison.new_state()
    for start, end in ((0, 5), (5, 8), (8, 11)):
        torch.testing.assert_close(engine.forward_tokens(ids[:, start:end], state=state)[0],
            comparison.forward_tokens(ids[:, start:end], state=reference_state)[0], atol=0, rtol=0)
    with pytest.raises(ValueError, match='fixed at startup'):
        engine.set_mode('initial' if mode == 'base' else 'base')
    with pytest.raises(ValueError, match='additional model banks'):
        engine.load_recovery(recovery)
