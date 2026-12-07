import copy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention, Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding,
    apply_rotary_pos_emb, repeat_kv,
)

from qwen4_logkv.qwen_attention import QwenLogKVAttention
from qwen4_logkv.settings import Settings
from qwen4_logkv.teacher_cache import build_cache, encode_record
from qwen4_logkv.train import train, parser, FeatureDataset
from qwen4_logkv.training_runtime import TrainingRun, request_stop
from qwen4_logkv.weights import PREFIX, WeightReader


def tiny_config():
    c = Qwen4MoeTextConfig(vocab_size=64, hidden_size=16, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        hc_count=4, hc_lowrank=4, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=8, shared_expert_intermediate_size=8,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=2,
        linear_num_value_heads=4, indexer_head_dim=8, indexer_n_heads=2,
        indexer_budget=32, indexer_compress_ratio=2,
        ple_layer_ids=[2], ple_embed_dim=16, ngram_vocab_size_base=17,
        heads_per_ngram=2, make_ngram_vocab_size_divisible_by=4,
        eos_token_id=1, rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
            'partial_rotary_factor': 0.5, 'mrope_section': [1, 1, 0]})
    c._attn_implementation = 'eager'
    return c


def test_adapter_preserves_dense_projections_gate_rope_and_norm():
    torch.manual_seed(8)
    c = tiny_config()
    source = Qwen4MoeTextAttention(c, 3).double()
    student = QwenLogKVAttention(source, chunk_size=32).double()
    x = torch.randn(2, 11, 16, dtype=torch.float64)
    rope = Qwen4MoeTextRotaryEmbedding(c)(x, torch.arange(11).view(1, 1, -1))
    mask = torch.arange(12).expand(2, -1)
    # No compression before chunk boundary; self-slot exactly matches dense causal QSA.
    expected = source(x, rope, attention_mask=mask)[0]
    # Native eager QSA explicitly computes softmax in FP32, even with FP64 weights.
    torch.testing.assert_close(student(x, rope), expected, rtol=1e-6, atol=1e-7)
    q, gate = source.q_proj(x).view(2, 11, 4, 16).chunk(2, -1)
    q = source.q_norm(q).transpose(1, 2)
    k = source.k_norm(source.k_proj(x).view(2, 11, 2, 8)).transpose(1, 2)
    v = source.v_proj(x).view(2, 11, 2, 8).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    scores = q @ repeat_kv(k, 2).transpose(-1, -2) / 8**0.5
    scores = scores.masked_fill(torch.ones(11, 11, dtype=torch.bool).triu(1), -torch.inf)
    reference = (scores.softmax(-1) @ repeat_kv(v, 2)).transpose(1, 2).reshape(2, 11, -1)
    reference = source.o_proj(reference * gate.reshape(2, 11, -1).sigmoid())
    torch.testing.assert_close(student(x, rope), reference, rtol=1e-10, atol=1e-11)
    assert student.q_proj.weight.data_ptr() != source.q_proj.weight.data_ptr()
    assert not student.q_norm.weight.requires_grad
    assert not student.k_norm.weight.requires_grad
    assert all(p.requires_grad for p in student.q_proj.parameters())


def test_adapter_compressed_streaming_and_gradients():
    torch.manual_seed(2)
    c = tiny_config()
    model = QwenLogKVAttention(Qwen4MoeTextAttention(c, 3), chunk_size=2).double()
    other = copy.deepcopy(model)
    x = torch.randn(1, 17, 16, dtype=torch.float64, requires_grad=True)
    xx = x.detach().clone().requires_grad_(True)
    rotary = Qwen4MoeTextRotaryEmbedding(c)
    rope = rotary(x, torch.arange(17).view(1, 1, -1))
    result = model(x, rope)
    parts, state, start = [], None, 0
    for end in (1, 4, 9, 17):
        value, state = other.forward_stream(xx[:, start:end], tuple(t[:, start:end] for t in rope), state)
        parts.append(value)
        start = end
    streamed = torch.cat(parts, 1)
    torch.testing.assert_close(result, streamed, rtol=1e-10, atol=1e-11)
    result.square().sum().backward()
    streamed.square().sum().backward()
    torch.testing.assert_close(x.grad, xx.grad, rtol=1e-9, atol=1e-10)
    for a, b in zip(model.parameters(), other.parameters()):
        if a.requires_grad:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-9, atol=1e-10)
    assert state.offset == 17


class Tokenizer:
    def encode(self, value):
        return [int(v) for v in value.split()]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['preserve_thinking'] and not kwargs['add_generation_prompt']
        return [2, 3, 4]


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    torch.manual_seed(6)
    settings = Settings({k: tmp_path / k for k in
        ('MODEL_DIR', 'DATASET_DIR', 'EXPERIMENT_DIR', 'LOG_DIR', 'CHECKPOINT_DIR')}, 'test/tiny', 'a' * 40)
    settings.prepare_storage()
    settings.model_path.mkdir(parents=True)
    c = tiny_config()
    Qwen4MoeConfig(text_config=c.to_dict()).save_pretrained(settings.model_path)
    teacher = Qwen4MoeTextModel(c).eval()
    tensors = {}
    for k, v in teacher.state_dict().items():
        if k.endswith('ngram_embedding.weight'):
            for i, part in enumerate(v.chunk(3)):
                tensors[PREFIX + k[:-7] + f'.shard_{i}.weight'] = part.contiguous()
        else:
            tensors[PREFIX + k] = v.contiguous()
    save_file(tensors, settings.model_path / 'model.safetensors')
    (settings.model_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {key: 'model.safetensors' for key in tensors}}))
    source = tmp_path / 'input.jsonl'
    source.write_text('\n'.join(json.dumps({'text': ' '.join(str(j + 2) for j in range(i))})
                                for i in range(5, 11)))
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **kw: Tokenizer())
    args = SimpleNamespace(input=source, output=settings.paths['DATASET_DIR'] / 'cache', layer=3,
        device='cpu', precision='bf16', max_length=9, max_samples=None, validation_fraction=0,
        reasoning_effort='high')
    build_cache(settings, args)
    return settings, args, teacher


def test_teacher_cache_matches_native_model_and_ple(fixture):
    settings, args, teacher = fixture
    captured = {}
    def hook(module, positional, kwargs, output):
        captured['x'], captured['y'] = positional[0], output[0]
    handle = teacher.layers[3].self_attn.register_forward_hook(hook, with_kwargs=True)
    with torch.no_grad():
        teacher(torch.tensor([[2, 3, 4, 5, 6]]), use_cache=False)
    handle.remove()
    data = torch.load(args.output / '00000000.pt', weights_only=True)
    torch.testing.assert_close(data['hidden_states'], captured['x'], rtol=0, atol=0)
    torch.testing.assert_close(data['target'], captured['y'], rtol=0, atol=0)
    manifest = json.loads((args.output / 'manifest.json').read_text())
    assert len(manifest['records']) == 5 and manifest['rejected']['length'] == 1
    assert not (args.output / 'incomplete.json').exists()
    with pytest.raises(FileExistsError):
        build_cache(settings, args)
    reader = WeightReader(settings.model_path)
    with pytest.raises(ValueError, match='QSA'):
        reader.attention(0)


def test_train_control_resume_equivalent_and_tensorboard(fixture, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    settings, cache_args, _ = fixture
    def args(name, resume=False):
        return parser().parse_args(['--run-name', name, '--data', str(cache_args.output),
            '--device', 'cpu', '--save-every', '1', '--chunk-size', '2',
            '--learning-rate', '0.001'] + (['--resume', 'latest'] if resume else []))
    train(settings, args('full'))
    original = TrainingRun.log
    def log_and_stop(self, step, metrics):
        original(self, step, metrics)
        if self.run_name == 'resumed' and step == 2:
            request_stop(settings, 'resumed')
    monkeypatch.setattr(TrainingRun, 'log', log_and_stop)
    first = train(settings, args('resumed'))
    assert first['reason'] == 'save_and_exit' and first['step'] == 2
    second = train(settings, args('resumed', True))
    assert second['reason'] == 'num_epochs' and second['step'] == 5
    def state(name):
        checkpoints = sorted((settings.paths['CHECKPOINT_DIR'] / name).glob('step-*'))
        assert len(checkpoints) == 2
        return torch.load(checkpoints[-1] / 'state.pt', weights_only=True)
    a, b = state('full'), state('resumed')
    assert a['data_state'] == b['data_state']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    assert a['optimizer']['param_groups'] == b['optimizer']['param_groups']
    for idx, value in a['optimizer']['state'].items():
        for key, tensor in value.items():
            torch.testing.assert_close(tensor, b['optimizer']['state'][idx][key], rtol=0, atol=0)
    events = EventAccumulator(str(settings.paths['LOG_DIR'] / 'resumed' / 'tensorboard')).Reload()
    assert [v.step for v in events.Scalars('loss/total')] == [1, 2, 3, 4, 5]
    assert events.Scalars('loss/total')[-1].value < events.Scalars('loss/total')[0].value
    assert parser().get_default('num_epochs') == 1 and parser().get_default('max_hours') is None
    with (cache_args.output / '00000000.pt').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        FeatureDataset(cache_args.output, settings)


def test_conversation_validation():
    good = {'messages': [{'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': 'hi', 'reasoning_content': 'thought'},
        {'role': 'user', 'content': 'next'}, {'role': 'assistant', 'content': 'yes'}]}
    assert encode_record(good, Tokenizer(), 'high') == [2, 3, 4]
    with pytest.raises(ValueError, match='end with'):
        encode_record({'messages': good['messages'][:-1]}, Tokenizer(), 'high')
    with pytest.raises(ValueError, match='text-only'):
        encode_record({'messages': [{'role': 'user', 'content': []}]}, Tokenizer(), 'high')


def test_accumulation_validation_and_stop_skips_evaluation(fixture, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    settings, cache_args, _ = fixture
    manifest_path = cache_args.output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['records'][-1]['split'] = 'validation'
    manifest_path.write_text(json.dumps(manifest))
    common = ['--data', str(cache_args.output), '--device', 'cpu', '--gradient-accumulation', '3',
              '--chunk-size', '2', '--eval-every', '1']
    train(settings, parser().parse_args(['--run-name', 'full-batch'] + common))
    original = TrainingRun.log
    def stop(self, step, metrics):
        original(self, step, metrics)
        if self.run_name == 'partial-batch' and step == 1:
            request_stop(settings, self.run_name)
    monkeypatch.setattr(TrainingRun, 'log', stop)
    result = train(settings, parser().parse_args(['--run-name', 'partial-batch'] + common))
    assert result['reason'] == 'save_and_exit'
    events_path = settings.paths['LOG_DIR'] / 'partial-batch' / 'tensorboard'
    assert 'validation/attention_mse' not in EventAccumulator(str(events_path)).Reload().Tags()['scalars']
    result = train(settings, parser().parse_args(['--run-name', 'partial-batch', '--resume', 'latest'] + common))
    assert result['step'] == 2 and result['data_state']['epoch'] == 1
    events = EventAccumulator(str(events_path)).Reload()
    assert events.Scalars('validation/attention_mse')[-1].value >= 0
    for name in ('full-batch', 'partial-batch'):
        path = settings.paths['CHECKPOINT_DIR'] / name / 'step-000000002' / 'state.pt'
        state = torch.load(path, weights_only=True)
        if name == 'full-batch':
            expected = state
        else:
            for key in state['model']:
                torch.testing.assert_close(expected['model'][key], state['model'][key], rtol=0, atol=0)


def test_stop_during_validation_and_after_periodic_save(fixture, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    settings, cache_args, _ = fixture
    original_save = TrainingRun.save
    def save_then_request(self, *a, **kw):
        result = original_save(self, *a, **kw)
        if self.run_name == 'saved-boundary':
            request_stop(settings, self.run_name)
        return result
    monkeypatch.setattr(TrainingRun, 'save', save_then_request)
    common = ['--data', str(cache_args.output), '--device', 'cpu', '--save-every', '1']
    result = train(settings, parser().parse_args(['--run-name', 'saved-boundary'] + common))
    assert result['reason'] == 'save_and_exit' and result['step'] == 1
    assert len(list((settings.paths['CHECKPOINT_DIR'] / 'saved-boundary').glob('step-*'))) == 1
    manifest_path = cache_args.output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for record in manifest['records'][-2:]:
        record['split'] = 'validation'
    manifest_path.write_text(json.dumps(manifest))
    original_load = FeatureDataset.load
    loaded = []
    def load_then_request(self, record, device):
        if record['split'] == 'validation':
            loaded.append(record['path'])
            request_stop(settings, 'validation-boundary')
        return original_load(self, record, device)
    monkeypatch.setattr(FeatureDataset, 'load', load_then_request)
    result = train(settings, parser().parse_args(['--run-name', 'validation-boundary', '--eval-every', '1'] + common))
    assert result['reason'] == 'save_and_exit' and result['step'] == 1
    assert len(loaded) == 1
    events = EventAccumulator(str(settings.paths['LOG_DIR'] / 'validation-boundary' / 'tensorboard')).Reload()
    assert 'validation/attention_mse' not in events.Tags()['scalars']
