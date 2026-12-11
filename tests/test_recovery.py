import copy
import json

import pytest
import torch
from torch.nn import functional as F

from test_full_inference import model
from qwen4_logkv.full_inference import ExpertWeightCache, FullTextInference
from qwen4_logkv.qwen_attention import QwenLogKVAttention
from qwen4_logkv.recovery import RecoveryExperts, enable_recovery, forward_hidden, logit_kl
from qwen4_logkv.training_runtime import _hash


def test_expert_vjp_matches_dense_with_eviction():
    torch.manual_seed(15)
    gate_up = torch.randn(4, 10, 7, dtype=torch.float64)
    down = torch.randn(4, 7, 5, dtype=torch.float64)
    expert = RecoveryExperts(gate_up, down, F.silu, 0, ExpertWeightCache(0))
    x = torch.randn(9, 7, dtype=torch.float64, requires_grad=True)
    scores = torch.randn(9, 2, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[0, 1], [2, 3], [1, 3]] * 3)
    xx, ss = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    output = expert(x, indices, scores)
    expected = torch.zeros_like(xx)
    for e in range(4):
        token, slot = torch.where(indices == e)
        g, u = F.linear(xx[token], gate_up[e]).chunk(2, -1)
        expected.index_add_(0, token, F.linear(F.silu(g) * u, down[e]) * ss[token, slot, None])
    torch.testing.assert_close(output, expected)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, xx.grad)
    torch.testing.assert_close(scores.grad, ss.grad)
    assert expert.weight_cache.bytes == 0


def make_recovery(old, tmp_path, trainable_layers=None):
    paths = []
    for layer in (3, 7):
        path = tmp_path / f'local-{layer}'
        path.mkdir()
        adapter = QwenLogKVAttention(old.reader.attention(layer))
        torch.save({'model': adapter.state_dict()}, path / 'state.pt')
        (path / 'complete.json').write_text(json.dumps({'sha256': _hash(path / 'state.pt'),
            'signature': {'layer': layer, 'revision': old.reader.snapshot.name,
                          'stage': 'attention-local-v1', 'chunk_size': 4, 'no_level_bias': False}}))
        paths.append(path)
    engine = FullTextInference(old.reader.snapshot, layer=7, checkpoint=paths[1],
        previous_checkpoints=paths[:1], device='cpu', expert_cache_gib=0)
    return engine, enable_recovery(engine, trainable_layers)


def test_selected_layer_keeps_frozen_conversion_and_matches_gradients(model, tmp_path):
    old, _, _ = model
    engine, adapters = make_recovery(old, tmp_path, [7])
    assert engine.mode == 'combined'
    assert engine.layers[3].self_attn is engine.previous_distilled['3']
    assert not any(p.requires_grad for p in adapters['3'].parameters())
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    expected, _ = engine.forward_tokens(ids, logits_to_keep=0)
    hidden = forward_hidden(engine, ids, checkpoint_blocks=False)
    torch.testing.assert_close(engine.head(hidden), expected, rtol=1e-5, atol=1e-6)
    teacher = torch.randn_like(expected[:, [2, 7, 9]]).log_softmax(-1)
    logit_kl(engine, hidden, teacher, [2, 7, 9], backward=True)
    grads = {n: p.grad.clone() for n, p in adapters.named_parameters() if p.requires_grad}
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads.values())
    engine.zero_grad(set_to_none=True)
    grad_modes = []
    handle = engine.layers[3].register_forward_pre_hook(lambda *args: grad_modes.append(torch.is_grad_enabled()))
    logit_kl(engine, forward_hidden(engine, ids), teacher, [2, 7, 9], backward=True)
    handle.remove()
    assert grad_modes == [False]  # Frozen converted prefix is neither taped nor recomputed.
    for n, p in adapters.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, grads[n], rtol=2e-4, atol=1e-6)
        else:
            assert p.grad is None


@pytest.mark.parametrize('selected', [[], [7, 7], [4]])
def test_invalid_trainable_layers_rejected(selected):
    from qwen4_logkv.recovery import resolve_trainable_layers
    with pytest.raises(ValueError, match='nonempty, unique subset'):
        resolve_trainable_layers([3, 7], selected)


def test_joint_checkpoint_gradients_freezing_and_kl(model, tmp_path):
    old, _, _ = model
    engine, adapters = make_recovery(old, tmp_path)
    ids = torch.tensor([[2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7]])
    expected, _ = engine.forward_tokens(ids, logits_to_keep=0)
    hidden = forward_hidden(engine, ids, checkpoint_blocks=False)
    torch.testing.assert_close(engine.head(hidden), expected, rtol=1e-5, atol=1e-6)
    teacher = torch.randn_like(expected[:, [2, 7, 9]]).log_softmax(-1)
    loss = (teacher.exp() * (teacher - engine.head(hidden[:, [2, 7, 9]]).log_softmax(-1))).sum() / 3
    loss.backward()
    grads = {n: p.grad.clone() for n, p in adapters.named_parameters() if p.requires_grad}
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads.values())
    engine.zero_grad(set_to_none=True)
    hidden = forward_hidden(engine, ids)
    actual = logit_kl(engine, hidden, teacher, [2, 7, 9], chunk_size=2, backward=True)
    assert abs(actual - loss.item()) < 1e-5
    for n, p in adapters.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, grads[n], rtol=2e-4, atol=1e-6)
    assert all(p.grad is None for p in engine.parameters() if not p.requires_grad)
    assert all('proj' in n for n, p in adapters.named_parameters() if p.requires_grad)


@pytest.mark.parametrize('trainable', [None, [7]])
def test_recovery_trainer_stop_resume_and_inference(model, tmp_path, monkeypatch, trainable):
    import hashlib
    from types import SimpleNamespace
    from qwen4_logkv.train_recovery import parser, train
    from qwen4_logkv.training_runtime import TrainingRun, request_stop
    old, _, _ = model
    engine, adapters = make_recovery(old, tmp_path)
    settings = SimpleNamespace(model_path=old.reader.snapshot, model_id='test/tiny',
        model_revision=old.reader.snapshot.name,
        paths={k: tmp_path / k for k in ('EXPERIMENT_DIR', 'CHECKPOINT_DIR', 'LOG_DIR')})
    for p in settings.paths.values():
        p.mkdir()
    data = tmp_path / 'recovery-data'
    data.mkdir()
    records = []
    for i, split in enumerate(['train', 'train', 'validation']):
        ids = [2, 3, 5, 8, 9, 12, 4, 3, 2, 11, 7 + i]
        records.append({'source_line': i + 1, 'split': split, 'input_ids': ids,
            'positions': [3, 5, 9], 'token_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
    (data / 'manifest.json').write_text(json.dumps({'format': 'qwen4-logkv-recovery-data-v1',
        'revision': settings.model_revision, 'model_id': settings.model_id, 'records': records}))
    def arguments(name, extra=()):
        return parser().parse_args(['--run-name', name, '--data', str(data), '--device', 'cpu',
            '--checkpoint', str(tmp_path / 'local-3'), '--checkpoint', str(tmp_path / 'local-7'),
            '--expert-cache-gib', '0', '--learning-rate', '0.0001',
            *(['--trainable-layers', '7'] if trainable else []), *extra])
    original_log = TrainingRun.log
    def log_and_stop(run, step, metrics):
        original_log(run, step, metrics)
        if run.run_name == 'resume' and step == 1 and 'loss/logit_kl' in metrics:
            request_stop(settings, 'resume')
    monkeypatch.setattr(TrainingRun, 'log', log_and_stop)
    stopped = train(settings, arguments('resume'))
    assert stopped['reason'] == 'save_and_exit' and stopped['step'] == 1
    logs = (settings.paths['LOG_DIR'] / 'resume/training.log').read_text().splitlines()
    assert not any(json.loads(x)['event'] == 'validation' and json.loads(x)['step'] == 1 for x in logs)
    monkeypatch.setattr(TrainingRun, 'log', original_log)
    resumed = train(settings, arguments('resume', ['--resume', 'latest']))
    assert resumed['step'] == 2
    train(settings, arguments('straight'))
    outputs = []
    for name in ('resume', 'straight'):
        path = settings.paths['CHECKPOINT_DIR'] / name / 'step-000000002'
        outputs.append(torch.load(path / 'state.pt', weights_only=True)['model'])
    for k in outputs[0]:
        torch.testing.assert_close(outputs[0][k], outputs[1][k], atol=0, rtol=0)
    if trainable:
        initial = torch.load(tmp_path / 'local-3/state.pt', weights_only=True)['model']
        for k, value in initial.items():
            torch.testing.assert_close(outputs[0]['3.' + k], value, atol=0, rtol=0)
        wrong = arguments('resume', ['--resume', 'latest'])
        wrong.trainable_layers = None
        with pytest.raises(ValueError, match='Training signature differs'):
            train(settings, wrong)
    else:
        meta = json.loads((settings.paths['CHECKPOINT_DIR'] / 'straight/step-000000002/complete.json').read_text())
        assert 'trainable_layers' not in meta['signature']  # Legacy all-layer signature.
    engine.load_recovery(settings.paths['CHECKPOINT_DIR'] / 'resume/step-000000002')
    adapters.load_state_dict(outputs[0])
    ids = torch.tensor([records[2]['input_ids']])
    engine.set_mode('combined')
    expected, _ = engine.forward_tokens(ids, logits_to_keep=0)
    engine.set_mode('recovered')
    actual, _ = engine.forward_tokens(ids, logits_to_keep=0)
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)
    # A second named bank must coexist with the original recovery and its cache.
    saved_state = engine.new_state()
    engine.forward_tokens(ids[:, :2], state=saved_state)
    engine.load_recovery(settings.paths['CHECKPOINT_DIR'] / 'straight/step-000000002', mode='comparison')
    engine.set_mode('comparison')
    torch.testing.assert_close(engine.forward_tokens(ids, logits_to_keep=0)[0], actual, rtol=0, atol=0)
    with pytest.raises(ValueError, match='different model mode'):
        engine.forward_tokens(ids[:, 2:], state=saved_state)
    engine.set_mode('recovered')
    torch.testing.assert_close(engine.forward_tokens(ids[:, 2:], state=saved_state)[0], actual[:, -1:], rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match='new, nonreserved'):
        engine.load_recovery(settings.paths['CHECKPOINT_DIR'] / 'straight/step-000000002', mode='comparison')
