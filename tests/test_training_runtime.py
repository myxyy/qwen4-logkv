import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from qwen4_logkv.settings import PROJECT_ROOT, Settings
from qwen4_logkv.training_runtime import TrainingRun, request_stop, restore_rng


@pytest.fixture
def settings(tmp_path):
    return Settings({key: tmp_path / suffix for key, suffix in (
        ('EXPERIMENT_DIR', 'experiments'), ('CHECKPOINT_DIR', 'checkpoints'),
        ('LOG_DIR', 'logs'))}, 'Qwen/Qwen4-35B-A3B', 'a' * 40)


def state():
    return dict(model={}, optimizer={}, scheduler={}, data_state={'cursor': 0})


def components():
    torch.manual_seed(17)
    np.random.seed(17)
    random.seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.9)
    return model, optimizer, scheduler


def advance(parts, step, run=None):
    model, optimizer, scheduler = parts
    x = torch.randn(3, 4) + random.random() + np.random.random()
    optimizer.zero_grad()
    loss = model(x).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    scheduler.step()
    if run:
        run.log(step, {'loss/total': loss.item(), 'optim/learning_rate': scheduler.get_last_lr()[0],
                       'optim/grad_norm': norm.item(), 'progress/tokens': step * 12})


def snapshot(parts, cursor):
    m, o, s = parts
    return dict(model=m.state_dict(), optimizer=o.state_dict(), scheduler=s.state_dict(),
                data_state={'cursor': cursor})


def test_real_just_stop_resume_matches_uninterrupted_and_tensorboard(settings, tmp_path):
    if not shutil.which('just'):
        pytest.skip('just executable required for command integration')
    baseline = components()
    for step in range(1, 7):
        advance(baseline, step)
    parts = components()
    env_file = tmp_path / '.env'
    env_file.write_text((PROJECT_ROOT / '.env.example').read_text().replace(
        '/mnt/raid0/qwen4-logkv', str(tmp_path)))
    with TrainingRun(settings, 'example', signature={'model': 'tiny', 'data': 'seed17'}) as run:
        for step in range(1, 4):
            advance(parts, step, run)
        command = subprocess.run(['just', 'save-and-exit'], cwd=PROJECT_ROOT,
                                 env=dict(os.environ, QWEN4_LOGKV_ENV_FILE=str(env_file)),
                                 text=True, capture_output=True, check=True)
        assert 'requested for example' in command.stdout
        assert run.checkpoint_and_exit_if_requested(3, lambda: snapshot(parts, 3))
        assert not (run.root / 'control.cmd').exists()
    parts = components()
    with TrainingRun(settings, 'example', signature={'model': 'tiny', 'data': 'seed17'},
                     resume='latest') as run:
        assert run.step == run.state['data_state']['cursor'] == 3
        for component, key in zip(parts, ('model', 'optimizer', 'scheduler')):
            component.load_state_dict(run.state[key])
        restore_rng(run.state['rng'])
        for step in range(run.step + 1, 7):
            advance(parts, step, run)
        run.save(6, snapshot(parts, 6), reason='completed')
    for actual, expected in zip(parts[0].parameters(), baseline[0].parameters()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert parts[2].state_dict() == baseline[2].state_dict()
    events = EventAccumulator(str(run.log_dir)).Reload()
    assert {e.step for e in events.Scalars('loss/total')} == set(range(1, 7))
    assert len(events.Scalars('loss/total')) == 6
    assert events.Scalars('progress/tokens')[-1].value == 72


def test_stop_requires_one_live_run_and_ignores_stale_request(settings):
    with pytest.raises(ValueError, match='No active'):
        request_stop(settings)
    with TrainingRun(settings, 'one', signature={}) as one:
        (one.root / 'control.cmd').write_text(json.dumps({'command': 'save_and_exit', 'session': 'old'}))
        assert not one.stop_requested()
        with TrainingRun(settings, 'two', signature={}):
            with pytest.raises(ValueError, match='Multiple active'):
                request_stop(settings)
            assert request_stop(settings, 'one') == 'one'
            assert one.stop_requested()
    with pytest.raises(ValueError, match='No active'):
        request_stop(settings)


def test_duplicate_run_rewind_and_changed_signature_rejected(settings):
    with TrainingRun(settings, 'one', signature={'rank': 128}) as run:
        with pytest.raises(ValueError, match='already active'):
            with TrainingRun(settings, 'one', signature={}):
                pass
        run.save(1, state())
        with pytest.raises(ValueError, match='earlier step'):
            run.save(0, state())
    for kwargs, message in (({}, 'Existing run'),
                            ({'resume': 'latest', 'signature': {'rank': 32}}, 'signature differs')):
        options = dict(signature={'rank': 128})
        options.update(kwargs)
        with pytest.raises(ValueError, match=message):
            with TrainingRun(settings, 'one', **options):
                pass


def test_retention_preserves_incomplete_and_foreign_artifacts(settings):
    with TrainingRun(settings, 'one', signature={}) as run:
        incomplete = run.checkpoints / 'step-000000000'
        incomplete.mkdir()
        (incomplete / 'important.txt').write_text('preserve')
        for step in range(1, 4):
            run.save(step, state())
        assert [m['step'] for _, m in run.completed()] == [2, 3]
        assert (incomplete / 'important.txt').read_text() == 'preserve'


def test_failed_save_keeps_request_and_previous_checkpoint(settings, monkeypatch):
    with TrainingRun(settings, 'one', signature={}) as run:
        run.save(1, state())
        request_stop(settings)
        def fail(*args, **kwargs):
            raise OSError('disk full')
        monkeypatch.setattr(torch, 'save', fail)
        with pytest.raises(OSError, match='disk full'):
            run.checkpoint_and_exit_if_requested(2, state)
        assert run.stop_requested()
        assert [m['step'] for _, m in run.completed()] == [1]


def test_corrupt_latest_is_rejected_without_silent_fallback(settings):
    with TrainingRun(settings, 'one', signature={}) as run:
        run.save(1, state())
        path = run.save(2, state())
    (path / 'state.pt').write_bytes(b'broken')
    with pytest.raises(ValueError, match='hash mismatch'):
        with TrainingRun(settings, 'one', signature={}, resume='latest'):
            pass


def test_tensorboard_purges_only_uncheckpointed_steps(settings):
    with TrainingRun(settings, 'one', signature={}) as run:
        run.log(1, {'loss/total': 3.})
        run.save(1, state())
        run.log(2, {'loss/total': 99.})  # work lost in a crash
    with TrainingRun(settings, 'one', signature={}, resume='latest') as run:
        run.log(2, {'loss/total': 2.})
    events = EventAccumulator(str(run.log_dir)).Reload().Scalars('loss/total')
    assert [(e.step, e.value) for e in events] == [(1, 3.), (2, 2.)]


@pytest.mark.parametrize('name', ['../bad', '/tmp/bad', '', 'a/b', '.'])
def test_invalid_run_names(settings, name):
    with pytest.raises(ValueError):
        TrainingRun(settings, name, signature={})
