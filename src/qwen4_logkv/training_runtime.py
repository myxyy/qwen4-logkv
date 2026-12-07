"""Single-writer run/checkpoint/metrics support, independent of model architecture.

Call on the coordinator only. Distributed trainers must first synchronize stop
decisions and gather complete model/optimizer/RNG/data state from every rank.
This module does not implement FSDP checkpoint gathering or a Qwen4 trainer.
"""

from contextlib import suppress
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import uuid


def _named(root, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('run-name must contain only letters, digits, _, - or .')
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Run directory escapes its storage root')
    return path


def _json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x') as f:
            json.dump(value, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _active(root):
    """A held flock, rather than a potentially reused PID, identifies live runs."""
    if root.is_symlink() or not (root / '.training.lock').is_file():
        return None
    with (root / '.training.lock').open('r') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return json.loads((root / 'active.json').read_text())
            except (OSError, ValueError):
                return None
    return None


def request_stop(settings, run_name=None):
    root = settings.paths['EXPERIMENT_DIR']
    candidates = [_named(root, run_name)] if run_name else sorted(root.glob('*'))
    active = [(p, info) for p in candidates if (info := _active(p))]
    if not active:
        raise ValueError('No active training run. No stop request was written.')
    if len(active) != 1:
        raise ValueError('Multiple active runs; use just save-and-exit RUN_NAME: ' +
                         ', '.join(p.name for p, _ in active))
    path, info = active[0]
    _json(path / 'control.cmd', {'command': 'save_and_exit', 'session': info['session']})
    return path.name


def capture_rng():
    import numpy as np
    import torch
    n = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': (n[0], n[1].tolist(), n[2], n[3], n[4]),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


class TrainingRun:
    """Use in a with block. Caller owns the model, optimizer, scheduler and data cursor."""

    def __init__(self, settings, run_name, *, signature, resume=None, max_checkpoints=2):
        if resume not in (None, 'latest'):
            raise ValueError('Only resume="latest" is supported by this runtime')
        if max_checkpoints < 1:
            raise ValueError('max_checkpoints must be at least 1')
        self.run_name = run_name
        self.root = _named(settings.paths['EXPERIMENT_DIR'], run_name)
        self.checkpoints = _named(settings.paths['CHECKPOINT_DIR'], run_name)
        self.log_dir = _named(settings.paths['LOG_DIR'], run_name) / 'tensorboard'
        self.signature = json.loads(json.dumps(signature, allow_nan=False))
        self.resume = resume
        self.keep = max_checkpoints
        self.session = uuid.uuid4().hex
        self.state = None
        self.step = 0
        self.writer = self.lock = None

    def completed(self):
        found = []
        for path in self.checkpoints.glob('step-*'):
            if path.is_symlink() or not re.fullmatch(r'step-\d+', path.name):
                continue
            try:
                m = json.loads((path / 'complete.json').read_text())
                if (m.get('format') == 'qwen4-logkv-training-v1' and
                        m.get('run_name') == self.run_name and
                        m.get('step') == int(path.name[5:]) and
                        (path / 'state.pt').is_file()):
                    found.append((path, m))
            except (OSError, ValueError, AttributeError):
                continue
        return sorted(found, key=lambda x: x[1]['step'])

    def __enter__(self):
        import torch
        from torch.utils.tensorboard import SummaryWriter
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / '.training.lock').open('a+')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            raise ValueError(f'Run already active: {self.run_name}') from None
        try:
            saved = self.completed()
            if self.resume:
                if not saved:
                    raise ValueError('No completed checkpoint to resume')
                path, m = saved[-1]
                if m['signature'] != self.signature:
                    raise ValueError('Training signature differs from checkpoint')
                if _hash(path / 'state.pt') != m['sha256']:
                    raise ValueError('Checkpoint hash mismatch')
                self.state = torch.load(path / 'state.pt', map_location='cpu', weights_only=True)
                self.step = m['step']
                if self.state['global_step'] != self.step:
                    raise ValueError('Checkpoint step mismatch')
            elif (self.root / 'run.json').exists() or saved:
                raise ValueError('Existing run; use resume="latest" or a new run-name')
            self.checkpoints.mkdir(parents=True, exist_ok=True)
            _json(self.root / 'run.json', {'signature': self.signature})
            self.writer = SummaryWriter(str(self.log_dir), flush_secs=10,
                                        purge_step=self.step + 1 if self.resume else None)
            self.session_path = self.root / 'sessions' / self.session
            self.session_path.mkdir(parents=True)
            _json(self.session_path / 'launch.json', {'resume': self.resume, 'step': self.step,
                                                      'signature': self.signature, 'pid': os.getpid()})
            _json(self.root / 'active.json', {'session': self.session, 'pid': os.getpid()})
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def log(self, step, metrics):
        if step < self.step:
            raise ValueError('Metrics must use monotonically increasing global steps')
        values = {name: float(value) for name, value in metrics.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('Metrics must be finite')
        for name, value in values.items():
            self.writer.add_scalar(name, value, step)
        self.step = step

    def stop_requested(self):
        try:
            request = json.loads((self.root / 'control.cmd').read_text())
            return request == {'command': 'save_and_exit', 'session': self.session}
        except (OSError, ValueError):
            return False

    def save(self, step, state, *, reason='periodic'):
        import torch
        required = {'model', 'optimizer', 'scheduler', 'data_state'}
        if not required <= state.keys():
            raise ValueError(f'Checkpoint state requires {sorted(required)}')
        if step < self.step or step < 0:
            raise ValueError('Cannot save an earlier step')
        final = self.checkpoints / f'step-{step:09d}'
        if final.exists():
            raise FileExistsError(final)
        pending = self.checkpoints / f'.incomplete-{uuid.uuid4().hex}'
        pending.mkdir()
        payload = dict(state, global_step=step, rng=capture_rng())
        with (pending / 'state.pt').open('wb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        _json(pending / 'complete.json', {
            'format': 'qwen4-logkv-training-v1', 'run_name': self.run_name,
            'step': step, 'signature': self.signature, 'reason': reason,
            'sha256': _hash(pending / 'state.pt'),
        })
        os.rename(pending, final)
        self.step = step
        self.writer.flush()
        if reason == 'save_and_exit':
            _json(self.session_path / 'saved-and-exiting.json', {'step': step, 'checkpoint': str(final)})
            (self.root / 'control.cmd').unlink(missing_ok=True)
        for path, _ in self.completed()[:-self.keep]:
            shutil.rmtree(path)
        return final

    def checkpoint_and_exit_if_requested(self, step, state_factory):
        """Call after an optimizer step, before periodic save. Break the loop if True."""
        if not self.stop_requested():
            return False
        self.save(step, state_factory(), reason='save_and_exit')
        return True

    def __exit__(self, *_):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            if self.lock is not None:
                with suppress(OSError, ValueError):
                    p = self.root / 'active.json'
                    if json.loads(p.read_text()).get('session') == self.session:
                        p.unlink()
                self.lock.close()
                self.lock = None
