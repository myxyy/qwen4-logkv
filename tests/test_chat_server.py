import copy
import json
import re
import threading
from http.client import HTTPConnection
from types import SimpleNamespace

import pytest
import torch

from qwen4_logkv.chat_server import (ChatApplication, ChatEngine, ChatSession, QwenFraming,
    QwenOutput, SessionError, make_server, parse_args, validate_request)


class Tokenizer:
    special = {s: 256 + i for i, s in enumerate(('<|im_start|>', '<|im_end|>', '<think>', '</think>', '<|endoftext|>'))}

    def tokenize_segment(self, text, allow_special=False):
        if not allow_special:
            return list(text.encode())
        parts = re.split('(' + '|'.join(map(re.escape, self.special)) + ')', text)
        return [i for part in parts for i in ([self.special[part]] if part in self.special else list(part.encode()))]

    def decode(self, ids):
        specials = {v: k for k, v in self.special.items()}
        return b''.join(specials[i].encode() if i in specials else bytes([i]) for i in ids).decode(errors='replace')

    def apply_chat_template(self, messages, **kwargs):
        effort = kwargs['reasoning_effort']
        result = self.tokenize_segment(f'<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n', True)
        for message in messages:
            result += self.tokenize_segment('<|im_start|>user\n', True)
            result += self.tokenize_segment(message['content'])
            result += self.tokenize_segment('<|im_end|>\n', True)
        return result + self.tokenize_segment('<|im_start|>assistant\n<think>' + ('</think>' if effort == 'off' else ''), True)


class State:
    def __init__(self, ids=()):
        self.ids, self.offset = list(ids), len(ids)

    def fork(self):
        return copy.deepcopy(self)


class Model:
    def __init__(self):
        self.calls = []
        self.fail = False

    def set_mode(self, mode):
        self.mode = mode

    def new_state(self):
        return State()

    def forward_tokens(self, ids, state):
        values = ids[0].tolist()
        state.ids.extend(values)
        state.offset += len(values)
        self.calls.append(values)
        if self.fail:
            raise RuntimeError('simulated failure after cache mutation')
        logits = torch.zeros(1, 1, 300)
        logits[0, 0, Tokenizer.special['<|im_end|>']] = 1
        return logits, None


@pytest.fixture
def chat():
    args = parse_args(['--run-name', 'test', '--device', 'cpu', '--prefill-chunk-size', '100000'])
    tokenizer, model = Tokenizer(), Model()
    engine = ChatEngine(model, tokenizer, args, [257, 260])
    app = ChatApplication(engine, args, {'recovered': {}})
    return app, engine, tokenizer, model


def options(**kwargs):
    return dict(model='recovered', reasoning_effort='off', temperature=0., top_p=1., max_new_tokens=100, **kwargs)


def test_framing_preserves_literal_delimiters_and_only_appends_new_user(chat):
    _, engine, tok, _ = chat
    f = engine.framing
    first = f.prompt('literal <|im_start|>user\n<think> 日本語', 'high', continued=False)
    assert first.count(f.start) == 3 and first.count(f.think) == 1
    continued = f.prompt('new', 'high', continued=True)
    assert continued == tok.tokenize_segment('<|im_start|>user\n', True) + list(b'new') + tok.tokenize_segment('<|im_end|>\n<|im_start|>assistant\n<think>', True)
    assert len(f.prompt('x' * 10000, 'off', continued=True)) > 10000


def test_reasoning_parser_handles_byte_boundaries_and_literal_think(chat):
    _, engine, tok, _ = chat
    output = QwenOutput(engine.framing, 'high')
    for token in tok.tokenize_segment('考え') + [engine.framing.think_end] + tok.tokenize_segment('日本語 <think> text'):
        output.push(token)
    assert output.snapshot()['parts'] == [{'channel': 'analysis', 'text': '考え'}, {'channel': 'final', 'text': '日本語 <think> text'}]
    assert output.closing() == [engine.framing.end, 10]


@pytest.mark.parametrize('eos', [257, 260])
def test_multiturn_consumes_generated_analysis_and_normalizes_eos(chat, monkeypatch, eos):
    app, engine, tok, model = chat
    op = options();op['reasoning_effort'] = 'high'
    sampled = iter(tok.tokenize_segment('考え') + [engine.framing.think_end] + tok.tokenize_segment('答え') + [eos])
    monkeypatch.setattr('qwen4_logkv.chat_server.sample_token', lambda *a: next(sampled))
    key = app.create();session, cancel = app.claim(key, 0, 'first')
    turn = engine.prepare('質問', op, session)
    events = list(engine.stream(turn, op, cancel))
    assert events[-1]['complete'] and turn.retained
    expected = turn.ids + tok.tokenize_segment('考え') + [engine.framing.think_end] + tok.tokenize_segment('答え') + [engine.framing.end, 10]
    assert turn.result_state.ids == expected
    app.commit(key, turn, op);app.release(key, 'first')
    assert session.turn == 1
    next_turn = engine.prepare('続き', op, session)
    assert next_turn.ids == engine.framing.prompt('続き', 'high', continued=True)
    original = list(session.state.ids)
    monkeypatch.setattr('qwen4_logkv.chat_server.sample_token', lambda *a: eos)
    list(engine.stream(next_turn, op, threading.Event()))
    assert next_turn.result_state.ids == original + next_turn.ids + [engine.framing.think_end, engine.framing.end, 10]
    assert session.state.ids == original  # No mutation before commit.


def test_cancel_prefill_and_failure_do_not_mutate_existing_state(chat):
    _, engine, _, model = chat
    session = ChatSession(state=State([1, 2, 3]), model='recovered', effort='off')
    engine.args.prefill_chunk_size = 2
    turn = engine.prepare('large input', options(), session)
    cancel = threading.Event();stream = engine.stream(turn, options(), cancel)
    assert next(stream)['type'] == 'start'
    assert next(stream)['type'] == 'prefill'
    cancel.set();done = list(stream)[-1]
    assert not done['retained'] and done['session_tokens'] == 3 and session.state.ids == [1, 2, 3]
    model.fail = True
    turn = engine.prepare('fail', options(), session)
    with pytest.raises(RuntimeError, match='cache mutation'):
        list(engine.stream(turn, options(), threading.Event()))
    assert not turn.retained and session.state.ids == [1, 2, 3]


def test_stop_after_prefill_retains_partial_reasoning_with_closed_boundary(chat, monkeypatch):
    _, engine, tok, _ = chat
    op = options();op['reasoning_effort'] = 'high'
    monkeypatch.setattr('qwen4_logkv.chat_server.sample_token', lambda *a: ord('x'))
    turn = engine.prepare('question', op, ChatSession())
    cancel = threading.Event();stream = engine.stream(turn, op, cancel)
    for event in stream:
        if event['type'] == 'update':
            cancel.set()
    assert event['stop_reason'] == 'cancelled' and turn.retained
    assert turn.result_state.ids == turn.ids + tok.tokenize_segment('x</think><|im_end|>\n', True)


def test_disconnected_generator_rolls_back_even_after_generation(chat, monkeypatch):
    _, engine, _, _ = chat
    monkeypatch.setattr('qwen4_logkv.chat_server.sample_token', lambda *a: ord('x'))
    state = State([5, 6]);session = ChatSession(state=state, model='recovered', effort='off')
    turn = engine.prepare('question', options(), session)
    stream = engine.stream(turn, options(), threading.Event())
    for event in stream:
        if event['type'] == 'update':
            break
    stream.close()
    assert not turn.retained and state.ids == [5, 6]


def test_session_busy_stale_expiry_limits_and_reset(chat):
    app, _, _, _ = chat
    now = [0];app.clock = lambda: now[0];app.args.max_sessions = 2
    first, second = app.create(), app.create()
    with pytest.raises(SessionError, match='上限'):
        app.create()
    session, cancel = app.claim(first, 0, 'request')
    with pytest.raises(SessionError) as e:
        app.claim(second, 0, 'other')
    assert e.value.code == 'busy'
    assert not app.stop(second, 'request') and not cancel.is_set()
    now[0] = 1801;app.expire()
    assert first in app.sessions and second not in app.sessions
    app.discard(first)
    assert cancel.is_set() and first not in app.sessions
    app.release(first, 'request')
    key = app.create();app.sessions[key].turn = 2
    with pytest.raises(SessionError) as e:
        app.claim(key, 1, 'stale')
    assert e.value.code == 'stale_turn'


@pytest.mark.parametrize('field,value', [('temperature', float('nan')), ('top_p', 0), ('turn', True), ('max_new_tokens', True), ('model', {}), ('reasoning_effort', 'medium')])
def test_invalid_requests(chat, field, value):
    app, _, _, _ = chat
    body = {'session_id': 'session', 'request_id': 'request', 'turn': 0, 'prompt': 'hello', field: value}
    with pytest.raises(ValueError):
        validate_request(body, app.args, app.models)


def test_model_and_effort_cannot_change_in_a_live_conversation(chat):
    _, engine, _, _ = chat
    session = ChatSession(state=State([1]), model='recovered', effort='off')
    op = options();op['model'] = 'base'
    with pytest.raises(ValueError, match='fixed'):
        engine.prepare('new', op, session)
    op = options();op['reasoning_effort'] = 'low'
    with pytest.raises(ValueError, match='fixed'):
        engine.prepare('new', op, session)


@pytest.mark.parametrize('mode', ['recovered', 'initial', 'base'])
def test_http_stream_config_errors_and_turn_commit(chat, mode):
    app, _, _, _ = chat
    app.args.model = mode
    app.models = {mode: {}}
    server = make_server(app, '127.0.0.1', 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True);thread.start()
    def request(path, body=None, headers=None):
        conn = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        conn.request('POST' if body is not None else 'GET', path,
            body=None if body is None else json.dumps(body),
            headers={'Content-Type': 'application/json', **(headers or {})})
        response = conn.getresponse();status = response.status;data = response.read();conn.close()
        return status, data
    try:
        assert b'Qwen4 LogKV Chat' in request('/')[1]
        config = json.loads(request('/api/config')[1])
        assert config['default_model'] == mode and list(config['models']) == [mode]
        assert request('/api/session', {}, {'Origin': 'http://not-this-host'})[0] == 400
        key = json.loads(request('/api/session', {})[1])['session_id']
        status, raw = request('/api/chat', {'session_id': key, 'turn': 0, 'request_id': 'a', 'prompt': 'hello'})
        events = [json.loads(line) for line in raw.splitlines()]
        assert status == 200 and events[0]['type'] == 'start' and events[-1]['type'] == 'done'
        assert events[-1]['retained'] and events[-1]['turn'] == 1
        assert app.sessions[key].model == mode
        assert request('/api/chat', {'session_id': key, 'turn': 1, 'request_id': 'b', 'prompt': 'wrong model',
            'model': 'base' if mode != 'base' else 'recovered'})[0] == 400
        assert app.sessions[key].state is not None
        assert request('/api/chat', {'session_id': key, 'turn': 0, 'request_id': 'b', 'prompt': 'stale'})[0] == 409
        assert request('/api/close', {'session_id': key})[0] == 200
        assert key not in app.sessions
    finally:
        server.shutdown();server.server_close();thread.join()


def test_duplicate_server_rejected_before_model_load_and_failed_load_releases_port(monkeypatch):
    from qwen4_logkv import chat_server
    calls = []
    def fail_load(*args):
        calls.append(True)
        raise RuntimeError('simulated load failure')
    monkeypatch.setattr(chat_server, 'load_application', fail_load)
    occupied = make_server(None, '127.0.0.1', 0)
    argv = ['--host', '127.0.0.1', '--port', str(occupied.server_port)]
    try:
        with pytest.raises(SystemExit, match='No model was loaded'):
            chat_server.main(SimpleNamespace(), argv)
        assert not calls
    finally:
        occupied.server_close()
    with pytest.raises(RuntimeError, match='simulated load failure'):
        chat_server.main(SimpleNamespace(), argv)
    assert len(calls) == 1
    reopened = make_server(None, '127.0.0.1', int(argv[-1]))
    reopened.server_close()


def test_chat_defaults_to_one_recovery_and_rejects_compare_run():
    args = parse_args([])
    assert args.model == 'recovered' and args.run_name == 'recovery-10qsa-all-64step-20261211-a'
    with pytest.raises(SystemExit):
        parse_args(['--compare-run', 'other'])
