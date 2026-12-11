"""Local WebUI: NDJSON streaming, isolated persistent inference states, atomic turns.

The HTTP/session design follows llm-jp-logkv; token framing is Qwen4-specific.
No runtime imports or assets from the reference repositories.
"""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from .training_runtime import _hash, _json, _named
from .inference_placement import parse_devices

EFFORTS = ('off', 'low', 'high', 'xhigh')


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', default='recovery-10qsa-all-64step-20261211-a',
                   help='Joint recovery run; loads latest completed checkpoint')
    p.add_argument('--checkpoint', default='latest', help='latest, step directory name, or checkpoint path')
    p.add_argument('--model', choices=('recovered', 'initial', 'base'), default='recovered',
                   help='Load exactly one model: recovery checkpoint, its initial LogKV weights, or native Qwen4')
    p.add_argument('--device', default='cuda:0', help='GPU indices for one partitioned model, e.g. 0,1,2; or cpu')
    p.add_argument('--dtype', choices=('auto', 'float32', 'bfloat16', 'fp32', 'bf16'), default='auto',
                   help='auto: bfloat16 for multiple GPUs, float32 for one device')
    p.add_argument('--expert-placement', choices=('auto', 'resident', 'offload'), default='auto',
                   help='auto: fit experts in VRAM on multiple GPUs; keep legacy offload on one device')
    p.add_argument('--memory-reserve-gib', type=float, default=1.,
                   help='Free VRAM per GPU reserved for states/workspaces, before placing weights')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--expert-cache-gib', type=float, default=4)
    p.add_argument('--max-new-tokens', type=positive_int, default=512)
    p.add_argument('--prefill-chunk-size', type=positive_int, default=128)
    p.add_argument('--session-ttl', type=positive_int, default=1800)
    p.add_argument('--max-sessions', type=positive_int, default=4)
    p.add_argument('--reasoning-effort', choices=EFFORTS, default='off')
    p.add_argument('--temperature', type=float, default=0.)
    p.add_argument('--top-p', type=float, default=1.)
    args = p.parse_args(argv)
    try:
        args.devices = parse_devices(args.device)
    except ValueError as e:
        p.error(str(e))
    args.device = ','.join(args.devices)
    if args.dtype == 'auto':
        args.dtype = 'bfloat16' if len(args.devices) > 1 else 'float32'
    args.dtype = {'bf16': 'bfloat16', 'fp32': 'float32'}.get(args.dtype, args.dtype)
    if args.expert_placement == 'auto' and len(args.devices) == 1:
        args.expert_placement = 'offload'
    if not math.isfinite(args.memory_reserve_gib) or args.memory_reserve_gib < 0:
        p.error('--memory-reserve-gib must be finite and nonnegative')
    if not 0 <= args.port <= 65535:
        p.error('--port must be between 0 and 65535')
    if not math.isfinite(args.expert_cache_gib) or args.expert_cache_gib < 0:
        p.error('--expert-cache-gib must be finite and nonnegative')
    if not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1:
        p.error('temperature must be in [0,2] and top-p in (0,1]')
    return args


def resolve_checkpoint(settings, run_name, value='latest'):
    root = _named(settings.paths['CHECKPOINT_DIR'], run_name)
    if value == 'latest':
        candidates = []
        for path in root.glob('step-*'):
            if not path.name[5:].isdecimal() or not (path / 'complete.json').is_file():
                continue
            meta = json.loads((path / 'complete.json').read_text())
            if (meta.get('format') == 'qwen4-logkv-training-v1' and meta.get('run_name') == run_name
                    and meta.get('step') == int(path.name[5:]) and (path / 'state.pt').is_file()):
                candidates.append(path)
        if not candidates:
            raise ValueError(f'No completed checkpoints for {run_name}')
        path = max(candidates, key=lambda p: int(p.name[5:]))
    else:
        path = Path(value).expanduser()
        if path.parent == Path('.'):
            path = root / path
    path = path.resolve()
    meta = json.loads((path / 'complete.json').read_text())
    sig = meta['signature']
    if (meta.get('run_name') != run_name or sig.get('stage') != 'joint-logit-kl-v1'
            or sig.get('model_id') != settings.model_id or sig.get('revision') != settings.model_revision
            or _hash(path / 'state.pt') != meta['sha256']):
        raise ValueError(f'Invalid recovery checkpoint: {path}')
    return path, meta


class SessionError(ValueError):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


def session_id(body):
    value = body.get('session_id') if isinstance(body, dict) else None
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError('session_id is required')
    return value


def validate_request(body, args, models):
    if not isinstance(body, dict):
        raise ValueError('Expected a JSON object')
    session_id(body)
    request = body.get('request_id')
    if not isinstance(request, str) or not 1 <= len(request) <= 128:
        raise ValueError('request_id is required (at most 128 characters)')
    if type(body.get('turn')) is not int or body['turn'] < 0:
        raise ValueError('turn must be a nonnegative integer')
    prompt = body.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be nonempty')
    if 'messages' in body:
        raise ValueError('Send only the new prompt; history is retained by the server')
    model = body.get('model', args.model)
    if not isinstance(model, str) or model not in models:
        raise ValueError('Unknown model')
    effort = body.get('reasoning_effort', args.reasoning_effort)
    if effort not in EFFORTS:
        raise ValueError('Invalid reasoning effort')
    limit = body.get('max_new_tokens', args.max_new_tokens)
    if type(limit) is not int or not 1 <= limit <= args.max_new_tokens:
        raise ValueError(f'max_new_tokens must be in [1,{args.max_new_tokens}]')
    options = dict(model=model, reasoning_effort=effort, max_new_tokens=limit)
    for name, lower, upper in (('temperature', 0, 2), ('top_p', 0, 1)):
        v = body.get(name, getattr(args, name))
        if type(v) not in (int, float) or not math.isfinite(v) or not lower <= v <= upper or (name == 'top_p' and v == 0):
            raise ValueError(f'Invalid {name}')
        options[name] = v
    return request, prompt, options


class QwenFraming:
    def __init__(self, tokenizer, eos_ids):
        self.tokenizer, self.eos_ids = tokenizer, set(eos_ids)
        self.start, self.end, self.think, self.think_end = [
            self.control(s) for s in ('<|im_start|>', '<|im_end|>', '<think>', '</think>')]
        self.newline = tokenizer.tokenize_segment('\n', allow_special=False)

    def control(self, text):
        ids = self.tokenizer.tokenize_segment(text, allow_special=True)
        if len(ids) != 1 or self.tokenizer.decode(ids) != text:
            raise ValueError(f'Unexpected Qwen4 control encoding: {text}')
        return ids[0]

    def prompt(self, text, effort, *, continued):
        ids = self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True,
            add_generation_prompt=True, reasoning_effort=effort, preserve_thinking=True)
        if continued:
            marker = [self.start] + self.tokenizer.tokenize_segment('user\n', allow_special=False)
            index = next((i for i in range(len(ids)) if ids[i:i + len(marker)] == marker), None)
            if index is None:
                raise ValueError('Qwen4 user boundary missing from official template')
            ids = ids[index:]
        return ids


class QwenOutput:
    """Use structural token IDs; literal '<think>' text cannot switch channels."""
    def __init__(self, framing, effort):
        self.framing = framing
        self.reasoning = effort != 'off'
        self.tokens = []
        self.parts = [('analysis' if self.reasoning else 'final', [])]

    def push(self, token):
        self.tokens.append(token)
        if token in self.framing.eos_ids:
            return
        if token in (self.framing.think, self.framing.think_end):
            self.reasoning = token == self.framing.think
            channel = 'analysis' if self.reasoning else 'final'
            if self.parts[-1][0] != channel:
                self.parts.append((channel, []))
        else:
            self.parts[-1][1].append(token)

    def closing(self):
        return ([self.framing.think_end] if self.reasoning else []) + [self.framing.end] + self.framing.newline

    def snapshot(self):
        decode = self.framing.tokenizer.decode
        return {'raw': decode(self.tokens), 'parts': [{'channel': c, 'text': decode(ids)} for c, ids in self.parts]}


@dataclass
class ChatSession:
    state: object = None
    model: str | None = None
    effort: str | None = None
    turn: int = 0
    last_used: float = 0.


@dataclass
class PreparedTurn:
    ids: list
    initial_state: object
    result_state: object = None
    retained: bool = False


def sample_token(logits, temperature, top_p):
    import torch
    if temperature == 0:
        return logits.argmax().item()
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1:
        ordered, indices = probs.sort(descending=True)
        ordered[(ordered.cumsum(-1) - ordered) >= top_p] = 0
        return indices[torch.multinomial(ordered, 1)].item()
    return torch.multinomial(probs, 1).item()


class ChatEngine:
    def __init__(self, model, tokenizer, args, eos_ids):
        self.model, self.args = model, args
        self.framing = QwenFraming(tokenizer, eos_ids)

    def prepare(self, prompt, options, session):
        if session.state is not None and (options['model'], options['reasoning_effort']) != (session.model, session.effort):
            raise ValueError('Model and reasoning effort are fixed per conversation. Start a new conversation to change them.')
        ids = self.framing.prompt(prompt, options['reasoning_effort'], continued=session.state is not None)
        return PreparedTurn(ids, session.state)

    def stream(self, turn, options, cancel):
        import torch
        primary = self.args.devices[0]
        device = torch.cuda.device(primary) if primary.startswith('cuda:') else nullcontext()
        with device, torch.inference_mode():
            self.model.set_mode(options['model'])
            state = self.model.new_state() if turn.initial_state is None else turn.initial_state.fork()
            cached = state.offset
            started, decode_started = time.perf_counter(), None
            output = QwenOutput(self.framing, options['reasoning_effort'])
            count, prefilled, reason = 0, 0, 'length'
            def consume(ids):
                return self.model.forward_tokens(torch.tensor([ids]), state=state)[0]
            yield {'type': 'start', 'input_tokens': len(turn.ids), 'cached_tokens': cached}
            for start in range(0, len(turn.ids), self.args.prefill_chunk_size):
                if cancel.is_set():
                    break
                part = turn.ids[start:start + self.args.prefill_chunk_size]
                logits = consume(part)
                prefilled += len(part)
                yield {'type': 'prefill', 'processed_tokens': prefilled, 'input_tokens': len(turn.ids)}
            if not cancel.is_set():
                decode_started = time.perf_counter()
                for _ in range(options['max_new_tokens']):
                    if cancel.is_set():
                        break
                    token = sample_token(logits[0, -1], options['temperature'], options['top_p'])
                    count += 1
                    output.push(token)
                    if token not in self.framing.eos_ids:
                        logits = consume([token])
                    yield {'type': 'update', 'output_tokens': count, **output.snapshot()}
                    if token in self.framing.eos_ids:
                        reason = 'eos'
                        break
            if cancel.is_set():
                reason = 'cancelled'
            if prefilled == len(turn.ids):
                # Both official EOS choices become the historical assistant boundary.
                # Close interrupted thinking, then im_end + newline; retain all generated bodies.
                consume(output.closing())
                turn.result_state, turn.retained = state, True
            ended = time.perf_counter()
            snapshot = output.snapshot()
            final = ''.join(p['text'] for p in snapshot['parts'] if p['channel'] == 'final')
            yield {'type': 'done', 'stop_reason': reason, 'input_tokens': len(turn.ids), 'cached_tokens': cached,
                   'session_tokens': state.offset if turn.retained else cached, 'retained': turn.retained,
                   'output_tokens': count, 'seconds': ended - started,
                   'tokens_per_second': count / max(ended - decode_started, 1e-9) if decode_started else 0.,
                   'complete': reason == 'eos' and bool(final.strip()), **snapshot}


class ChatApplication:
    def __init__(self, engine, args, models, *, clock=time.monotonic):
        self.engine, self.args, self.models = engine, args, models
        self.clock, self.lock = clock, threading.Lock()
        self.sessions, self.active = {}, None

    def _expire(self):
        for key, session in list(self.sessions.items()):
            if (self.active is None or self.active[0] != key) and self.clock() - session.last_used >= self.args.session_ttl:
                del self.sessions[key]

    def expire(self):
        with self.lock:
            self._expire()

    def create(self):
        with self.lock:
            self._expire()
            if len(self.sessions) >= self.args.max_sessions:
                raise SessionError(503, 'session_limit', '会話数の上限です。他のタブで会話を閉じるか、有効期限後に再試行してください。')
            key = secrets.token_urlsafe(32)
            self.sessions[key] = ChatSession(last_used=self.clock())
            return key

    def discard(self, key):
        with self.lock:
            if self.active is not None and self.active[0] == key:
                self.active[2].set()
            self.sessions.pop(key, None)

    def claim(self, key, expected_turn, request_id):
        with self.lock:
            self._expire()
            session = self.sessions.get(key)
            if session is None:
                raise SessionError(410, 'session_expired', '会話の有効期限が切れました。「新しい会話」を開始してください。')
            if self.active is not None:
                raise SessionError(409, 'busy', '別の応答を生成中です。終了後に再送信してください。')
            if session.turn != expected_turn:
                raise SessionError(409, 'stale_turn', '会話の状態が変わりました。「新しい会話」を開始してください。')
            cancel = threading.Event()
            self.active = (key, request_id, cancel)
            return session, cancel

    def commit(self, key, turn, options):
        with self.lock:
            if key in self.sessions and turn.retained:
                session = self.sessions[key]
                session.state, session.model, session.effort = turn.result_state, options['model'], options['reasoning_effort']
                session.turn += 1

    def stop(self, key=None, request_id=None):
        with self.lock:
            if self.active is not None and (key is None or self.active[:2] == (key, request_id)):
                self.active[2].set()
                return True
            return False

    def release(self, key, request_id):
        with self.lock:
            if self.active is not None and self.active[:2] == (key, request_id):
                if key in self.sessions:
                    self.sessions[key].last_used = self.clock()
                self.active = None


def make_server(app, host, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def respond(self, status, value, content_type='application/json; charset=utf-8'):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            app = self.server.app
            if self.path == '/':
                self.respond(200, Path(__file__).with_name('chat.html').read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/api/config':
                self.respond(200, {'models': app.models, 'default_model': app.args.model,
                    'device': app.args.device, 'dtype': app.args.dtype,
                    **{key: getattr(app.args, key) for key in ('max_new_tokens', 'session_ttl', 'temperature', 'top_p', 'reasoning_effort')}})
            else:
                self.respond(404, {'error': 'Not found'})

        def read_body(self):
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                raise ValueError('Cross-origin requests are not supported')
            if self.headers.get_content_type() != 'application/json':
                raise ValueError('Content-Type must be application/json')
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0:
                raise ValueError('A nonempty body with Content-Length is required')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Expected a JSON object')
            return body

        def do_POST(self):
            app = self.server.app
            if self.path not in ('/api/chat', '/api/session', '/api/close', '/api/stop'):
                self.respond(404, {'error': 'Not found'})
                return
            try:
                body = self.read_body()
                if self.path == '/api/session':
                    self.respond(200, {'session_id': app.create(), 'turn': 0})
                    return
                key = session_id(body)
                if self.path == '/api/close':
                    app.discard(key)
                    self.respond(200, {'closed': True})
                    return
                if self.path == '/api/stop':
                    if not isinstance(body.get('request_id'), str):
                        raise ValueError('request_id is required')
                    self.respond(200, {'stopped': app.stop(key, body['request_id'])})
                    return
                request, prompt, options = validate_request(body, app.args, app.models)
                session, cancel = app.claim(key, body['turn'], request)
            except SessionError as e:
                self.respond(e.status, {'error': str(e), 'code': e.code})
                return
            except (ValueError, OSError) as e:
                self.respond(400, {'error': str(e)})
                return
            stream, streaming = None, False
            try:
                turn = app.engine.prepare(prompt, options, session)
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Accel-Buffering', 'no')
                self.send_header('Connection', 'close')
                self.end_headers()
                streaming = True
                stream = app.engine.stream(turn, options, cancel)
                for event in stream:
                    if event['type'] == 'done':
                        event['turn'] = session.turn + int(turn.retained)
                    self.send_event(event)
                    if event['type'] == 'done':
                        app.commit(key, turn, options)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                cancel.set()
            except Exception as e:
                if streaming:
                    try:
                        self.send_event({'type': 'error', 'error': str(e)})
                    except OSError:
                        pass
                else:
                    self.respond(400 if isinstance(e, ValueError) else 500, {'error': str(e)})
            finally:
                cancel.set()
                try:
                    if stream is not None:
                        stream.close()
                finally:
                    app.release(key, request)

        def send_event(self, event):
            self.wfile.write((json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n').encode())
            self.wfile.flush()

    class Server(ThreadingHTTPServer):
        def service_actions(self):
            self.app.expire()

    server = Server((host, port), Handler)
    server.app = app
    return server


def load_application(settings, args):
    checkpoints, model_options = [], {}
    if args.model == 'base':
        info = {'label': '元モデル · Native QSA', 'note': '元モデルのKVは会話長に応じて増えます。'}
    else:
        path, meta = resolve_checkpoint(settings, args.run_name, args.checkpoint)
        checkpoints.append((path, meta))
        sources = sorted(meta['signature']['initial_checkpoints'], key=lambda s: s['layer'])
        model_options.update(layer=sources[-1]['layer'], checkpoint=Path(sources[-1]['path']),
                             previous_checkpoints=[Path(s['path']) for s in sources[:-1]])
        if args.model == 'initial':
            info = {'label': f'補正前 · {len(sources)} QSA → LogKV',
                    'note': f'{args.run_name} の初期checkpoint構成'}
        else:
            model_options['recovery_checkpoint'] = path
            selected = meta['signature'].get('trainable_layers', meta['signature']['layers'])
            label = '全層補正' if selected == meta['signature']['layers'] else '最終層補正' if selected == [sources[-1]['layer']] else '選択層補正'
            info = {'label': f'{label} · step {meta["step"]}', 'note': f'{meta["run_name"]} / step {meta["step"]}'}
    from .full_inference import FullTextInference
    from transformers import AutoTokenizer
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    print(f'Loading one model: {info["label"]} ({args.model})…', flush=True)
    model = FullTextInference(settings.model_path, single_mode=args.model, **model_options,
        devices=args.devices, dtype=getattr(torch, args.dtype), expert_placement=args.expert_placement,
        memory_reserve_gib=args.memory_reserve_gib, expert_cache_gib=args.expert_cache_gib,
        progress=lambda e: print(json.dumps(e), flush=True))
    tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True, trust_remote_code=True)
    eos = json.loads((settings.model_path / 'generation_config.json').read_text())['eos_token_id']
    engine = ChatEngine(model, tokenizer, args, [eos] if isinstance(eos, int) else eos)
    return ChatApplication(engine, args, {args.model: info}), checkpoints


def main(settings, argv=None):
    args = parse_args(argv)
    # Reserve the real serving socket before hashes, torch imports, or GPU allocation.
    try:
        server = make_server(None, args.host, args.port)
    except OSError as e:
        raise SystemExit(f'Cannot listen on {args.host}:{args.port}: {e}. '
                         'Stop the existing server or choose another --port/--device. No model was loaded.') from e
    app = None
    try:
        app, checkpoints = load_application(settings, args)
        server.app = app
        record_startup(settings, args, app, checkpoints, server.server_port)
        print(f'Listening on http://{args.host}:{server.server_port}', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None:
            app.stop()
        server.server_close()


def record_startup(settings, args, app, checkpoints, port):
    import subprocess
    from .settings import PROJECT_ROOT
    record = settings.paths['LOG_DIR'] / ('chat-' + datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%dT%H%M%S') + '-' + secrets.token_hex(3) + '.json')
    record.parent.mkdir(parents=True, exist_ok=True)
    _json(record, {'arguments': vars(args), 'models': app.models,
        'placement': app.engine.model.placement,
        'checkpoints': [{'path': str(p), 'metadata': m} for p, m in checkpoints],
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
        'code_sha256': {str(p.relative_to(PROJECT_ROOT)): _hash(p) for p in
            list((PROJECT_ROOT / 'src/qwen4_logkv').glob('*.py')) + [Path(__file__).with_name('chat.html')]},
        'lock_sha256': _hash(PROJECT_ROOT / 'uv.lock'), 'port': port})
    print(f'Startup record: {record}', flush=True)
