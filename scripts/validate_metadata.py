"""Offline config/tokenizer smoke: no model tensors or GPU allocation."""

import hashlib
import json

from qwen4_logkv.settings import load_settings

settings = load_settings()

from transformers import AutoConfig, AutoTokenizer

config = AutoConfig.from_pretrained(settings.model_path, local_files_only=True)
text_config = config.text_config
assert config.model_type == 'qwen4_moe'
assert text_config.num_hidden_layers == 40
assert text_config.hc_count == 4
assert text_config.layer_types.count('linear_attention') == 30
assert sum(t in ('full_attention', 'indexed_attention') for t in text_config.layer_types) == 10
# Execute only the locally downloaded, revision-pinned official tokenizer code.
tokenizer = AutoTokenizer.from_pretrained(settings.model_path, local_files_only=True,
                                         trust_remote_code=True)
ids = tokenizer.apply_chat_template(
    [{'role': 'user', 'content': 'Write a Python function to merge two sorted linked lists. <think>'}],
    tools=[], add_generation_prompt=True, tokenize=True, reasoning_effort='high',
    preserve_thinking=True,
)
# Literal <think> in user text must not become a protocol delimiter.
assert ids.count(248068) == 1 and ids[-1] == 248068
message = '日本語のテスト。こんにちは。'
assert tokenizer.decode(tokenizer.encode(message)) == message
history = [
    {'role': 'user', 'content': '1+1は？'},
    {'role': 'assistant', 'reasoning_content': '計算を確認する。', 'content': '2です。'},
    {'role': 'user', 'content': 'ありがとう。'},
]
with_thinking = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True,
                                             reasoning_effort='high', preserve_thinking=True)
without_thinking = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True,
                                                reasoning_effort='high', preserve_thinking=False)
assert '計算を確認する。' in tokenizer.decode(with_thinking)
assert '計算を確認する。' not in tokenizer.decode(without_thinking)
print(json.dumps({
    'model_id': settings.model_id, 'revision': settings.model_revision,
    'config_type': type(config).__name__, 'tokenizer_type': type(tokenizer).__name__,
    'layers': text_config.num_hidden_layers, 'layer_types': text_config.layer_types,
    'residual_streams': text_config.hc_count,
    'tokenizer_example_ids': ids, 'japanese_roundtrip': True,
    'user_literal_control_token_is_ordinary_text': True,
    'thinking_history_toggle': True, 'weights_loaded': False,
    'local_tokenizer_code_executed': ['tokenization_qwen4.py', 'encoding_qwen4.py'],
    'config_sha256': hashlib.sha256((settings.model_path / 'config.json').read_bytes()).hexdigest(),
}, indent=2, ensure_ascii=False))
