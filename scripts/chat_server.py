"""Start the local, stateful Qwen4/LogKV WebUI."""
from qwen4_logkv.settings import load_settings

settings = load_settings()

from qwen4_logkv.chat_server import main

if __name__ == '__main__':
    main(settings)
