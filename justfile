set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments

setup:
    ./scripts/uv.sh sync --locked
    ./scripts/uv.sh run --locked qwen4-logkv prepare-storage

doctor:
    ./scripts/uv.sh run --locked qwen4-logkv doctor

metadata:
    ./scripts/uv.sh run --locked qwen4-logkv download-metadata

weights:
    ./scripts/uv.sh run --locked python scripts/download_weights.py

test:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' ./scripts/uv.sh run --locked pytest -q

validate-metadata:
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' ./scripts/uv.sh run --locked python scripts/validate_metadata.py

# No name selects the sole active run; multiple active runs require a name.
save-and-exit run_name='':
    ./scripts/uv.sh run --locked qwen4-logkv request-stop --run-name "$1"

tensorboard port='6006' host='0.0.0.0':
    ./scripts/uv.sh run --locked qwen4-logkv tensorboard --port "$1" --host "$2"

# Compare the completed ten-QSA recovery runs; extra flags can select host/device/port.
chat *args:
    ./scripts/uv.sh run --locked python scripts/chat_server.py --run-name recovery-10qsa-all-64step-20261211-a --compare-run recovery-10qsa-last-64step-20261211-a "$@"
