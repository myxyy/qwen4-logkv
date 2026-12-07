set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

setup:
    ./scripts/uv.sh sync --locked
    ./scripts/uv.sh run --locked qwen4-logkv prepare-storage

doctor:
    ./scripts/uv.sh run --locked qwen4-logkv doctor

metadata:
    ./scripts/uv.sh run --locked qwen4-logkv download-metadata

test:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' ./scripts/uv.sh run --locked pytest -q

validate-metadata:
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' ./scripts/uv.sh run --locked python scripts/validate_metadata.py
