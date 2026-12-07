#!/usr/bin/env bash
# Source trusted local settings before uv selects its cache and environment.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
if [[ ! -f .env ]]; then
    printf '%s\n' 'Create .env from .env.example before running uv.' >&2
    exit 1
fi
set -a
source .env
set +a
: "${DATA_DIR:?Set DATA_DIR in .env}"
: "${UV_CACHE_DIR:?Set UV_CACHE_DIR in .env}"
: "${UV_PROJECT_ENVIRONMENT:?Set UV_PROJECT_ENVIRONMENT in .env}"
: "${TMPDIR:?Set TMPDIR in .env}"
for storage_path in "$UV_CACHE_DIR" "$UV_PROJECT_ENVIRONMENT" "$TMPDIR"; do
    case "$storage_path" in
        "$DATA_DIR"/*) ;;
        *) printf '%s\n' 'uv paths and TMPDIR must be within DATA_DIR.' >&2; exit 1 ;;
    esac
done
export PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$UV_CACHE_DIR" "$TMPDIR"
exec uv "$@"
