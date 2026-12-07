"""Resolve project-local storage before importing torch or Hugging Face."""

from dataclasses import dataclass
import os
from pathlib import Path
import re

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DEFAULTS = {
    "MODEL_DIR": "models", "DATASET_DIR": "datasets",
    "CHECKPOINT_DIR": "checkpoints", "EXPERIMENT_DIR": "experiments",
    "LOG_DIR": "logs", "HF_HOME": "cache/huggingface",
    "TORCH_HOME": "cache/torch", "XDG_CACHE_HOME": "cache/xdg",
    "TRITON_CACHE_DIR": "cache/triton", "CUDA_CACHE_PATH": "cache/cuda",
    "TIKTOKEN_CACHE_DIR": "cache/tiktoken", "UV_CACHE_DIR": "cache/uv",
    "UV_PROJECT_ENVIRONMENT": "venvs/py312", "UV_PYTHON_INSTALL_DIR": "python",
    "TMPDIR": "tmp",
}


@dataclass(frozen=True)
class Settings:
    paths: dict[str, Path]
    model_id: str
    model_revision: str

    @property
    def model_path(self) -> Path:
        return self.paths["MODEL_DIR"] / self.model_id.replace("/", "--") / self.model_revision

    def prepare_storage(self) -> None:
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)


def _path(name: str, default: Path | None = None) -> Path:
    value = os.environ.get(name, str(default) if default is not None else "")
    path = Path(value).expanduser()
    if not value or not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path.resolve()


def load_settings(env_file: Path | None = None) -> Settings:
    """No mkdir or network. Local .env overrides inherited HF/uv paths."""
    env_file = env_file or Path(os.environ.get("QWEN4_LOGKV_ENV_FILE", PROJECT_ROOT / ".env"))
    load_dotenv(env_file, override=True)
    root = _path("DATA_DIR")
    if root.is_relative_to(PROJECT_ROOT) or PROJECT_ROOT.is_relative_to(root):
        raise ValueError("DATA_DIR must be separate from the source tree")
    paths = {"DATA_DIR": root}
    for name, suffix in PATH_DEFAULTS.items():
        paths[name] = _path(name, root / suffix)
    for name, suffix in (("HF_HUB_CACHE", "hub"), ("HF_DATASETS_CACHE", "datasets"),
                         ("HF_MODULES_CACHE", "modules")):
        paths[name] = _path(name, paths["HF_HOME"] / suffix)
    for name, path in paths.items():
        if not path.is_relative_to(root):
            raise ValueError(f"{name} must remain inside DATA_DIR")
    model_id = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen4-35B-A3B")
    revision = os.environ.get("BASE_MODEL_REVISION", "")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model_id):
        raise ValueError("BASE_MODEL_ID must be a namespace/model Hub ID")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("BASE_MODEL_REVISION must be a pinned 40-character SHA")
    for name, path in paths.items():
        os.environ[name] = str(path)
    return Settings(paths, model_id, revision)
