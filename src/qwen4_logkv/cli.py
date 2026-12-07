"""Storage and environment checks; model conversion is intentionally separate."""

import argparse
import importlib.metadata
import json
import sys

from .settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare-storage", "doctor", "download-metadata",
                                           "request-stop", "tensorboard"])
    parser.add_argument("--run-name", default="")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    settings = load_settings()
    if args.command == "request-stop":
        from .training_runtime import request_stop
        try:
            name = request_stop(settings, args.run_name or None)
        except ValueError as e:
            parser.error(str(e))
        print(f"save_and_exit requested for {name}; waiting for trainer to save at a step boundary.")
        return
    if args.command == "tensorboard":
        import subprocess
        if not 1 <= args.port <= 65535:
            parser.error("port must be between 1 and 65535")
        settings.prepare_storage()
        raise SystemExit(subprocess.call([
            sys.executable, "-m", "tensorboard.main", "--logdir", str(settings.paths['LOG_DIR']),
            "--host", args.host, "--port", str(args.port),
        ]))
    if args.command == "download-metadata":
        from .model_metadata import download_metadata
        print(download_metadata(settings))
        return
    if args.command == "prepare-storage":
        settings.prepare_storage()
        print(json.dumps({k: str(v) for k, v in settings.paths.items()}, indent=2))
        return
    # Settings must be loaded before imports that initialize external caches.
    import torch
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    result = {
        "python": sys.version.split()[0], "executable": sys.executable,
        "versions": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "huggingface-hub", "tiktoken", "xgrammar")},
        "torch_cuda": torch.version.cuda,
        "qwen4_config_registered": "qwen4_moe" in CONFIG_MAPPING,
        "paths": {k: str(v) for k, v in settings.paths.items()},
        "missing_directories": [k for k, v in settings.paths.items() if not v.is_dir()],
        "model_id": settings.model_id, "model_revision": settings.model_revision,
        "model_path": str(settings.model_path),
        "model_config_downloaded": (settings.model_path / "config.json").is_file(),
        "conversion_implemented": False,  # Whole-model conversion, kept as a boolean.
        "attention_adapter_implemented": True,
        "stage1_distillation_implemented": True,
        "full_model_conversion_implemented": False,
    }
    print(json.dumps(result, indent=2))
    if not result["qwen4_config_registered"] or result["missing_directories"]:
        raise SystemExit(1)
