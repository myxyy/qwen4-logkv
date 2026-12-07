"""Download an explicit metadata/tokenizer allowlist, never model weight shards."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

FILES = (
    "LICENSE", "README.md", "README-tokenizer.md", "config.json", "configuration.json",
    "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json",
    "tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py",
    "tiktoken.model", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json", "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt", "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json",
)


def download_metadata(settings) -> Path:
    # Caller loads settings before entering this function.
    from huggingface_hub import HfApi, snapshot_download

    settings.prepare_storage()
    info = HfApi().model_info(settings.model_id, revision=settings.model_revision)
    if info.sha != settings.model_revision:
        raise ValueError("Hub did not resolve the pinned revision")
    available = {f.rfilename for f in info.siblings}
    missing = set(FILES) - available
    if missing:
        raise ValueError(f"Expected metadata files missing: {sorted(missing)}")
    snapshot_download(settings.model_id, revision=settings.model_revision,
                      allow_patterns=list(FILES), local_dir=settings.model_path)
    records = []
    for name in FILES:
        data = (settings.model_path / name).read_bytes()
        records.append({"path": name, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = settings.model_path / f"metadata-manifest-{stamp}-{uuid.uuid4().hex[:8]}.json"
    result = {"model_id": settings.model_id, "revision": info.sha,
              "weights_downloaded": False, "remote_code_executed": False, "files": records}
    with path.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return path
