"""Download and verify every indexed weight shard at the pinned revision."""
import argparse
import json
from datetime import datetime, timezone
import uuid

from qwen4_logkv.settings import load_settings
from qwen4_logkv.training_runtime import _hash, _json


def main():
    settings = load_settings()
    from huggingface_hub import HfApi, snapshot_download
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--max-workers', type=int, default=4)
    args = p.parse_args()
    index = json.loads((settings.model_path / 'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    info = HfApi().model_info(settings.model_id, revision=settings.model_revision, files_metadata=True)
    if info.sha != settings.model_revision:
        raise ValueError('Pinned revision mismatch')
    remote = {f.rfilename: f for f in info.siblings}
    if not args.verify_only:
        snapshot_download(settings.model_id, revision=settings.model_revision, allow_patterns=shards,
                          local_dir=settings.model_path, max_workers=args.max_workers)
    records = []
    for name in shards:
        path, expected = settings.model_path / name, remote[name]
        digest = _hash(path)
        if not expected.lfs or digest != expected.lfs.sha256 or path.stat().st_size != expected.size:
            raise ValueError(f'Weight verification failed: {name}')
        records.append({'path': name, 'bytes': path.stat().st_size, 'sha256': digest})
        print(f'Verified {len(records)}/{len(shards)}: {name}', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = settings.model_path / f'weights-manifest-{stamp}-{uuid.uuid4().hex[:8]}.json'
    _json(output, {'model_id': settings.model_id, 'revision': settings.model_revision,
                   'index_sha256': _hash(settings.model_path / 'model.safetensors.index.json'),
                   'verified_against': 'Hub LFS SHA256 and size', 'files': records})
    print(output, flush=True)


if __name__ == '__main__':
    main()
