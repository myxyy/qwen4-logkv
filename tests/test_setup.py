import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from qwen4_logkv.settings import PATH_DEFAULTS, PROJECT_ROOT, load_settings


@pytest.fixture
def config(tmp_path, monkeypatch):
    for key in (*PATH_DEFAULTS, "DATA_DIR", "HF_HUB_CACHE", "HF_DATASETS_CACHE",
                "HF_MODULES_CACHE", "BASE_MODEL_ID", "BASE_MODEL_REVISION"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / '.env'
    template = (PROJECT_ROOT / '.env.example').read_text()
    path.write_text(template.replace('/mnt/raid0/qwen4-logkv', str(tmp_path / 'data')))
    # dotenv changes os.environ directly; restore the whole environment after each test.
    before = dict(os.environ)
    yield path
    os.environ.clear()
    os.environ.update(before)


def test_local_settings_override_inherited_cache_and_do_not_create_paths(config, monkeypatch):
    monkeypatch.setenv('HF_HOME', '/not-this-project')
    monkeypatch.setenv('HF_HUB_CACHE', '/not-this-project/hub')
    settings = load_settings(config)
    assert settings.paths['HF_HOME'] == settings.paths['DATA_DIR'] / 'cache/huggingface'
    assert os.environ['HF_HUB_CACHE'] == str(settings.paths['HF_HOME'] / 'hub')
    assert not settings.paths['DATA_DIR'].exists()
    settings.prepare_storage()
    assert all(p.is_dir() for p in settings.paths.values())


@pytest.mark.parametrize('line', [
    'DATA_DIR=relative', 'HF_HOME=/outside-project', 'BASE_MODEL_REVISION=main',
    'BASE_MODEL_ID=../../escape',
])
def test_invalid_storage_or_unpinned_model_rejected(config, line):
    with config.open('a') as f:
        f.write('\n' + line + '\n')
    with pytest.raises(ValueError):
        load_settings(config)


def test_symlink_storage_escape_rejected(config):
    settings = load_settings(config)
    root = settings.paths['DATA_DIR']
    root.mkdir()
    outside = root.parent / 'outside'
    outside.mkdir()
    (root / 'models').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='MODEL_DIR'):
        load_settings(config)


def test_vendored_core_and_reference_hashes():
    manifest = json.loads((PROJECT_ROOT / 'UPSTREAM.json').read_text())
    for item in manifest['files']:
        data = (PROJECT_ROOT / item['destination']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item['destination_sha256']


def test_metadata_allowlist_excludes_weights():
    from qwen4_logkv.model_metadata import FILES
    assert 'config.json' in FILES
    assert 'model.safetensors.index.json' in FILES
    assert all(not name.endswith(('.safetensors', '.bin', '.pt', '.pth')) for name in FILES)


def test_wrapper_overrides_paths_before_uv_selects_environment(tmp_path):
    project = tmp_path / 'project'
    (project / 'scripts').mkdir(parents=True)
    script = project / 'scripts/uv.sh'
    script.write_bytes((PROJECT_ROOT / 'scripts/uv.sh').read_bytes())
    root = tmp_path / 'artifacts'
    (project / '.env').write_text((PROJECT_ROOT / '.env.example').read_text().replace(
        '/mnt/raid0/qwen4-logkv', str(root)))
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake_uv = bin_dir / 'uv'
    fake_uv.write_text('#!/usr/bin/python3\nimport os, json\n'
                       'print(json.dumps({k:os.environ[k] for k in '
                       '["HF_HOME","UV_CACHE_DIR","UV_PROJECT_ENVIRONMENT","TMPDIR"]}))\n')
    fake_uv.chmod(0o755)
    env = dict(os.environ, PATH=f'{bin_dir}:' + os.environ['PATH'],
               HF_HOME='/old/hf', UV_CACHE_DIR='/old/uv', UV_PROJECT_ENVIRONMENT='/old/venv')
    result = subprocess.run(['bash', str(script), 'sync', '--locked'], cwd=tmp_path,
                            env=env, capture_output=True, text=True, check=True)
    paths = json.loads(result.stdout)
    assert paths['UV_PROJECT_ENVIRONMENT'] == str(root / 'venvs/py312')
    assert all(Path(p).is_relative_to(root) for p in paths.values())
