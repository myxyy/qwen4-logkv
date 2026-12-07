# qwen4-logkv

Qwen4-35B-A3BのQwen Sparse AttentionをLogKVへ変換する研究用リポジトリ。
現在は独立環境・参照コア・検証の初期セットアップ段階です。
Qwen4アダプター、蒸留、推論サーバは未実装です。

## セットアップ

```bash
cd /home/myxy/qwen4-logkv
# 初回のみ .env.example を .env にコピーする。このマシンでは作成済み。
./scripts/uv.sh sync --locked
./scripts/uv.sh run --locked qwen4-logkv prepare-storage
./scripts/uv.sh run --locked qwen4-logkv doctor
# metadata/tokenizerのみ取得。重みのダウンロードは行わない。
./scripts/uv.sh run --locked qwen4-logkv download-metadata
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/uv.sh run --locked pytest -q
```

`.env` は信頼できるローカル設定としてシェルから読み込むため、秘密情報とともにGit管理外です。
uv実行前に設定を読み、継承されたHF/uvパスより優先します。直接 `uv` を実行せずラッパーを使います。

## 保存先

ソース: `/home/myxy/qwen4-logkv`。大容量ファイル: `/mnt/raid0/qwen4-logkv`。

| ディレクトリ（DATA_DIR以下） | 用途 |
|---|---|
| `models/`, `datasets/` | 固定revisionのモデル、独自tokenizerによるデータ |
| `checkpoints/`, `experiments/`, `logs/` | 学習状態、生成記録、検証ログ |
| `cache/` | Hugging Face、torch、tiktoken、uv等のキャッシュ |
| `venvs/py312/`, `python/`, `tmp/` | 仮想環境、uv管理Python、一時ファイル |

`.venv` はRAID上の環境へのリンクです。既存llm-jpの環境・キャッシュ・成果物は変更しません。
モデルの取得手順と検証結果は [初期検証記録](doc/setup-validation-20261207.md)、
研究方針は [引き継ぎ書](doc/handoff-20261207.md) を参照してください。

## 出典と範囲

LogKVコアは [UPSTREAM.json](UPSTREAM.json) に記録した参照元の無改変コピーです。
テストのimport先のみ変更し、独立FP64参照・分割prefill・逐次生成・勾配の検証を維持します。
実行時にRecursiveCompressorやllm-jp-logkv作業ツリーへ依存しません。
Qwen4のモデル仕様は [MODEL.json](MODEL.json) に出典を固定します。
コードは [MIT](LICENSE)。モデルとtokenizerのライセンスは固定revisionのLICENSEを参照してください。
