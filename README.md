# qwen4-logkv

Qwen4-35B-A3BのQwen Sparse AttentionをLogKVへ変換する研究用リポジトリ。
現在はQSA単層のLogKVアダプター、教師特徴抽出、Attention出力蒸留を実装しています。
全モデルの変換・自己routingでの調整・推論サーバ・長期品質評価は次の段階です。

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

## 訓練の停止・再開とTensorBoard

単層のQ/K/V/Oをフルパラメータ更新する訓練CLIへ `TrainingRun` を接続しています。
FFN・routerは更新しません。既定は通算1 epoch、時間制限なし。
重み取得、データ形式、教師cache作成、学習条件と制限は
[段階1の蒸留手順](doc/stage1-distillation-20261207.md) を参照してください。
公開SFTから1万件を準備・抽出する実行条件は [1万件の特徴抽出](doc/extraction-10k-20261207.md)。

```bash
just weights  # 固定revisionの重み取得と全shardのSHA-256検証
./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input examples/multiturn-smoke.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 \
  --layer 3 --device cuda:0 --validation-fraction 0
./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name qsa3-smoke-20261207 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 --device cuda:0
```

```bash
just save-and-exit             # 実行中のrunが1つなら自動選択
just save-and-exit RUN_NAME    # 複数runがある場合に対象を指定
just tensorboard              # 0.0.0.0:6006で待ち受け
just tensorboard 6007          # ポート変更
just tensorboard 6006 127.0.0.1 # 待ち受けアドレスを変更
```

停止コマンドは要求を送信し、対応した訓練ループがoptimizer step境界でcheckpointを保存して終了します。
コマンドの成功は保存完了の通知ではありません。実行中のrunがなければエラーになり、
次の訓練を誤って停止させる要求は作りません。
再開は同じコマンドへ `--resume latest` を追加します。
最新2 checkpointを保持し、`--max-checkpoints N` で変更できます。

TensorBoardログは `logs/RUN_NAME/tensorboard/`、checkpointは `checkpoints/RUN_NAME/`。
どちらもDATA_DIR以下です。再開後も同じrun・通算stepで記録し、最新checkpointより後の
未保存stepのイベントは表示から除外します。
外部マシンからは `http://<訓練マシンのIPアドレス>:6006` で閲覧できます。
主要指標のタグと訓練ループへの接続方法は [訓練共通機能](doc/training-runtime-20261207.md) を参照してください。

## 出典と範囲

LogKVコアは [UPSTREAM.json](UPSTREAM.json) に記録した参照元の無改変コピーです。
テストのimport先のみ変更し、独立FP64参照・分割prefill・逐次生成・勾配の検証を維持します。
実行時にRecursiveCompressorやllm-jp-logkv作業ツリーへ依存しません。
Qwen4のモデル仕様は [MODEL.json](MODEL.json) に出典を固定します。
コードは [MIT](LICENSE)。モデルとtokenizerのライセンスは固定revisionのLICENSEを参照してください。
