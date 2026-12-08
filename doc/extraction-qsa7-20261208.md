# 次のQSA（layer 7）の教師特徴抽出（2026-12-08）

ユーザーの「次のQSA層の蒸留に向けて教師特徴を抽出」の指示に基づく実行条件。
進捗・終了判定は下記のjob-status.jsonを正とする。学習は自動起動しない。

## 条件

- 0始まりlayer 7、2番目のQSA。教師は固定revisionの元Qwen4。
  前段layer 3も元のQSAで計算する。各層を独立にAttention出力蒸留するためのcacheであり、
  layer 3をLogKV化した生徒状態からの特徴ではない。
- 前回と同じ `sft-conversations-10k-20261207-v2/conversations.jsonl` の1万件。
  source SHA-256: `a535f452a8874d77dc4c51e81910437bcbc2ec3d373075b797873046d2d9488e`。
  元データの詳細は [前回の抽出記録](extraction-10k-20261207.md) を参照。
- 最大4096 token、完全会話・過去analysis保持、reasoning low/highの既存マッピングを継承。
  入力17,123,000 tokens、train 9,498 / validation 502の同じ分割を使う。
- RTX 3090 GPU 0×1、BF16。前段を層ごとにGPUへ読み、4-stream中間状態はRAIDへ保存。
- 出力: `/mnt/raid0/qwen4-logkv/datasets/qsa7-sft-10k-4096-20261208`。
  既存のlayer 3 cache・訓練run・checkpointは変更しない。
- 最終特徴は前回と同じ約145 GB（約135 GiB）、中間状態を含む容量見積もり約470 GiB。
  開始前にRAID空き約4.1 TiBを確認。
- 前回layer 3の実測約3.2時間に、layer 3の残りとlayer 4〜6の処理を追加するため、
  **約6〜7時間を見込む**。実行時間はI/O負荷等で変わる。

## 動作確認

同じ入力の先頭8例/8,285 tokensでlayer 7まで実行し、正常終了。
全8ファイルのSHA-256、shape、有限値、BF16、layer 3 cacheと同じtoken列・分割を検証済み。
smoke cache: `/mnt/raid0/qwen4-logkv/datasets/qsa7-smoke-8-20261208`。
結果: 下記ログディレクトリの `smoke.log`、`smoke-verification.json`。
抽出本体のコード変更はなく、既存の `--layer 7` を使用する。

## 実行・監視

抽出本体のコマンド:

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa7-sft-10k-4096-20261208 \
  --layer 7 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05
```

この実行では上記を `logs/extract-qsa7-10k-20261208/run_job.py` から起動し、
完了後に全1万ファイルのSHA-256・shape・有限値・BF16・来歴を検査する。
layer 3 manifestと全例の入力token hash、元行番号、分割、ターン数、provenanceも照合する。
coordinatorは独立したバックグラウンドプロセスとして動く。
抽出途中の再開は未対応。既存出力先は上書きしないため、上記を重複実行しない。

ログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa7-10k-20261208/`。

- `job-status.json`: extracting → verifying → completed、失敗時failed。
- `extraction.log`: 抽出処理、50例ごとの進捗。
- `launch.json`: 実行コマンド、commit、ソースhash、入力manifest・uv.lockのhash。
- `verification.json`: 完了時の全件監査結果。
- `driver.log` / `launcher.pid`: coordinatorのログとPID。

```bash
tail -f /mnt/raid0/qwen4-logkv/logs/extract-qsa7-10k-20261208/extraction.log
cat /mnt/raid0/qwen4-logkv/logs/extract-qsa7-10k-20261208/job-status.json
```

抽出先のmanifest確定・incomplete.json除去だけでなく、coordinatorの
`phase=completed` と `verification.json` による全件検査完了まで確認する。
layer 7の訓練は新しいrun名で行う。layer 3との同時置換の推論評価は別途必要。

## 完了確認と蒸留コマンド

続いて実行したlayer 7の訓練も完了し、[単層・2層同時置換の検証結果](stage2-validation-20261208.md)を記録した。

全件監査まで正常終了（exit code 0、約5時間33分）。10,000ファイルのSHA-256・shape・
有限値・BF16・来歴と、layer 3と同じ入力/分割を確認済み。
train 9,498 / validation 502、17,123,000 tokens、特徴144,679,174,000 bytes。
manifest SHA-256: `7d2f85db6c93df6808c34dd7175f03429cdf5f983678c64d1ff3f190a8057a5b`。

以下はユーザーが起動するlayer 7単層の新規訓練。layerはcacheのmanifestから自動選択する。
layer 3と同じFP32・学習率1e-5・相対MSE・chunk=4で1 epoch、時間制限なし。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa7-10k-20261208 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa7-sft-10k-4096-20261208 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2

just save-and-exit distill-qsa7-10k-20261208
just tensorboard
```

途中からの再開は訓練コマンドに `--resume latest` を追加する。
layer 3のrun/checkpointは再開元に指定しない。今回の提示時点では訓練を起動していない。
