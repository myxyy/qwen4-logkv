# 第9 QSA（layer 35）の教師特徴抽出（2026-12-10）

**完了**: 2026-12-10 22:39 JSTに特徴・境界各1万件の全件監査まで正常終了。
末尾に新規run `distill-qsa35-10k-20261210` の蒸留コマンドを記載する。

同runの1 epoch蒸留と[単層・9層同時置換の検証](stage9-validation-20261210.md)も完了した。

[layer 31の蒸留・検証](stage8-validation-20261210.md)完了後、ユーザーの指示で
次のlayer 35の教師特徴を抽出する。保存済みの元教師のlayer 31ブロック出力を使い、
layer 32〜35だけを計算する。今回の対象はlayer 35のみで、残りはlayer 39。

## 条件と事前確認

- 元教師の固定revision: `849378c8db0d4537b7c6731738147378729d8920`。
  蒸留済み生徒や共同補正の重みを特徴抽出には使用しない。
- 既存と同じ1万完全会話、train 9,498 / validation 502、17,123,000 tokens。
  最大4095 token、CLIのmax-lengthは4096。過去analysis、token列、split・来歴を保持する。
- 再開元: `qsa31-grouped-10k-4096-20261210/boundaries/after-0031`。
  manifest SHA-256: `4e6a8b9cff5a996d7a6d6285104db403314fcda4547a619fc886cbc6b59e14d6`。
  完全な4残差streamを引き継ぐ。既存境界・特徴・checkpointは保持する。
- GPU 0×1、BF16、4層常駐。起動前に全GPUの空きとRAID空き約1.9 TiBを確認。
  新しい特徴と最終境界の保存容量は前回と同程度の約396 GiBを見込む。
- 再開元の完了マーカー・manifest hash、全1万状態ファイルの存在・保存先、
  source/model config/weight index/code/native実装のhashと依存版・lockを事前確認。
  全状態のhash・shape・有限値・token列は、本抽出開始時に再検査する。

抽出本体のコード変更はない。既存CLIで64件の実重みsmokeが正常終了し、
新しい特徴・境界の各64件もhash・shape・有限値・BF16・来歴の監査を通過した。
109,928 tokens、最大4095 token、抽出42.13秒、ピークallocated VRAM 9.114 GiB。
これは境界からの再開経路の検査で、先頭層から再計算したlayer 35との全件比較ではない。
全CPU suiteは繰り返していない。

前回layer 31は全件監査まで約2時間28分だった。今回のsmokeを時間比例換算し、
最終監査30分とI/O変動1時間を加えると約3.3時間。今回の目安は3〜4時間で、保証値ではない。

## 実行コマンド

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa35-grouped-10k-4096-20261210 \
  --layers 35 --layer-group-size 4 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05 \
  --resume-boundary /mnt/raid0/qwen4-logkv/datasets/qsa31-grouped-10k-4096-20261210/boundaries/after-0031
```

実際の起動はログ内の`run_job.py`を使い、抽出終了後の全件監査まで続ける。
同じ出力先へ二重起動しない。蒸留の自動起動は行わない。

## 保存先・監視

ログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa35-10k-20261210/`。
IDEで以前のlayer 23等の`job-status.json`を見ている場合は、今回のディレクトリへ切り替える。

- `job-status.json`: `extracting` → `verifying` → `verifying_boundary` → `completed`。
  `completed`は全件監査までの正常完了。失敗時は`failed`とエラーを記録する。
- `extraction.log`: 最初は再開元1万件の`verify_boundary`、その後にlayer 32〜35の計算。
  初期検査中にGPUの使用率が低くても正常。
- `launch.json` / `run_job.py`: 実行commit、コード・入力・依存hash、コマンドと監査手順。
- `preflight.json` / `smoke-verification.json` / `estimate.json`: 事前検査・smoke・見積もり。
- `verification.json`: 抽出後の特徴と境界を各1万件監査した結果。

```bash
cat /mnt/raid0/qwen4-logkv/logs/extract-qsa35-10k-20261210/job-status.json
tail -f /mnt/raid0/qwen4-logkv/logs/extract-qsa35-10k-20261210/extraction.log
```

特徴: `/mnt/raid0/qwen4-logkv/datasets/qsa35-grouped-10k-4096-20261210/layer-0035/`。
次回用状態: 同じ出力rootの`boundaries/after-0035/`。
最後のlayer 39抽出ではlayer 36から再開できる。

## 開始記録

2026-12-10 20:11 JST、commit `0166327` の条件で起動。
GPU 0×1、coordinator PID 2340024、抽出launcher PID 2340026。
両プロセスの生存と`phase=extracting`、再開元の境界検査が100/10,000件まで進んだことを確認した。
抽出後に特徴・最終境界の全件監査を自動実行する。
`job-status.json`の`phase=completed`と`verification.json`をもって正常完了とする。

## 完了確認と蒸留コマンド

2026-12-10 22:39 JST、全件監査まで正常終了（exit code 0）。
再開元の検査を含む抽出本体は7,259.16秒、終了後監査を含む全体は8,866.60秒
（約2時間28分）。最大allocated VRAMは9.115 GiB。
特徴・最終境界の各10,000件がSHA-256・shape・有限値・BF16・来歴の監査を通過した。
train 9,498 / validation 502、17,123,000 tokens、最大4095 tokenを保持し、
元のlayer 31境界manifestも変更されていない。

- 特徴: 144,679,174,000 bytes。
  manifest SHA-256: `f0581ac70c46eddad65fa6713184f3cc85c23140c42cf170e1f3dd1cac061c6a`。
- 次回用境界: 280,698,947,152 bytes。
  manifest SHA-256: `b57dfde70d3ab9c41afff0383f78e0488a61ddd3402fd56b1992590e089d7b0d`。

コマンド提示時にも完了マーカー・manifest hash、全20,000ファイルの存在/サイズ、
入力・モデル・コード・lockのhash、依存/native実装の一致を再確認。
layer 3 cacheとのtoken・split・来歴一致と訓練CLIの引数解釈も確認した。
結果はログ内の`pretrain-check-20261210.json`。完了時の全tensor検査は繰り返していない。
訓練開始時には全特徴のhashを再検査するため、最初は`verify_cache`の表示が続く。

新規run `distill-qsa35-10k-20261210` は未使用、確認時点でGPU 0も空き。
以下はユーザーが起動するlayer 35単層の蒸留。前回と同じFP32、学習率1e-5、
relative MSE、chunk=4、1 epoch、時間制限なし。1 epochは9,498 optimizer steps。
対象層はデータmanifestから選択し、固定モデルのlayer 35から初期化する。
他層や共同補正のcheckpointは指定しない。こちらから訓練は起動していない。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa35-10k-20261210 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa35-grouped-10k-4096-20261210/layer-0035 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2
```

停止・監視:

```bash
just save-and-exit distill-qsa35-10k-20261210
just tensorboard
```

再開は同じ訓練コマンドへ`--resume latest`を追加する。最新2 checkpointを保持する。
TensorBoardは`0.0.0.0:6006`で待ち受ける。
最後のlayer 39抽出には保存済み`boundaries/after-0035`を利用し、layer 36から続行できる。
