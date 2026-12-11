# 最後のQSA（layer 39）の教師特徴抽出（2026-12-10）

**完了**: 2026-12-11 02:12 JSTに特徴・境界各1万件の全件監査まで正常終了。
末尾に新規run `distill-qsa39-10k-20261211` の蒸留コマンドを記載する。

同runの1 epoch蒸留と[単層・全10層同時置換の検証](stage10-validation-20261211.md)も完了した。

[layer 35の蒸留・検証](stage9-validation-20261210.md)完了後、ユーザーの指示で
最後のlayer 39の教師特徴を抽出する。保存済みの元教師のlayer 35ブロック出力から
layer 36〜39だけを計算する。この抽出と後続の単層蒸留で、全10 QSA分の重みが揃う。
全層を組み合わせた品質や長期対話の安定性は、別途評価が必要である。

## 条件と事前確認

- 元教師の固定revision: `849378c8db0d4537b7c6731738147378729d8920`。
  蒸留済み生徒や共同補正の重みを特徴抽出には使用しない。
- 既存と同じ1万完全会話、train 9,498 / validation 502、17,123,000 tokens。
  最大4095 token、CLIのmax-lengthは4096。過去analysis、token列、split・来歴を保持する。
- 再開元: `qsa35-grouped-10k-4096-20261210/boundaries/after-0035`。
  manifest SHA-256: `b57dfde70d3ab9c41afff0383f78e0488a61ddd3402fd56b1992590e089d7b0d`。
  完全な4残差streamを引き継ぐ。既存境界・特徴・checkpointは保持する。
- GPU 0×1、BF16、4層常駐。開始前に全GPUの空きとRAID空き約1.5 TiBを確認。
  新しい特徴と最終ブロック境界の保存容量は前回と同程度の約396 GiBを見込む。
- 再開元の完了マーカー・manifest hash、全1万状態ファイルの存在・保存先、
  source/model config/weight index/code/native実装のhashと依存版・lockを事前確認。
  全状態のhash・shape・有限値・token列は、本抽出開始時に再検査する。

抽出本体のコード変更はない。既存CLIで64件の実重みsmokeが正常終了し、
新しい特徴・境界の各64件もhash・shape・有限値・BF16・来歴の監査を通過した。
109,928 tokens、最大4095 token、抽出41.81秒、ピークallocated VRAM 9.114 GiB。
これは境界からの再開経路の検査で、先頭層から再計算したlayer 39との全件比較ではない。
全CPU suiteは繰り返していない。

前回layer 35は全件監査まで約2時間28分だった。今回のsmokeを時間比例換算し、
最終監査30分とI/O変動1時間を加えると約3.3時間。今回の目安は3〜4時間で、保証値ではない。

## 実行コマンド

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa39-grouped-10k-4096-20261210 \
  --layers 39 --layer-group-size 4 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05 \
  --resume-boundary /mnt/raid0/qwen4-logkv/datasets/qsa35-grouped-10k-4096-20261210/boundaries/after-0035
```

実際の起動はログ内の`run_job.py`を使い、抽出終了後の全件監査まで続ける。
同じ出力先へ二重起動しない。蒸留の自動起動は行わない。

## 保存先・監視

ログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa39-10k-20261210/`。
IDEで前回のlayer 35等の`job-status.json`を見ている場合は、今回のディレクトリへ切り替える。

- `job-status.json`: `extracting` → `verifying` → `verifying_boundary` → `completed`。
  `completed`は全件監査までの正常完了。失敗時は`failed`とエラーを記録する。
- `extraction.log`: 最初は再開元1万件の`verify_boundary`、その後にlayer 36〜39の計算。
  初期検査中にGPUの使用率が低くても正常。
- `launch.json` / `run_job.py`: 実行commit、コード・入力・依存hash、コマンドと監査手順。
- `preflight.json` / `smoke-verification.json` / `estimate.json`: 事前検査・smoke・見積もり。
- `verification.json`: 抽出後の特徴と境界を各1万件監査した結果。

```bash
cat /mnt/raid0/qwen4-logkv/logs/extract-qsa39-10k-20261210/job-status.json
tail -f /mnt/raid0/qwen4-logkv/logs/extract-qsa39-10k-20261210/extraction.log
```

特徴: `/mnt/raid0/qwen4-logkv/datasets/qsa39-grouped-10k-4096-20261210/layer-0039/`。
最終ブロック状態: 同じ出力rootの`boundaries/after-0039/`。
従来と同じく最終境界も保存し、特徴と併せて全件監査する。

## 開始記録

2026-12-10 23:42:57 JST、commit `d452fc6` の条件で起動。
GPU 0×1、coordinator PID 2543261、抽出launcher PID 2543263。
プロセスの生存と`phase=extracting`、再開元の境界検査が250/10,000件まで進んだことを確認した。
抽出後に特徴・最終境界の全件監査を自動実行する。
`job-status.json`の`phase=completed`と`verification.json`をもって正常完了とする。

## 完了確認と蒸留コマンド

2026-12-11 02:12:47 JST、全件監査まで正常終了（exit code 0）。
再開元の検査を含む抽出本体は7,362.78秒、終了後監査を含む全体は8,989.22秒
（約2時間30分）。最大allocated VRAMは9.115 GiB。
特徴・最終境界の各10,000件がSHA-256・shape・有限値・BF16・来歴の監査を通過した。
train 9,498 / validation 502、17,123,000 tokens、最大4095 tokenを保持し、
元のlayer 35境界manifestも変更されていない。

- 特徴: 144,679,174,000 bytes。
  manifest SHA-256: `e0dbb97bda74f5063a7e567cccf997d69be5c3fc17e51a92ad873ac8f6adf89a`。
- 最終ブロック境界: 280,698,947,152 bytes。
  manifest SHA-256: `39166d9fa0f4d2968af5d2abc91fb4b0b74bc4fafbee168985b090a12b88b6cb`。

コマンド提示時にも完了マーカー・manifest hash、全20,000ファイルの存在/サイズ、
入力・モデル・コード・lockのhash、依存/native実装の一致を再確認。
layer 3 cacheとのtoken・split・来歴一致と訓練CLIの引数解釈も確認した。
結果はログ内の`pretrain-check-20261211.json`。完了時の全tensor検査は繰り返していない。
訓練開始時には全特徴のhashを再検査するため、最初は`verify_cache`の表示が続く。

新規run `distill-qsa39-10k-20261211` は未使用、確認時点でGPU 0も空き。
以下はユーザーが起動するlayer 39単層の蒸留。前回と同じFP32、学習率1e-5、
relative MSE、chunk=4、1 epoch、時間制限なし。1 epochは9,498 optimizer steps。
対象層はデータmanifestから選択し、固定モデルのlayer 39から初期化する。
他層や共同補正のcheckpointは指定しない。こちらから訓練は起動していない。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa39-10k-20261211 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa39-grouped-10k-4096-20261210/layer-0039 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2
```

停止・監視:

```bash
just save-and-exit distill-qsa39-10k-20261211
just tensorboard
```

再開は同じ訓練コマンドへ`--resume latest`を追加する。最新2 checkpointを保持する。
TensorBoardは`0.0.0.0:6006`で待ち受ける。
layer 39の蒸留も完了し、全10 QSA分の単層checkpointが揃った。
全層を組み合わせた誤差・短い生成の結果は[全10 QSAの検証記録](stage10-validation-20261211.md)を参照。
長期対話の安定性は今後の検証対象である。
