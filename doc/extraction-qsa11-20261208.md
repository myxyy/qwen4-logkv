# 次のQSA（layer 11）の教師特徴抽出（2026-12-08）

ユーザーの次層の特徴抽出指示に基づき、3番目のQSA（0始まりlayer 11）を抽出する。
約8〜9時間・GPU 0×1の条件について、ユーザーから
「実行時間について承知しました。実行お願いします。」と明示的に承認を得た。
この承認は今回の抽出に適用する。進捗・終了状態は下記job-status.jsonを正とする。

## 条件と所要時間

- 教師は固定revisionの元Qwen4。layer 3/7も元QSAで計算する。
- 前回と同じ `sft-conversations-10k-20261207-v2/conversations.jsonl` の1万件。
  最大4096 token、完全会話と過去analysis、同じtrain 9,498 / validation 502分割。
- GPU 0×1、BF16、層ごとの逐次ロード。学習の自動起動はしない。
- 最終特徴は約145 GB、中間状態を含む容量見積もり約470 GiB。
  開始準備時にGPU全台の空き、RAID空き約4.0 TiBを確認。
- layer 7の全件監査までの実測19,963秒に、通常QSA 1層約2,413秒とGDN 3層約7,193秒を加算。
  推定29,569秒（約8.21時間）、目安8〜9時間。I/O負荷等で変動する。
  詳細はログディレクトリの `estimate.json`。

出力先: `/mnt/raid0/qwen4-logkv/datasets/qsa11-sft-10k-4096-20261208`。
前の層のcache・訓練run・checkpointは保持する。

## 動作確認と監査

先頭8例/8,285 tokensでlayer 11まで正常終了し、全特徴のhash・shape・有限値・BF16と、
前回と同じ入力token列・分割であることを確認済み。結果は `smoke-verification.json` に保存した。
smoke出力先: `/mnt/raid0/qwen4-logkv/datasets/qsa11-smoke-8-20261208`。
本実行のcoordinatorは、抽出後に全1万ファイルのhash、shape、有限値、BF16、来歴を検査し、
layer 3 manifestとの全例のtoken hash・元行番号・分割・ターン数・provenanceを照合する。
抽出本体は変更せず、既存の `--layer 11` を使う。

## 起動条件とログ

本実行のコマンド（承認済み。coordinatorから起動）:

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa11-sft-10k-4096-20261208 \
  --layer 11 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05
```

coordinatorとログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa11-10k-20261208/`。

- `run_job.py`: 抽出・全件監査・状態更新。独立バックグラウンド起動用。
- `job-status.json`: 起動前はawaiting_confirmation。起動後はextracting → verifying → completed。
- `extraction.log`: 本抽出の処理層・件数。
- `verification.json`: 正常終了時の全件監査結果。
- `launch.json`: 起動条件、commit、ソース・依存lock・入力のhash。
- `authorization.json`: 今回の実行時間・GPU構成に対するユーザーの承認記録。

既存出力先は上書きしない。抽出途中からの再開は未対応。
`phase=completed` を全件検査まで完了した判定とする。
