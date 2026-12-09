# 第5 QSA（layer 19）の教師特徴抽出（2026-12-09）

ユーザーの次層抽出指示に基づき、同じ1万会話からlayer 19の特徴を抽出する。
保存済みのlayer 15の完全なブロック出力を使い、layer 16〜19だけを計算する。
前段は固定された元教師の状態で、蒸留済みLogKV層を挿した状態ではない。
前回の[4層構成の誤差](stage4-validation-20261209.md)を調整する共同学習とは別の処理。

## 条件・事前確認

- GPU 0×1、BF16、4層常駐。最大4096 token、train 9,498 / validation 502。
- 17,123,000 tokens、元の完全会話・過去analysis・同じtoken列と分割を保持。
- 再開元は `qsa15-grouped-10k-4096-20261208/boundaries/after-0015`。
  manifest SHA-256: `c4c9a3f6959cc94f83e75814e754da34ce31c073bf5aa8e9dd6d3656dd0a9cec`。
- 完了マーカー、manifest hash、入力・model config/weight index・抽出実装のhash、
  再開元全1万ファイルの存在を確認。本起動時に全状態のhash・shape・有限値・token列も検査する。
- GPU全台が空き、RAID空き約3.5 TiBを確認。旧cache・再開元は保持する。
- 64会話・109,928 tokens（最大4095）でlayer 15からの再開を試し、約41.1秒で完了。
  最大allocated VRAM約9.11 GiB。特徴と新しい境界を検査し、入力・分割等の継承も確認する。
  これは再開経路のsmokeで、先頭層から再計算したlayer 19との全件比較ではない。
- 64件の時間（起動時の境界検査を含む）を全token数へ比例換算すると約1.8時間。
  終了後監査30分・I/O変動1時間を加え約3.3時間、目安3〜4時間。
  8時間未満・GPU 1台の見込みで今回の指示に基づき起動する。実時間はI/O等で変動する。

## コマンドとログ

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-20261209 \
  --layers 19 --layer-group-size 4 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05 \
  --resume-boundary /mnt/raid0/qwen4-logkv/datasets/qsa15-grouped-10k-4096-20261208/boundaries/after-0015
```

coordinatorから実行する。同じ出力先へ二重起動しない。
本体の変更はなく、既存の層グループ抽出CLIを使用。CPU回帰suiteの再実行は行わない。

ログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa19-10k-20261209/`。

- `job-status.json`: 実行・監査の進捗。`phase=completed` が全件監査までの完了。
- `extraction.log`: 最初は再開元1万件の `verify_boundary`、その後にlayer 16〜19の計算。
- `run_job.py` / `launch.json`: 実行・自動監査と、コマンド・ソース・依存・再開元の来歴。
- `preflight.json` / `smoke-verification.json` / `estimate.json`: 事前確認と時間の根拠。
- `verification.json`: 新しい特徴・新しいブロック状態を各1万件監査した結果。

特徴の保存先は出力先の `layer-0019/`、次回用状態は `boundaries/after-0019/`。
完了後の訓練では `--data` に `layer-0019/` まで指定する。訓練は自動起動しない。
中間状態の保存・再開仕様は[層グループ抽出](extraction-grouped-20261208.md)を参照。

## 開始記録

2026-12-09 11:53 JST、commit `556349c` の条件でバックグラウンド起動した。
起動確認時の状態は `phase=extracting`。最初に再開元の全状態を検査する。
全件の完了判定は `job-status.json` と `verification.json` を参照する。

## 完了確認と蒸留コマンド

続いて実行したlayer 19の訓練も完了し、[単層・5層同時置換の検証](stage5-validation-20261209.md)を記録した。

2026-12-09 14:17 JSTに全件監査まで正常終了（exit code 0）。
再開元の検査を含む抽出本体は7,025秒、終了後監査等を含む全体は8,633秒（約2時間24分）。
最大allocated VRAM約9.12 GiB。見積もり3〜4時間より短く完了した。
特徴と最終ブロック状態は各10,000件、hash・shape・有限値・BF16等の監査を通過。
train 9,498 / validation 502、17,123,000 tokens、最大4095 tokenを保持した。
再開元layer 15のmanifestも変更されていない。

- 特徴144,679,174,000 bytes、境界状態280,698,947,152 bytes。
- 特徴manifest SHA-256: `7dd9df5b9915138266a2004e223de2d6ecbb5690352edc502b69a77624457a46`。
- 境界manifest SHA-256: `45099d38ff66699e5665f21c15c263d8c51c00cd1df54d056c03198f3bc6896d`。

コマンド提示前にも、監査結果とのmanifest hash一致、全20,000ファイルの存在・サイズ、
入力・モデル・コード・uv.lockのhash、不完全マーカーの不在、過去のlayer 3 cacheと同じ
token・split・来歴を確認した。結果は `pretrain-check-20261209.json`。
全tensor監査は繰り返していない。訓練開始時にも全特徴のhashを照合する。

以下はユーザーが起動するlayer 19単層の新規訓練。前回と同じFP32・学習率1e-5・relative MSE・
chunk=4、1 epoch、時間制限なし。対象層はmanifestから自動選択する。
過去の層のcheckpointは再開元に指定しない。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa19-10k-20261209 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-20261209/layer-0019 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2

just save-and-exit distill-qsa19-10k-20261209
just tensorboard
```

途中からの再開は訓練コマンドに `--resume latest` を追加する。
提示時点でrun名は未使用、GPUは全台空き。こちらから訓練は起動していない。
次回の教師抽出には `boundaries/after-0019` を使い、layer 20から続行できる。
