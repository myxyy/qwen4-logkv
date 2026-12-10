# 第6 QSA（layer 23）の教師特徴抽出（2026-12-09）

**完了**: 特徴・境界の各1万件を約2時間25分で抽出・監査済み。
末尾に新規run `distill-qsa23-10k-20261209` の蒸留コマンドを記載する。
その後の訓練も完了し、[単層・6層同時置換の検証](stage6-validation-20261210.md)を記録した。

出力品質の改善はいったん保留し、残る5 QSAの置換を進める方針に従い、次のlayer 23を抽出する。
今回の抽出対象はlayer 23のみ。次は27/31/35/39が残る。
[5層の共同補正](recovery-5qsa-20261209.md)とは別に、これまでの単層蒸留と同じ
固定された元教師の特徴を作る。補正後の生徒を教師にする変更は行わない。

## 条件と事前確認

- 同じ1万完全会話、train 9,498 / validation 502、17,123,000 tokens、最大4095 token。
  過去analysis、token列、split・来歴を引き継ぐ。CLIのmax-lengthは4096。
- 固定モデルrevision: `849378c8db0d4537b7c6731738147378729d8920`。
- 再開元: `qsa19-grouped-10k-4096-20261209/boundaries/after-0019`。
  manifest SHA-256: `45099d38ff66699e5665f21c15c263d8c51c00cd1df54d056c03198f3bc6896d`。
- layer 0〜19は再計算せず、保存済みの完全な4残差streamの状態からlayer 20〜23だけを計算。
  元の教師境界・特徴・蒸留checkpoint・補正実験は保持する。
- GPU 0×1、BF16、4層常駐。起動前に全GPUの空きとRAID空き約3.1 TiBを確認。
- 再開元の完了マーカー、manifest hash、入力・モデルconfig/weight index・抽出コードhash、
  全1万状態ファイルの存在・保存先を事前確認。本起動時に全状態のhash・shape・有限値・token列も照合。
- 保存済み64件のlayer 19状態からlayer 23までをsmoke実行。109,928 tokens、最大4095 token、
  35.75秒、ピークallocated VRAM 9.114 GiBで正常終了。新しい特徴と境界の各64件も監査を通過した。
  これは再開経路のsmokeで、先頭層から再計算したlayer 23との全件比較ではない。
- smokeの時間比例換算に最終監査30分・I/O変動1時間を加えて約3.1時間。
  前回layer 19の抽出・全件監査実績は約2時間24分。今回の目安は3〜4時間、保証値ではない。

抽出本体の変更はなく、既存CLIを使う。全CPU suiteは繰り返さず、実重みで対象層のsmokeと監査を行う。

## 実行コマンド

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa23-grouped-10k-4096-20261209 \
  --layers 23 --layer-group-size 4 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05 \
  --resume-boundary /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-20261209/boundaries/after-0019
```

coordinatorで抽出後の全件監査まで実行する。同じ出力先へ二重起動しない。
今回も訓練は自動起動せず、特徴・次層用境界の完了を確認してから蒸留へ進む。

## 保存先・監視

ログ: `/mnt/raid0/qwen4-logkv/logs/extract-qsa23-10k-20261209/`。
IDEで以前のlayer 15の`job-status.json`を見ている場合は、今回のディレクトリへ切り替える。

- `job-status.json`: `extracting` → `verifying` → `verifying_boundary` → `completed`。
  `completed` が全件監査までの正常完了。失敗時は`failed`とエラーを記録する。
- `extraction.log`: 初めは再開元1万件の`verify_boundary`、その後にlayer 20〜23の計算。
- `launch.json` / `run_job.py`: コマンド・実行commit・コード/入力/依存hashと自動監査の手順。
- `preflight.json` / `smoke-verification.json` / `estimate.json`: 事前検査・smoke・見積もり。
- `verification.json`: 新しい特徴と境界を各1万件監査した結果。

特徴: `/mnt/raid0/qwen4-logkv/datasets/qsa23-grouped-10k-4096-20261209/layer-0023/`。
次回用状態: 同じ出力rootの`boundaries/after-0023/`。次のlayer 27抽出はlayer 24から再開できる。

## 開始記録

2026-12-09 19:25 JST、commit `787fac7` の条件でバックグラウンド起動した。
GPU 0×1、coordinator PID 1095476、抽出launcher PID 1095478。
起動後の生存と `phase=extracting` を確認し、再開元の境界検査が100/10,000件まで進んだ。
初期検査中はGPUのモデル計算が始まっていなくても正常。全件検査の後にlayer 20〜23へ進む。
完了の判定は `job-status.json` の `phase=completed` と `verification.json` を参照する。

## 完了確認と蒸留コマンド

2026-12-09 21:50 JSTに全件監査まで正常終了（exit code 0）。
再開元の検査を含む抽出本体は7,115.81秒、終了後監査を含む全体は8,706.07秒
（約2時間25分）。最大allocated VRAMは9.115 GiB。
特徴と最終ブロック状態の各10,000件がhash・shape・有限値・BF16等の監査を通過した。
train 9,498 / validation 502、17,123,000 tokens、最大4095 tokenを保持。
元のlayer 19の再開用manifestも変更されていない。

- 特徴: 144,679,174,000 bytes。
  manifest SHA-256: `127789733da7191457be44bdc5ace9084b0f4eebcb25fc94d96f250d86f99a4b`。
- 次回用境界: 280,698,947,152 bytes。
  manifest SHA-256: `a1dac93abcdd15db220442c1dc6766550bd4c5d6bddd7261968e45cf7a36ce7b`。

コマンド提示時にも完了マーカー・manifest hash、全20,000ファイルの存在/サイズ、
source/model/code/lockのhash、既存layer 3 cacheとのtoken・split・来歴一致を再確認。
CLIの引数解釈と依存/native実装も照合した。結果はログ内の`pretrain-check-20261209.json`。
完了時の全tensor監査は繰り返していない。訓練開始時には全特徴のhashを再検査する。

新規run `distill-qsa23-10k-20261209` は未使用、GPU 0も空き。
以下はユーザーが起動するlayer 23単層の蒸留。前回と同じFP32・学習率1e-5・relative MSE・
chunk=4、1 epoch、時間制限なし。対象層はデータmanifestから自動選択する。
初回は固定モデルのlayer 23から初期化するため、他層のcheckpointや共同補正checkpointは指定しない。
こちらから訓練は起動していない。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa23-10k-20261209 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa23-grouped-10k-4096-20261209/layer-0023 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2

just save-and-exit distill-qsa23-10k-20261209
just tensorboard
```

途中からの再開は同じ訓練コマンドへ `--resume latest` を追加する。
今回の条件では1 epochは9,498 optimizer steps、最新2 checkpointを保持する。
次のlayer 27の教師特徴抽出には`boundaries/after-0023`を使用し、layer 24から続行できる。
