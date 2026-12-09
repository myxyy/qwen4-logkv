# 5 QSAの共同補正実験（2026-12-09）

## 目的と実装

layer 3/7/11/15/19をそれぞれ単独で蒸留した重みを同時に使い、組み合わせ後の
誤差を最終logitのKLで補正する。元の5 checkpointは保存し、別runへ保存する。
教師は固定revision `849378c8db0d4537b7c6731738147378729d8920` のnative全モデル。
教師と生徒は同じtoken列を入力し、生徒は自分の隠れ状態と実際のtop-k routingで実行する。

- 更新対象: 5 LogKVのQ/K/V/O（Q側の出力gateを含む）、計136,314,880パラメータ。
- FFN、router、GDN、残るQSA、PLE、4残差stream、norm、lm_headは凍結。
  重みを更新しない部分も、入力および選択されたrouter scoreへの勾配は伝える。
  top-kの離散index自体は微分しない。教師routingの強制は行わない。
- 損失: KL(教師 || 生徒)、温度1、全語彙。各会話の末尾を除く位置から固定seedで32位置を
  一様抽出する。user/assistant/analysis等を区別しない。隠れ状態MSEとNTPは今回は加えない。
- FP32、TF32無効、AdamW（weight decay 0）、一定学習率1e-6、勾配clip 1。
- Expert重みはCPU保持、GPU cache 2 GiB。逆伝播時はexpert単位でVJPを再計算し、
  全expert重みをautogradのGPU保存対象にしない。block checkpointも併用する。
- 教師log-probは会話ごとにrun内へ保存し、SHA-256を確認して再利用する。
  lm_headとKLは8位置ずつ計算し、hidden勾配を集計してからdecoderへ逆伝播する。

`src/qwen4_logkv/recovery.py` が逆伝播経路、`train_recovery.py` が訓練、
`scripts/run_recovery.py` が入口。既存推論の既定動作は維持する。
`TrainingRun`を使い、`just save-and-exit RUN_NAME`、`--resume latest`、最新2保存、
TensorBoard、optimizer/scheduler/data cursor/RNGの復元に対応する。

## データ

`datasets/recovery-5qsa-128-512-20261209/manifest.json`（DATA_DIR以下）。
元の1万件cacheのtrain/validation区分を維持し、それぞれ128/16会話を選ぶ。
全144件52,354 tokens。512 token以下の完全な会話だけを選び、切り詰めはしない。
元データ・feature manifest・各token列のSHA-256とsource行番号を記録する。
短文だけでの補正可能性のpilotであり、4096-tokenや長期対話への適応を意味しない。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
 ./scripts/uv.sh run --locked python scripts/prepare_recovery_data.py \
 --data /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-20261209/layer-0019 \
 --output /mnt/raid0/qwen4-logkv/datasets/recovery-5qsa-128-512-NEW_NAME
```

## 検証・実行状況

小型モデルでexpert出力・入力/score勾配の参照一致、block checkpointと非checkpointの
勾配一致、更新対象の限定、保存停止後の再開と中断なし学習の重み一致、
共同checkpointの推論読込をテストする。

実重みpreflightはGPU 0×1で508-token会話の1 stepと505-token検証1件。
run `recovery-5qsa-preflight-20261209`、ログは `logs/同名/console.log`。
本実験の実行規模はpreflightの時間・VRAM実測後に決め、以下へ追記する。

実重みpreflightの508-token学習1 stepは121.52秒、ピーク12.974 GiB。
5層すべて有限・非ゼロ勾配で更新できた。CPU全体は220 passed（既知のsearchsorted警告1件）。
停止・再開テストではoptimizer/scheduler/data/RNG復元後の最終重みが中断なし学習と完全一致。

## 最初の補正run

`recovery-5qsa-32step-20261209-a`。GPU 0×1、まず32 stepに限定する。
128件の固定shuffleの先頭32会話を1回ずつ使用し、16 heldout会話をstep 0/16/32で評価。
およそ1〜2時間の想定。先行preflightの更新済み重みは使わず、元の単層checkpointから開始する。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
 ./scripts/uv.sh run --locked python scripts/run_recovery.py \
 --run-name recovery-5qsa-32step-20261209-a \
 --data /mnt/raid0/qwen4-logkv/datasets/recovery-5qsa-128-512-20261209 \
 --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
 --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
 --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
 --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
 --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
 --learning-rate 1e-6 --max-steps 32 --save-every 16 --eval-every 16
```

訓練後は `validate_full_model.py` の既存条件へ `--recovery-checkpoint CHECKPOINT` を
追加し、native / 補正前5層 / 補正後5層を比較する。既存短文4例、3,929-token入力1例、
4応答×3条件。検証結果から学習データを選び直さない。
`just save-and-exit recovery-5qsa-32step-20261209-a` で止めた場合は自動評価を実行しない。
TensorBoardは `just tensorboard`（0.0.0.0:6006）。主なタグは `loss/logit_kl`、
`validation/logit_kl`、`grad/layer_*`、`optim/grad_norm`、GPU peak、step秒数。

実装commit: `08e1158`。preflightは学習・検証・保存まで184.45秒で正常完了。
本runは起動済み。実際の32件は計12,001 tokens、1ターン31件＋2ターン1件。
128件全体は1ターン127件＋2ターン1件、heldout16件はすべて1ターン。
長期マルチターン改善を結論づける実験ではない。

実行状況: `logs/recovery-5qsa-32step-20261209-a/status.json`。
同ディレクトリの`launch.json`に全コマンド、`run_job.py`に訓練→評価の実行手順を保存。
訓練ログは`training.log`、標準出力は`train-console.log`。
終了時の検証出力は`logs/recovery-5qsa-validation-20261209-a/`。
`summarize.py`は32 step・有限値・非ゼロ勾配・checkpoint hash・split非重複を監査し、
補正前の入力/logit指標/生成tokenが第5 QSA検証を再現したか照合する。

自動集計worker `collect_results.py` も起動済み。`collection-status.json`に待機・監査・
完了/失敗を記録する。訓練と評価が両方正常終了した場合のみ`summarize.py`を実行し、
`analysis-summary.json`と`results.md`を同じrunログディレクトリへ保存する。
後者は自動集計であり、生成文の自然さ・内容の正しさは未判定と明記する。
保存停止時や訓練/評価失敗時は成功扱いで集計しない。
