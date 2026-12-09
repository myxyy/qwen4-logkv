# 5 QSAの共同補正実験（2026-12-09）

**完了**: 32 stepの訓練、5入力・12応答の比較、保存状態・再現性監査が正常終了。
未学習16会話のKLは1.13%低下、従来の短文4入力では14.19%低下。
3,929 token入力のKLは2.19%増加し、生成文の英語混入は残った。
補正経路の動作と部分的改善を確認した段階で、長文品質の回復は未確認。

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
本実験の実行規模はpreflightの時間・VRAM実測後に決めた。以下に条件と結果を記録する。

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
本runは完了済み。実際の32件は計12,001 tokens、1ターン31件＋2ターン1件。
128件全体は1ターン127件＋2ターン1件、heldout16件はすべて1ターン。
長期マルチターン改善を結論づける実験ではない。

実行状況: `logs/recovery-5qsa-32step-20261209-a/status.json`。
同ディレクトリの`launch.json`に全コマンド、`run_job.py`に訓練→評価の実行手順を保存。
訓練ログは`training.log`、標準出力は`train-console.log`。
終了時の検証出力は`logs/recovery-5qsa-validation-20261209-a/`。
`summarize.py`は32 step・有限値・非ゼロ勾配・checkpoint hash・split非重複を監査し、
補正前の入力/logit指標/生成tokenが第5 QSA検証を再現したか照合する。

自動集計worker `collect_results.py` も完了済み。`collection-status.json`に待機・監査・
完了/失敗を記録する。訓練と評価が両方正常終了した場合のみ`summarize.py`を実行し、
`analysis-summary.json`と`results.md`を同じrunログディレクトリへ保存する。
後者は自動集計であり、生成文の自然さ・内容の正しさは未判定と明記する。
保存停止時や訓練/評価失敗時は成功扱いで集計しない。

## 訓練完了と保存状態の監査

2026-12-09 16:00 JST起動。32 step・12,001 tokens、`reason=max_steps`で正常終了。
訓練ループとstep 0/16/32のvalidationを含め4,947.24秒（約82分27秒）。
1 step平均98.66秒（68.32〜119.45秒）、訓練時のピークGPU割当は13.309 GiB。
128件の1 epochを完走したのではなく、事前に決めた32件で停止した。

- step 1〜32の連続性、損失と全層の勾配の有限値・非ゼロを確認。
- 保持checkpointはstep 16/32。両方のSHA-256、model/optimizerの有限値、
  global step・scheduler・data cursorの整合性を再検査した。
- 元の5単層checkpointのhashを再照合。各層のQ/K/V/O更新を確認し、
  Q/K normは元の値と完全一致。projectionの更新量/元重みのFrobenius norm比
  `||ΔW|| / ||W||` は約0.0206〜0.0264%。
- run内の教師targetは学習32＋検証16＝48ファイル。すべてindexのSHA-256と一致。
- TensorBoardの32学習stepと3回のvalidation値がJSONログと一致。
- 監査スクリプト・結果: runログ内の `audit_checkpoints.py` / `checkpoint-audit.json`。

最終checkpoint:
`/mnt/raid0/qwen4-logkv/checkpoints/recovery-5qsa-32step-20261209-a/step-000000032`。
state SHA-256: `586d527ff73e0311d4a829f60bd6cd703e6369fe042c86f4f7de52f2831807f5`。
step 16のSHA-256: `0b877bddade8bbc7b28976c18d1112da52f6d69190ffb308081def8380315e7c`。

## 未学習16会話のKL

各会話の固定32位置（全roleから一様抽出、最後のtokenを除く）、全語彙の
KL(教師||生徒)、温度1。学習で使用した会話とは非重複。

| 補正step | 平均KL |
|---|---:|
| 0（補正前） | 0.419128 |
| 16 | 0.424492 |
| 32 | 0.414388 |

最終値は補正前より1.13%低下。16会話中10件で低下し、6件で増加した。
step 16では一度悪化しており、単調な改善ではない。小規模・単一seedの結果であり、
広い会話分布で安定して改善すると結論づけない。

## 従来の短文4入力

第5 QSA検証と同じsource行83/171/1613/6338。各入力の末尾32位置を評価するため、
上記の一様抽出32位置とは測定箇所が異なる。source行171は16会話の検証にも含まれ、
この2つの評価集合は完全に独立ではない。どちらにも学習32会話の混入はない。

| source行 | 補正前KL | 補正後KL | top-1一致 前→後 / 32 |
|---|---:|---:|---:|
| 83 | 0.036896 | 0.038976 | 31→31 |
| 171 | 0.397270 | 0.334560 | 24→25 |
| 1613 | 0.274819 | 0.280747 | 27→27 |
| 6338 | 0.387412 | 0.286521 | 27→27 |
| 平均・合計 | 0.274099 | 0.235201 | 109→110 / 128 |

平均KLは14.19%低下。ただし4例中2例は増加し、改善の大きさは入力によって異なる。

## 3,929 token・2ターン入力

学習した512 token以下とは別の長さで、既存検証と同じsource行184を使用する。
末尾32位置のKLは **0.292598 → 0.299005（2.19%増加）**。
top-1一致は **25/32 → 25/32**。この1例では長文側の改善は観測できなかった。
1例だけなので長文性能全体の悪化とも断定しない。

| router指標 | 短文4例・前 | 短文4例・後 | 3,929 token・前 | 3,929 token・後 |
|---|---:|---:|---:|---:|
| layer 19 top-8集合重なり | 72.04% | 72.15% | 68.15% | 68.17% |
| layer 19〜39 平均top-8重なり | 77.11% | 77.18% | 72.61% | 72.79% |
| layer 19 router入力相対MSE | 0.348414 | 0.346564 | 0.507979 | 0.505875 |

短文の集約は入力token数で重み付けし、後段平均は21層を等しく扱う。
router入力相対MSEの表値は各会話の相対MSEをtoken重みで平均したもの。
実際の生徒routingで測定し、教師のexpert選択は強制していない。
routing重なりと最終logit KLの変化は別の指標であり、片方の改善から他方を保証しない。

## 短い生成の確認

元モデル・補正前5層・補正後5層で、greedy・reasoning effort off・最大96 token、
算術1応答＋JSON1応答＋屋内→屋外の2ターン会話を比較した。
各ターンは公式templateで履歴を再構築する。永続状態での長期対話試験ではない。

| 条件 | 内容・形式の簡易判定 | EOS終了 | 生成tokens（EOS含む） |
|---|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 116 |
| 補正前5層 | 4/4 | 4/4 | 120 |
| 補正後5層 | 4/4 | 4/4 | 108 |

簡易判定は45だけの算術解答、指定順のJSON配列、屋内活動2つの箇条書き、
次ターンの屋外活動1つという内容・形式だけを評価する。日本語の流暢さの合格判定ではない。
全12応答でtoken上限到達や同語の連打は見られなかったが、計344生成tokenの短い確認に限る。

補正後も屋内活動の応答に **`お気に入りの音楽や映画 while 紅茶を淹れる`** が残った。
以前の`flower`は今回の応答にはないものの、英語混入・文の不自然さの解消とは扱えない。
屋外活動は `近所の公園を散歩がてら散策してみてください。` で要求には沿うが、
「散歩がてら散策」の冗長さが残る。補正前にも同様の表現があり、反復ループではない。

生成全文は評価ログの `generations.json`。assistantによる確認記録は
`manual-review.json`（自動指標と分離）へ保存した。

## 評価終了・再現性と判断

訓練・評価・自動監査はすべてexit code 0。起動から評価終了まで約96分23秒。
評価は5入力・12応答を完了し、評価時のGPU割当ピークは18.106 GiB。
終了後はGPU 0のモデル占有が解消された。

- 補正前の5入力のtoken IDs、末尾32位置のKL/top-1が第5 QSA検証と完全一致。
- 元モデルと補正前5層の計8応答もinput/output token IDsが第5 QSA検証と完全一致。
- 補正前後でlayer 0〜2のrouter入力とroutingが教師と完全一致。
- 学習32件はheldout16件・従来の5入力と非重複。元データのsplit/turn/token hash、
  source/manifest hash、実行コードhash、model revisionを再照合した。
- 結果: runログの `analysis-summary.json` / `results.md`、追加監査は
  `checkpoint-audit.json` / `provenance-audit.json`。

今回確認できたのは、**1 GPUで5層を共同補正でき、短文の一部でKLが改善する**こと。
heldout16件全体の改善は1.13%にとどまり、3,929 tokenの1例ではKLが2.19%増加した。
英単語混入も残っているため、品質回復に成功した、長文性能が改善したとは結論づけない。
32会話・約1.2万tokens・単一seedという小規模な試行であり、より長い訓練や別の条件での
効果は未検証。元の5 checkpointと今回の補正checkpointを両方保存し、自動的な置換は行わない。
