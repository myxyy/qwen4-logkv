# 第4 QSA（layer 15）の蒸留検証（2026-12-09）

## 学習完了と局所損失

`distill-qsa15-10k-20261209` は1 epoch・9,498 step・学習16,257,964 tokensで
`reason=num_epochs` により正常終了。stepは連続し、全stepの損失・勾配ノルムは有限値。
保持checkpoint 9400/9498のSHA-256を再照合した。
最終state SHA-256: `7d82a857bd116a32092c67e5d38613fdc457b4d99510a8ec75ef4e0fca6e3e6f`。
訓練signatureと特徴manifest hash `c9faaa86a2f97765c584f57bdb9092f38a8a43e687fecd94f5b0266548ec56b5` は一致。

設定は前回と同じFP32・学習率1e-5・relative MSE・chunk=4・fixed level bias。
27,262,976個のAttentionパラメータを学習し、FFN/routerは学習していない。
validationは19回、step 500の相対MSE 0.688128から最終0.404399へ単調減少した。
step 500は学習途中のため、別途未学習状態とvalidation 502例で比較した。

| layer 15単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.02066109 | 1.61993156 |
| 蒸留済みLogKV | 0.00515782 | 0.40439889 |

相対MSEは約75.04%低下し、蒸留済みの値は学習終了時のログを再現。
BF16教師特徴をFP32へ変換し、全要素の二乗誤差と教師出力の二乗和を集約した値。
特徴は元QSAの前段から作成しており、前段を蒸留済みLogKVに置換した入力では学習していない。

## 比較条件

[第3 QSAの検証](stage3-validation-20261208.md) と同じ評価コード・入力・生成条件を使用。
モデルrevision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効。
GPU 0×1、CPUに保持したexpert重みと6 GiB GPU cacheで評価する。

| mode | layer 3 / 7 / 11 | layer 15 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り6 QSA、30 GDN、FFN/router、PLE、4本の残差streamを保持。
教師routingは強制せず、それぞれの状態から選ばれる実際のtop-kを比較する。
全QSA変換ではなく、残るQSAのKV cacheは系列長に比例する。

短い4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。いずれも切り詰めない。
logit KLはKL(教師‖生徒)、自然対数・温度1、各入力末尾32位置の平均。
router重なりはtop-8選択集合の共通数/8を全入力tokenで平均する。
後段の重なりはlayer 15〜39の25層を等しく重み付けする。順位・重みの一致ではない。

## 短い4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 | layer 15のtop-8重なり | layer 15〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 15未学習 | 0.139876 | 114 | 81.04% | 80.47% |
| layer 15蒸留済み | 0.022355 | 122 | 90.17% | 87.48% |
| layer 3＋7＋11 | 0.079080 | 118 | 80.89% | 81.71% |
| layer 3＋7＋11＋15 | 0.181260 | 112 | 78.91% | 79.37% |

| source行 | layer 15未学習 | layer 15蒸留済み | 既存3層 | 4層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.016117 | 0.002054 | 0.014044 | 0.013723 |
| 171 | 0.174729 | 0.035958 | 0.155988 | 0.253714 |
| 1613 | 0.248618 | 0.025135 | 0.047801 | 0.267498 |
| 6338 | 0.120037 | 0.026273 | 0.098486 | 0.190106 |

layer 15単独は4例すべてでKLが低下し、平均で約84.02%改善。
4層同時では3層時に比べ、1例はわずかに低下、3例は増加し、平均は約2.29倍になった。
top-1一致・router重なりも平均では低下する。局所Attention蒸留の成功と、
独立学習した層を組み合わせた際の誤差は別に評価する必要がある。

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 15のtop-8重なり | layer 15〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 15未学習 | 0.155615 | 29 | 72.62% | 77.89% |
| layer 15蒸留済み | 0.046488 | 30 | 86.53% | 86.54% |
| layer 3＋7＋11 | 0.081650 | 30 | 75.66% | 79.71% |
| layer 3＋7＋11＋15 | 0.180859 | 26 | 72.43% | 75.43% |

この1例でも単層蒸留は改善するが、4層同時では3層時に比べKL・top-1一致・routingが悪化。
末尾32位置・1例の評価であり、長期対話や検索・長期記憶の性能を示すものではない。
「前段3層が蒸留済みでlayer 15だけ未学習」の対照条件は含まないので、
この結果を4層構成におけるlayer 15の蒸留前後の差としては解釈しない。

## 実行条件・成果物

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa15-grouped-10k-4096-20261208/layer-0015 \
  --output /mnt/raid0/qwen4-logkv/logs/stage4-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

今回の出力先は `/mnt/raid0/qwen4-logkv/logs/stage4-validation-20261209-a/`。
同階層の `stage4-validation-20261209-a.training-audit.json` に4 runの終了状態・checkpoint検査・
validation履歴等を保存。評価ディレクトリには来歴、入力token列、各層routing、
生成文とtoken IDs、停止理由、計測時間を保存する。
実行コードの変更はなく、CPU suiteの再実行はしていない。

## 短い生成と完了確認

greedy、reasoning effort off、各応答96 tokenまで。計算、JSON配列、室内活動2項目、
次ターンの屋外活動1項目を求める。各条件の過去の回答を含め公式templateで再prefillする。
永続状態での長期対話の評価ではない。

| 条件 | 内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 15未学習 | 4/4 | 4/4 | 249 | 74 |
| layer 15蒸留済み | 4/4 | 4/4 | 271 | 107 |
| layer 3＋7＋11 | 4/4 | 4/4 | 257 | 86 |
| layer 3＋7＋11＋15 | 4/4 | 4/4 | 279 | 114 |

全20応答・計497生成tokenで同語連打・出力上限到達は見られなかった。
4層構成も室内活動2項目から屋外活動1項目へ切り替えられた。2ターン目の応答:

> **近所の公園や川沿いを散歩する** — 日光を浴びながら歩くだけで気分が明るくなり、運動不足の解消にもなります。

不要な言語混入は今回の20応答では観測しなかった。一方、未学習条件には
「読みたい本や映画」という動詞選択の不自然さがあった。
内容・形式の粗い判定と、文法・流暢さ・長期安定性は区別する。
未学習でも全課題を通過しており、この成功率だけで蒸留効果や品質保持を判断しない。
判定は `manual-review.json`、生成全文・token IDsは `generations.json` に保存。

5入力・20応答の評価はexit code 0で完了。最初の層ロード記録から約1,300秒（約22分）、
最大allocated VRAM約17.50 GiB。使用GPUは終了後に解放した。
`analysis-summary.json` に短い/長い入力を分けた集計と来歴検証を保存し、
集計コードは同ディレクトリの `summarize.py` に残した。

- 既存3層構成のKL/top-1一致は、前回の全5入力と完全一致。
- 元モデルと既存3層の計8応答は、前回の入力/出力token IDsまで完全一致。
- 未置換の前段（単層条件ではlayer 0〜14、複数層では0〜2）のrouter入力・選択は教師と一致。
- 評価で記録した全ソースhashは終了後も一致。

単層のAttention蒸留は、局所MSE・今回の最終logit KL・routingを改善した。
一方、4層同時置換では3層に比べ短い入力の平均KL・長めの入力のKLがともに約2倍以上となり、
top-1一致とroutingの重なりも低下した。今回の簡単な短い応答は成立しているが、
これを長期出力や一般的な指示追従の品質保持と解釈しない。

改善候補は、前段の生徒状態を考慮した再蒸留、組み合わせ後のlogit KL等による調整、
評価例の拡充。今回それらの学習は行っていない。
