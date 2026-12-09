# 第5 QSA（layer 19）の蒸留検証（2026-12-09）

## 訓練完了・局所Attention

`distill-qsa19-10k-20261209` は1 epoch・9,498 step・16,257,964学習tokensで
`reason=num_epochs` により正常終了。全stepの連続性と損失・勾配ノルムの有限値を確認し、
保持checkpoint 9400/9498のhashを再照合した。最終state SHA-256:
`1e634f9e88d633c640ac232b4d84bb2e3a9c19e02535a21afaeb4e8ebd7a9ca0`。
訓練signatureのデータhashは抽出済みmanifest
`7dd9df5b9915138266a2004e223de2d6ecbb5690352edc502b69a77624457a46` と一致。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level biasは前回と同じ。
元教師の前段から抽出した特徴を使う単層Attention蒸留であり、前段の蒸留済み層との共同学習ではない。
19回のvalidationはstep 500の相対MSE 0.675805から最終0.378365へ単調減少した。
別途、validation 502会話のBF16教師特徴をFP32へ変換して再評価した。

| layer 19単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.01298669 | 1.25607368 |
| 蒸留済みLogKV | 0.00391196 | 0.37836545 |

全要素の二乗誤差と教師出力の二乗和を集約した相対MSEは約69.88%低下し、
蒸留済みの値は訓練終了時のログを再現した。

## 全モデルの条件

[第4 QSAの検証](stage4-validation-20261209.md) と同じコード・入力・計算条件。
固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、GPU 0×1、
CPU側のexpert重みと6 GiB GPU cacheを使用。各モデルの実際のroutingで評価する。

| mode | layer 3 / 7 / 11 / 15 | layer 19 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り5 QSA、30 GDN、FFN/router、PLE、4残差streamを保持する。
全QSAの変換ではなく、残るQSA cacheの容量は系列長に比例する。
短い4入力はsource行83/171/1613/6338（計1,669 tokens）、長めの1入力は行184
（3,929 tokens・2ターン）。入力の切り詰めはしない。

logit KLはKL(教師‖生徒)、自然対数・温度1、各入力の末尾32位置の平均。
top-1一致も同じ位置。router重なりは全入力tokenのtop-8集合の共通数/8で、順位・重みの一致ではない。
後段平均はlayer 19〜39の21層を等しく、入力はtoken数で重み付けする。

## 短い4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 | layer 19のtop-8重なり | layer 19〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 19未学習 | 0.102740 | 119 | 70.26% | 82.06% |
| layer 19蒸留済み | 0.043674 | 119 | 82.76% | 87.31% |
| 既存4層 | 0.181260 | 112 | 76.37% | 79.34% |
| 5層同時 | 0.274099 | 109 | 72.04% | 77.11% |

| source行 | layer 19未学習 | layer 19蒸留済み | 既存4層 | 5層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.013907 | 0.021812 | 0.013723 | 0.036896 |
| 171 | 0.173458 | 0.097427 | 0.253714 | 0.397270 |
| 1613 | 0.200281 | 0.037371 | 0.267498 | 0.274819 |
| 6338 | 0.023313 | 0.018086 | 0.190106 | 0.387412 |

単層蒸留ではKLが3例で低下し、1例では増加。平均は約57.49%低下するが、top-1合計は同じ119/128。
行171ではKL改善と同時にtop-1が28→26、行6338でも31→30となり、行1613では29→32へ増えた。
局所MSEの改善、最終出力分布の差、最上位候補の一致は別の指標として扱う。
5層同時では4層時に対して全4例でKLが増加し、平均で約1.51倍。routingの重なりも低下した。

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 19のtop-8重なり | layer 19〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 19未学習 | 0.122136 | 27 | 63.13% | 79.35% |
| layer 19蒸留済み | 0.093017 | 29 | 80.86% | 85.18% |
| 既存4層 | 0.180859 | 26 | 72.91% | 75.96% |
| 5層同時 | 0.292598 | 25 | 68.15% | 72.61% |

単層は改善する一方、5層構成では4層時よりKLが増え、top-1とroutingの重なりも下がる。
1例・末尾32位置の評価であり、長期対話や検索性能の検証ではない。
「前段4層は蒸留済み、layer 19だけ未学習」の対照は含まないので、
4層→5層の差を5層構成における蒸留前後の差と解釈しない。

## 実行・成果物

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-20261209/layer-0019 \
  --output /mnt/raid0/qwen4-logkv/logs/stage5-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

今回の出力先: `/mnt/raid0/qwen4-logkv/logs/stage5-validation-20261209-a/`。
同階層の `stage5-validation-20261209-a.training-audit.json` に5 runの終了状態、
保持checkpoint検証、validation履歴等を保存。評価ディレクトリにはコード来歴、
入力token列、各層routing、生成全文・token IDs・停止理由・時間を保存する。
実装変更はなく、CPU回帰suiteは再実行していない。

## 生成結果・表現上の問題

greedy、reasoning effort off、各応答96 tokenまで。計算、JSON配列、室内活動2項目、
次ターンの屋外活動1項目を要求する。次ターンは各条件自身の応答を含め、公式templateで
再prefillする。永続状態で長期間会話するテストではない。

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 19未学習 | 4/4 | 4/4 | 254 | 86 |
| layer 19蒸留済み | 4/4 | 4/4 | 262 | 89 |
| 既存4層 | 4/4 | 4/4 | 279 | 114 |
| 5層同時 | 4/4 | 4/4 | 284 | 120 |

全20応答・525生成tokenはEOSで終了し、同語連打・上限到達はなかった。
内容・項目数の粗い基準は満たすが、**蒸留済み単層と5層構成の両方に不要な英語混入を観測**した。

単層の屋外活動の回答:

> 散歩がてら、行ったことのない nearbyの公園やカフェをぶらぶら巡ってみる。

5層構成の室内活動の回答（抜粋）:

> お気に入りの音楽や映画 while 紅茶を淹れる
>
> 家具の位置やflowerを1つ替えるだけで

単層の「映画や本を…読んでみる」という動詞の選択、5層の「散歩がてら散策する」という
冗長さも記録した。後者は生成ループではない。項目数を満たすことを自然な日本語・品質保持の
合格と扱わず、未学習でも通過する簡単な課題の成功率だけで蒸留効果を判断しない。
全文・token IDsは `generations.json`、目視判定と具体例は `manual-review.json` に保存した。

## 完了・解釈

5入力・20応答の検証はexit code 0で完了。最初の層ロード記録から約1,331秒（約22分）、
最大allocated VRAM約17.60 GiB。使用GPUは終了後に解放した。
集計は `analysis-summary.json`、集計コードは `summarize.py` に保存。

- 既存4層構成のKL/top-1は前回の全5入力を完全再現。
- 元モデルと既存4層の計8応答は、前回の入力/出力token IDsまで完全一致。
- 未置換の前段（単層条件ではlayer 0〜18、複数層では0〜2）のrouter入力・選択は教師と一致。
- 評価で記録したソースhashは終了後も一致。

layer 19単独では局所MSEと平均logit KL、routingの重なりが改善する一方、
短い1入力のKLは増え、top-1一致の合計も増えなかった。改善は指標・入力に依存する。
5層同時では4層時に比べ、全5入力でKLが増加し、平均のtop-1とroutingの重なりも低下した。
短い応答は成立するが、5層構成の英語混入という表現上の問題も出ている。

固定教師入力で独立に学習した層の追加だけでは、組み合わせ時の誤差は解消されていない。
前段の生徒状態を考慮した再蒸留や、組み合わせたモデルのlogit KL等による調整が引き続き候補。
今回その訓練は行っておらず、長期対話・長期記憶・全QSA変換の品質も未検証。
