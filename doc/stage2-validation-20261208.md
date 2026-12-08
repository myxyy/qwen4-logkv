# 第2 QSA（layer 7）の蒸留検証（2026-12-08）

## 学習完了の確認

`distill-qsa7-10k-20261208` は通算1 epoch、step 9498、学習16,257,964 tokensで
`reason=num_epochs` により正常終了。最新9400/9498のcheckpointのSHA-256を再照合した。
最終 `state.pt` SHA-256:
`4035eef3625bc05fb5c28fe407edcbaa1fe747df3fcbd3c6437f03a092f53e2c`。

モデルrevisionは `849378c8db0d4537b7c6731738147378729d8920`。
layer 7のQ/K/V/O（Qのゲート部分を含む）をFP32、学習率1e-5、相対MSEで更新。
Q/K norm、部分RoPE、FFN/router、GDN、PLE、4本の残差streamの扱いは前回と同じ。
「段階2」は2番目のQSAを指す。訓練方式は引き続き `attention-local-v1` であり、
前段layer 3を置換した状態での共同学習や、全モデルlogit KLでの学習は行っていない。

学習中のvalidationは19回。最初のstep 500の相対MSE 0.537133から、
最終0.332423まで全評価点で単調減少。これは学習前との比較ではない。
前回layer 3の最終値0.285312とは対象層・教師出力分布が異なるので、単純に優劣を比較しない。

## 局所Attentionの再検証

同じ検証502例のBF16教師特徴を使い、未学習/蒸留済みLogKVをFP32で計算。
全特徴ファイルのhashを照合し、全要素の二乗誤差と教師出力の二乗和を集約する。

| layer 7 | MSE | 相対MSE |
|---|---:|---:|
| 未学習 | 0.03002980 | 1.28906288 |
| 蒸留済み | 0.00774408 | 0.33242322 |

相対MSEは約74.21%低下。蒸留済みの値は学習終了時のvalidationと一致した。

## 全モデル評価の条件

実装commit `384aaef`。`FullTextInference` に複数checkpointの同時適用を追加した。
CPU回帰 **205 passed**、既知のnative QSA `searchsorted` 性能警告が1件。
追加テストは8層の小規模モデルで、2層置換、各条件の切り替え、元モデルへの復元、
3/5/1/2 token分割と一括forwardの一致、層ごとの独立state/offsetを確認する。
FP32 streaming比較はatol=1e-5、rtol=1e-4。

比較条件（ログ内のmode名）:

| mode | layer 3 | layer 7 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

各条件とも実際の生徒状態でMoEのtop-8を選び、教師routingは強制しない。
layer 3は `distill-qsa3-10k-20261207/step-000009498` を使用。
それ以外の8 QSA、30 GDN、全FFN/routerなどは固定した元の重み。
FP32、TF32無効、RTX 3090×1、CPU側expert重みと6 GiB GPU cacheを使用する。

- 短い同一入力: 前回と同じsource行83/171/1613/6338、計4例/1,669 tokens。
- 長めの入力: validationでsource順に最初の3584〜4096 tokenかつマルチターンの例。
  source行184、3,929 tokens、2ターン、reasoning effort high。
- 全入力を切り詰めず処理し、logitは各例の末尾32位置で比較。
  routingは全入力位置・全層で観測。短い4例と長い1例は別に集計する。
- 短い生成: 前回と同じ計算、JSON、雨の日の室内活動2つ、次ターンの晴れの日の屋外活動1つ。
  各条件4応答、greedy、reasoning effort off、各応答上限96 token。
  次ターンは各モデル自身の応答を公式templateに含めて再prefillする。

layer 7 Attention出力の比較は、前段layer 3を置換する条件では入力自体も変わる。
これを同じ教師入力で測る局所Attention MSEと混同しない。
長い入力の末尾32位置の分布比較は、長期対話・長期記憶・検索精度の検証ではない。

## 再現と保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa7-sft-10k-4096-20261208 \
  --output /mnt/raid0/qwen4-logkv/logs/stage2-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

今回の成果物: `/mnt/raid0/qwen4-logkv/logs/stage2-validation-20261208-a/`。
`training-audit.json` に両runの終了状態、checkpointの検証hash、学習ログhash、validation履歴。
`metadata.json`、`checkpoint.json`、`previous-checkpoints.json` にコードと重みの来歴。
`prefix-comparisons.json` に入力token列、各層routing、logit KL等。
`generations.json` に全質問・出力文字列・token IDs・停止理由・時間を保存する。
再実行時は新しいoutputを指定する。

## 短い4入力の結果

KLは元モデルとのKL(教師‖生徒)、自然対数・温度1、末尾32位置×4例の平均。
top-1一致は同じ128位置。top-8重なりは選択集合の共通数/8を全入力tokenで平均し、
後段平均ではlayer 7〜39の33層も等しく重み付けする。順序やrouting weightの一致ではない。

| 置換条件 | 平均logit KL | top-1一致 / 128 | layer 7のtop-8重なり | layer 7〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 7未学習 | 0.075628 | 114（89.06%） | 81.13% | 83.18% |
| layer 7蒸留済み | 0.041254 | 119（92.97%） | 89.99% | 88.07% |
| layer 3蒸留済み | 0.041963 | 127（99.22%） | 89.80% | 87.73% |
| layer 3＋7蒸留済み | 0.042877 | 123（96.09%） | 85.50% | 84.62% |

layer 7単独の蒸留で平均KLは約45.45%低下し、実際のroutingも教師へ近づいた。
ただし各例での改善を保証するものではなく、4例中2例はKLが増えた。

| source行 | layer 7未学習 | layer 7蒸留済み | layer 3蒸留済み | layer 3＋7蒸留済み |
|---|---:|---:|---:|---:|
| 83 | 0.007316 | 0.008795 | 0.006157 | 0.004209 |
| 171 | 0.199548 | 0.075412 | 0.024860 | 0.080040 |
| 1613 | 0.057643 | 0.034007 | 0.030952 | 0.034640 |
| 6338 | 0.038005 | 0.046801 | 0.105882 | 0.052618 |

layer 3だけのlogit KL/top-1は前回の4例と同じ値を再現した。
layer 7だけの条件ではlayer 0〜6、layer 3を含む条件ではlayer 0〜2のrouter入力・
選択が教師と完全一致した。置換対象より前の層に条件切り替えの影響はない。

2層同時では、layer 3だけに比べて平均KLは近いものの、top-1一致率とroutingの重なりが下がる。
平均値だけで誤差の累積がないとは判断できない。各層を独立に教師入力で学習したため、
組み合わせた際にlayer 7へ入る生徒状態への適合は直接訓練していない。

## 3,929 token・2ターンの入力

| 置換条件 | 末尾32位置のlogit KL | top-1一致 / 32 | layer 7のtop-8重なり |
|---|---:|---:|---:|
| layer 7未学習 | 0.050843 | 31 | 73.47% |
| layer 7蒸留済み | 0.014114 | 32 | 86.83% |
| layer 3蒸留済み | 0.029786 | 31 | 89.16% |
| layer 3＋7蒸留済み | 0.046047 | 29 | 82.93% |

この1例ではlayer 7単独の蒸留が改善する一方、2層同時置換はlayer 3だけより
最終分布の差が大きくなる。単層の改善が組み合わせ後の改善を保証しないことを示す例。
ただし1例・末尾32位置の比較なので、長文性能全体の結論には使わない。
3,929 tokenの全入力をFP32で処理し、全条件のlogitが有限値であることを確認した。

## 短い生成の結果

4課題は計算の答え、JSONの形式/順序、室内活動2項目、次ターンの屋外活動1項目で判定。
内容・個数は目視確認。流暢さを含む総合ベンチマークではない。

| 条件 | 課題成功 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 7未学習 | 4/4 | 4/4 | 247 | 69 |
| layer 7蒸留済み | 4/4 | 4/4 | 273 | 93 |
| layer 3蒸留済み | 4/4 | 4/4 | 285 | 123 |
| layer 3＋7蒸留済み | 4/4 | 4/4 | 247 | 64 |

全20応答、計465生成tokenで同語連打・上限到達はなかった。
元モデルとlayer 3単独の8応答は、前回の入力/出力token IDsまで完全一致した。
2層同時置換の2ターン目は「近くの公園を散歩がてらぶらぶら出かけてみる」と返し、
雨の日の室内活動から屋外活動へ切り替わった。
各条件とも簡単な課題を通過したので、この成功率では蒸留による差を識別できない。
また、2層同時の生成は64 tokenに限られ、長期反復耐性を示す結果ではない。

## 完了・解釈

評価プロセスはexit code 0、`completed.json` に5入力・20応答の正常終了を記録。
peak allocated VRAM **17.30 GiB**。GPU 1台で実施し、終了後は解放した。
CPU側expert重みの転送とGDN参照実装を使うため、最適化済みの推論速度の評価ではない。
`analysis-summary.json` に短い/長い入力を分けた集計、生成件数、主要成果物hashを保存。
`consistency-audit.json` に前回の数値結果の再現と、未置換の前段層の一致を記録した。

layer 7単層の蒸留は局所MSE・今回の平均logit KL・routingの重なりを改善した。
2層同時置換でも短い指示応答は成立するが、単層の損失改善だけで組み合わせ後の
誤差を判断できない。長めの1例では、2層同時の分布差とrouting差がlayer 3単独より増えた。
今後さらに層を増やす場合も同時置換で評価を継続し、誤差が大きくなる場合には、
前段の生徒状態を考慮した学習や最終logit KLによる調整を検討する。
これらは次の候補であり、この検証で実装・訓練したものではない。
残り8 QSAのKV cacheは系列長に比例する。全QSA変換・長期対話・長期記憶性能は未検証。
