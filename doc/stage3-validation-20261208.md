# 第3 QSA（layer 11）の蒸留検証（2026-12-08）

## 学習完了

`distill-qsa11-10k-20261208` は通算1 epoch・step 9498・学習16,257,964 tokensで
`reason=num_epochs` により正常終了。保持されているstep 9400/9498のSHA-256を再照合した。
最終 `state.pt` SHA-256:
`ee746f1f419f254da570169f184810636cd9c1f1c2956d2d72c7b200b07dd781`。
モデルrevision: `849378c8db0d4537b7c6731738147378729d8920`。
データmanifestのhashもcheckpointの訓練signatureと一致した。

validationは19回。最初のstep 500の相対MSE 0.566330から最終0.349021へ単調減少。
最終MSEは0.00657175。step 500は未学習状態ではないため、別途未学習LogKVと比較する。
対象はlayer 11の単層Attention出力蒸留（FP32、相対MSE、学習率1e-5、chunk=4）。
前段を元QSAで計算した教師特徴を使い、layer 3/7との共同学習はしていない。

## 評価条件

既存の `validate_full_model.py` / `FullTextInference` を変更せずに使用する。
前回の [第2 QSA検証](stage2-validation-20261208.md) と同じ入力・計算精度・生成条件。

| mode | layer 3 / 7 | layer 11 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

- 局所比較: validation 502例の教師入力/出力、特徴hashも再照合。
- 全モデル: 短い4入力（source行83/171/1613/6338、計1,669 tokens）と、
  3,929 token・2ターンの1入力（source行184）。入力を切り詰めない。
  最終logit KL/top-1一致は各例の末尾32位置、routingは全入力位置で比較する。
- 生成: 計算、JSON、室内活動2項目、次ターンの屋外活動1項目。
  各条件4応答、greedy、reasoning effort off、各応答96 tokenまで。
  次ターンは各モデル自身の応答を含め、公式templateで再prefillする。
- 全モデルはFP32、TF32無効、実際の生徒routing。GPU 0×1、CPU側expert重みと6 GiB GPU cache。
- 対象以外の7 QSA、30 GDN、FFN/router、PLE、4本の残差streamを保持。
  全QSA変換・長期対話の検証ではなく、残りのQSA cacheは系列長に比例する。

3層同時置換ではlayer 11の入力も教師と異なるため、そのAttention出力誤差を
同じ教師入力で測る局所MSEと混同しない。短い4例と長めの1例は別に集計する。

## 再現・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa11-sft-10k-4096-20261208 \
  --output /mnt/raid0/qwen4-logkv/logs/stage3-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

今回の成果物: `/mnt/raid0/qwen4-logkv/logs/stage3-validation-20261208-a/`。
同階層の `stage3-validation-20261208-a.training-audit.json` に3 runの終了状態・
保持checkpointの検証hash・学習ログhash・validation履歴を保存した。
評価ディレクトリにはコード/重みの来歴、全入力token列、各層routing、logit指標、
全生成文・出力token IDs・停止理由・時間を保存する。再実行時は新しいoutputを使う。

## 局所Attentionの結果

| layer 11 | MSE | 相対MSE |
|---|---:|---:|
| 未学習 | 0.02469306 | 1.31142909 |
| 蒸留済み | 0.00657175 | 0.34902054 |

同じvalidation 502例のBF16教師特徴に対して、LogKVをFP32で計算。
全要素の二乗誤差/教師出力の二乗和を集約した相対MSEは約73.39%低下し、
蒸留済みの値は学習終了時のログを再現した。他層とは教師出力分布が異なるため、
この値の大小だけで層間の優劣を比較しない。

## 短い4入力の結果

KLは元モデルとのKL(教師‖生徒)、自然対数・温度1、末尾32位置×4例の平均。
top-1一致は同じ128位置。top-8重なりは選択集合の共通数/8を全入力tokenで平均し、
後段平均ではlayer 11〜39の29層も等しく重み付けする。routing weightや順位の一致ではない。

| 置換条件 | 平均logit KL | top-1一致 / 128 | layer 11のtop-8重なり | layer 11〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 11未学習 | 0.108251 | 113（88.28%） | 78.09% | 80.47% |
| layer 11蒸留済み | 0.031112 | 119（92.97%） | 89.30% | 87.47% |
| layer 3＋7蒸留済み | 0.042877 | 123（96.09%） | 86.18% | 84.50% |
| layer 3＋7＋11蒸留済み | 0.079080 | 118（92.19%） | 82.20% | 82.01% |

layer 11単独では4例すべてのKLが改善し、平均で約71.26%低下した。
ただしsource行6338ではKLが低下してもtop-1一致数は30→29となった。
分布全体の差と最上位候補の一致は別の指標である。

| source行 | layer 11未学習 | layer 11蒸留済み | layer 3＋7 | layer 3＋7＋11 |
|---|---:|---:|---:|---:|
| 83 | 0.008193 | 0.001950 | 0.004209 | 0.014044 |
| 171 | 0.280634 | 0.086284 | 0.080040 | 0.155988 |
| 1613 | 0.088810 | 0.015432 | 0.034640 | 0.047801 |
| 6338 | 0.055367 | 0.020784 | 0.052618 | 0.098486 |

一方、3層同時置換では2層に対して4例すべてでKLが増加し、routingの重なりも下がった。
単層の学習は効いているが、独立に学習した層を重ねた際の誤差は累積する。
layer 11は前段layer 3/7を置換した生徒入力では訓練していない。
なお、この比較には「前段2層は蒸留済み、layer 11だけ未学習」の条件は含めていないため、
3層構成におけるlayer 11の蒸留前後の改善率を測ったものではない。

## 3,929 token・2ターンの入力

| 置換条件 | 末尾32位置のlogit KL | top-1一致 / 32 | layer 11のtop-8重なり | layer 11〜39のtop-8重なり |
|---|---:|---:|---:|---:|
| layer 11未学習 | 0.223220 | 29 | 69.75% | 76.99% |
| layer 11蒸留済み | 0.040733 | 32 | 85.43% | 86.41% |
| layer 3＋7蒸留済み | 0.046047 | 29 | 82.33% | 84.21% |
| layer 3＋7＋11蒸留済み | 0.081650 | 30 | 76.97% | 79.71% |

この1例でもlayer 11単独の蒸留はKLとroutingを改善する。
3層同時では2層に対してKLが増え、routingの重なりも下がるが、top-1一致数は29→30と増えた。
「全ての指標で悪化」とは扱わず、分布差・選択一致・実際の応答を分けて評価する。
全3,929 tokenを切り詰めずFP32で処理し、全条件のlogitが有限値であることを確認。
1例・末尾32位置の比較であり、長期対話・長期記憶・検索精度の検証ではない。

## 短い生成の結果

「内容・形式」は数字だけの計算回答、正しい順序のJSON配列、室内活動2項目、
次ターンでの屋外活動1項目という粗い判定。会話内容は目視確認する。
文法・流暢さ・長期安定性まで合格を示す指標ではない。

| 条件 | 内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 11未学習 | 4/4 | 4/4 | 270 | 103 |
| layer 11蒸留済み | 4/4 | 4/4 | 255 | 76 |
| layer 3＋7蒸留済み | 4/4 | 4/4 | 247 | 64 |
| layer 3＋7＋11蒸留済み | 4/4 | 4/4 | 257 | 86 |

全20応答・計445生成tokenで同語連打・出力上限到達はなかった。
ただしlayer 11単独の2ターン目には、不要な英単語の混入を観測した。

> 行ったことのない nearby 公園やカフェをぶらぶら散歩する

屋外活動1項目という要件は満たすが、日本語の自然さの問題として別途記録する。
この1例で一般的な劣化率は推定できない。3層同時の2ターン目は次の応答だった。

> 公園や近所の散歩がおすすめです。歩くだけで気分が変わり、自然の光や風でリフレッシュできます。

元モデルと前回の2層構成の計8応答は、入力/出力token IDsまで前回と完全一致した。
3層同時の生成は計86 tokenに限られ、長期反復耐性は未検証。
未学習条件でも課題を通過するため、この成功率だけでは蒸留効果を識別できない。
判定と英語混入例は `manual-review.json`、全文とtoken IDsは `generations.json` に保存。

## 完了・解釈

評価はexit code 0、5入力・20応答で正常終了。最初の層ロード記録から約1,327秒（約22分）、
peak allocated VRAM **17.40 GiB**。GPU 1台で実施し、終了後に解放した。
CPU expert転送とGDN参照実装を使うため、最適化済みの推論速度評価とは扱わない。

`analysis-summary.json` に短い/長い入力を分けた集計、来歴hash、前回との再現性を保存。
集計スクリプト `summarize.py` も成果物ディレクトリに保存した。
未置換の前段層（layer 11単独では0〜10、複数層では0〜2）のrouter入力・選択は教師と完全一致。
前回の2層構成のKL/top-1は全5入力で同じ値を再現し、評価中のソースhashも一致した。

layer 11単独の学習は局所MSE・今回のlogit KL・routingを改善した。
一方、3層同時置換では2層時より全5入力のKLが増え、routingの差も広がった。
短い入力のtop-1一致率は下がるが、長めの1例では増えるため、全指標の一律悪化ではない。
短い指示応答は成立するものの、英語混入などの表現面の差もあり、品質保持を保証できない。

今後の候補は、前段の生徒状態を考慮した再蒸留や、組み合わせたモデルの最終logit KLによる
調整と評価例の拡充。今回これらの訓練は行っていない。
全10 QSAの変換・長期対話・長期記憶の性能は引き続き未検証。
