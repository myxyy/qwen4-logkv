# 第7 QSA（layer 27）の蒸留検証（2026-12-10）

**完了**: layer 27単独では相対MSEが67.69%、短文平均KLが23.71%、
3,929 token入力のKLが75.00%低下した。7層構成は6層より短文平均KLが33.60%、
長めの入力で1.19%増加。短い会話は成立したが、7層の回答には`while`の混入があった。

## 訓練完了

`distill-qsa27-10k-20261210` は1 epoch・9,498 step・16,257,964学習tokens、
`reason=num_epochs`で正常終了。全stepの連続性、損失・勾配の有限値を確認し、
保持checkpoint 9400/9498のSHA-256を再照合した。最終state SHA-256:
`3fa9f2983f0212cfc0a79a5c8292d4a0d973e9cba82017a04d62ac712a0635c3`。
データmanifest SHA-256: `11e4880531d19b3f8ff6ce985277a908fcc9727834493a88f1a54d7dfc89b4fa`。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level bias、固定教師入力での単層蒸留。
19回のvalidationはstep 500の相対MSE 0.620270から最終0.416134へ単調減少。
最終MSEは0.00517488、訓練時のピークallocated VRAMは2.744 GiB。

## 全モデルの比較条件

固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、
GPU 0×1、CPU保持のexpert重みと6 GiB GPU cache。実際の生徒routingを使用する。
前段6層はそれぞれの単層蒸留checkpoint。32 step共同補正実験の重みは使用しない。
比較対象は[第6 QSAの検証](stage6-validation-20261210.md)の6層構成。

| mode | layer 3/7/11/15/19/23 | layer 27 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り3 QSA、30 GDN、FFN/router、PLE、4残差streamを保持する。
未置換QSA cacheは系列長に比例するため、全体を無制限contextモデルとは扱わない。
短文4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。入力は切り詰めない。

KLはKL(教師||生徒)、温度1、各入力の末尾32位置の平均。top-1一致も同じ位置。
router重なりはtop-8集合の共通数/8。後段平均はlayer 27〜39の13層を等しく、
入力間はtoken数で重み付けする。
生成はgreedy、reasoning effort off、1応答96 tokenまで。各ターンは公式templateで
履歴を再prefillし、算術・JSON・屋内活動2項目→屋外活動1項目の計4応答を各条件で比較する。
永続状態による長期対話試験ではない。

「前段6層は蒸留済みで、layer 27だけ未学習」の対照は含まない。
6層→7層の差は層を追加した効果であり、7層構成におけるlayer 27蒸留前後の差ではない。

## 実行・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa27-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa23-10k-20261209/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa27-grouped-10k-4096-20261210/layer-0027 \
  --output /mnt/raid0/qwen4-logkv/logs/stage7-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

実行先: `/mnt/raid0/qwen4-logkv/logs/stage7-validation-20261210-a/`。
同階層の`.training-audit.json`に7 runの完了状態・保持checkpoint・validation履歴を保存。
評価ディレクトリ内にコード来歴、入力tokens、各層routing、生成全文・停止理由を保存する。
本体の実装変更はなく、CPU回帰suiteは再実行していない。

## 局所Attentionの再評価

validation 502会話のBF16教師特徴をFP32に変換し、未学習・蒸留済みのlayer 27を比較。
各ファイルのhashを照合し、二乗誤差・教師出力の二乗和を全要素で集約した。

| layer 27単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.01601828 | 1.28809764 |
| 蒸留済みLogKV | 0.00517488 | 0.41613429 |

相対MSEは約67.69%低下。蒸留後の値は訓練ログの最終validationと完全一致した。

## 短文4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 |
|---|---:|---:|
| layer 27未学習 | 0.043489 | 123 |
| layer 27蒸留済み | 0.033180 | 123 |
| 既存6層 | 0.335424 | 107 |
| 7層同時 | 0.448139 | 101 |

| source行 | layer 27未学習 | layer 27蒸留済み | 既存6層 | 7層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.006793 | 0.006160 | 0.147232 | 0.290942 |
| 171 | 0.023759 | 0.012271 | 0.441872 | 0.436945 |
| 1613 | 0.056365 | 0.026582 | 0.386417 | 0.475175 |
| 6338 | 0.087036 | 0.087705 | 0.366175 | 0.589494 |

単層蒸留で平均KLは約23.71%低下、top-1合計は123/128で同じ。
KLは4件中3件で低下し、行6338ではわずかに増加した。
行171のtop-1は31→32、行1613は30→29で、入力による差がある。
7層構成は6層に対して平均KLが約33.60%増加、top-1は107→101。
4件中3件でKLが増加し、行171ではわずかに低下した。

| 短文のrouting集約 | layer 27 top-8重なり | layer 27〜39 top-8重なり |
|---|---:|---:|
| layer 27未学習 | 88.26% | 87.61% |
| layer 27蒸留済み | 92.26% | 91.00% |
| 既存6層 | 71.37% | 76.76% |
| 7層同時 | 70.63% | 75.18% |

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 27 top-8重なり | layer 27〜39 top-8重なり |
|---|---:|---:|---:|---:|
| layer 27未学習 | 0.078083 | 30 | 87.46% | 87.39% |
| layer 27蒸留済み | 0.019524 | 30 | 92.90% | 91.59% |
| 既存6層 | 0.340333 | 24 | 65.73% | 71.69% |
| 7層同時 | 0.344368 | 23 | 65.05% | 70.48% |

単層のKLは約75.00%低下し、top-1一致は30/32で同じ。
7層構成は6層に対してKLが約1.19%増加し、top-1は24→23。
1例の固定入力・末尾32位置の評価であり、長期生成品質を表す値ではない。

## 生成結果

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 27未学習 | 4/4 | 4/4 | 269 | 104 |
| layer 27蒸留済み | 4/4 | 4/4 | 267 | 96 |
| 既存6層 | 4/4 | 4/4 | 253 | 79 |
| 7層同時 | 4/4 | 4/4 | 274 | 95 |

全20応答・490生成tokenはEOSで終了し、同語連打・token上限到達はなかった。
同一token IDの最大連続数も全条件で1。ただし、異なるtoken列による反復をこの値だけでは除外できない。
算術・JSON・屋内2項目・屋外1項目という簡単な内容・形式の基準は全条件で満たした。
未学習でも満たす課題なので、この成功率だけを蒸留による品質保持の証拠にはしない。

7層構成の屋内活動の回答には、以下の英語混入があった。

> お気に入りの音楽や映画 while 紅茶を淹れる

2項目目は「窓を開けて部屋の空気を入れ替え、好きな香りのコーヒーや紅茶を淹れる」。
次のターンは「晴れた日に、近くの公園を散歩してみてください。歩くだけで気分がすっきりします。」
と、屋外の活動へ切り替えられた。
蒸留済み単層と既存6層の今回の4応答では、目立つ言語混在はなかった。
元モデル・未学習単層・蒸留済み単層には「散歩がてらぶらぶら歩く」というやや冗長な表現もあった。

全文・token IDs・時間は`generations.json`、assistantによる内容確認は`manual-review.json`に保存。
出力品質は記録し、ユーザーの方針どおり追加の補正訓練や言語混在対策は実施しない。

## 完了・再現性・解釈

exit code 0、5入力・20応答の検証が完了。
最初の層ロード記録から1,361.11秒（約22分41秒）、最大allocated VRAMは17.803 GiB。
終了後はGPUのモデル占有が解消された。集計コードと結果は`summarize.py` / `analysis-summary.json`。

- 既存6層構成の全5入力のKL/top-1は第6 QSA検証と完全一致。
- 元モデルと既存6層の計8応答は、前回のinput/output token IDsまで完全一致。
- 未置換の前段は単層条件でlayer 0〜26、複数層条件で0〜2のrouter入力・選択が教師と完全一致。
- 評価で記録した実行コードのhashは終了後も一致し、第6 QSA検証時の実装とも同一。

**layer 27単独では局所MSE、平均logit KL、集約したroutingの重なりが改善した。**
ただし固定5入力のうち行6338のKLはわずかに増加し、全入力での改善ではない。
7層構成では6層より短文平均KLが33.60%、3,929 token入力が1.19%増加した。
固定教師入力で独立に蒸留した層を組み合わせた際の誤差は残っている。
短い生成に同語連打はなかったが、英語混入を観測。長期対話・長期記憶・全10 QSA置換の品質は未検証。

新しい特徴抽出や訓練は起動していない。残るQSAは31/35/39で、次のlayer 31の抽出には
保存済み`qsa27-grouped-10k-4096-20261210/boundaries/after-0027`を利用し、layer 28から再開できる。
