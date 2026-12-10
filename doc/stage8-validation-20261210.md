# 第8 QSA（layer 31）の蒸留検証（2026-12-10）

**完了**: layer 31単独では相対MSEが66.18%、短文平均KLが54.34%、
3,929 token入力のKLが59.51%低下した。8層構成は7層より短文平均KLが20.93%、
長めの入力で2.43%増加。8層の短い4応答に英語混入・同語連打はなかったが、
屋外活動の回答は「短く」という指定に対して冗長だった。

## 訓練完了

`distill-qsa31-10k-20261210` は1 epoch・9,498 step・16,257,964学習tokens、
`reason=num_epochs`で正常終了。全stepの連続性、損失・勾配の有限値を確認し、
保持checkpoint 9400/9498のSHA-256を再照合した。最終state SHA-256:
`0a63b7149141122441367cb2e5e2cc993725d8546633874f2165b57af075ac6d`。
データmanifest SHA-256: `f7f7a510d083424e12784817778c54c29db9813841927ec3d6ed4af445be0be2`。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level bias、固定教師入力での単層蒸留。
19回のvalidationはstep 500の相対MSE 0.745855から最終0.497204へ単調減少。
最終MSEは0.01729072、訓練時のピークallocated VRAMは2.744 GiB。

## 全モデルの比較条件

固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、
GPU 0×1、CPU保持のexpert重みと6 GiB GPU cache。実際の生徒routingを使用する。
前段7層はそれぞれの単層蒸留checkpoint。32 step共同補正実験の重みは使用しない。
比較対象は[第7 QSAの検証](stage7-validation-20261210.md)の7層構成。

| mode | layer 3/7/11/15/19/23/27 | layer 31 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り2 QSA、30 GDN、FFN/router、PLE、4残差streamを保持する。
未置換QSA cacheは系列長に比例するため、全体を無制限contextモデルとは扱わない。
短文4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。入力は切り詰めない。

KLはKL(教師||生徒)、温度1、各入力の末尾32位置の平均。top-1一致も同じ位置。
router重なりはtop-8集合の共通数/8。後段平均はlayer 31〜39の9層を等しく、
入力間はtoken数で重み付けする。
生成はgreedy、reasoning effort off、1応答96 tokenまで。各ターンは公式templateで
履歴を再prefillし、算術・JSON・屋内活動2項目→屋外活動1項目の計4応答を各条件で比較する。
永続状態による長期対話試験ではない。

「前段7層は蒸留済みで、layer 31だけ未学習」の対照は含まない。
7層→8層の差は層を追加した効果であり、8層構成におけるlayer 31蒸留前後の差ではない。

## 実行・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa31-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa23-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa27-10k-20261210/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa31-grouped-10k-4096-20261210/layer-0031 \
  --output /mnt/raid0/qwen4-logkv/logs/stage8-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

実行先: `/mnt/raid0/qwen4-logkv/logs/stage8-validation-20261210-a/`。
同階層の`.training-audit.json`に8 runの完了状態・保持checkpoint・validation履歴を保存。
評価ディレクトリ内にコード来歴、入力tokens、各層routing、生成全文・停止理由を保存する。
本体の実装変更はなく、CPU回帰suiteは再実行していない。

## 局所Attentionの再評価

validation 502会話のBF16教師特徴をFP32に変換し、未学習・蒸留済みのlayer 31を比較。
各ファイルのhashを照合し、二乗誤差・教師出力の二乗和を全要素で集約した。

| layer 31単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.05112630 | 1.47016339 |
| 蒸留済みLogKV | 0.01729072 | 0.49720357 |

相対MSEは約66.18%低下。蒸留後の値は訓練ログの最終validationと完全一致した。

## 短文4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 |
|---|---:|---:|
| layer 31未学習 | 0.031468 | 121 |
| layer 31蒸留済み | 0.014369 | 122 |
| 既存7層 | 0.448139 | 101 |
| 8層同時 | 0.541944 | 101 |

| source行 | layer 31未学習 | layer 31蒸留済み | 既存7層 | 8層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.002307 | 0.001652 | 0.290942 | 0.349204 |
| 171 | 0.042258 | 0.017306 | 0.436945 | 0.463534 |
| 1613 | 0.057807 | 0.013198 | 0.475175 | 0.588087 |
| 6338 | 0.023498 | 0.025322 | 0.589494 | 0.766952 |

単層蒸留で平均KLは約54.34%低下し、top-1は121→122。
KLは4件中3件で低下し、行6338では増加した。
8層構成は7層に対して全4件でKLが増え、平均は約20.93%増加した。
top-1合計は101/128で同じだが、行83は27→28、行1613は25→24。

| 短文のrouting集約 | layer 31 top-8重なり | layer 31〜39 top-8重なり |
|---|---:|---:|
| layer 31未学習 | 81.49% | 87.25% |
| layer 31蒸留済み | 88.16% | 90.99% |
| 既存7層 | 69.87% | 76.25% |
| 8層同時 | 68.72% | 74.85% |

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 31 top-8重なり | layer 31〜39 top-8重なり |
|---|---:|---:|---:|---:|
| layer 31未学習 | 0.042667 | 31 | 78.68% | 85.52% |
| layer 31蒸留済み | 0.017277 | 31 | 87.41% | 90.32% |
| 既存7層 | 0.344368 | 23 | 66.85% | 71.14% |
| 8層同時 | 0.352722 | 24 | 65.26% | 69.71% |

単層のKLは約59.51%低下し、top-1一致は31/32で同じ。
8層構成は7層に対してKLが約2.43%増加する一方、top-1は23→24。
1例の固定入力・末尾32位置の評価であり、長期生成品質を表す値ではない。

## 生成結果

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 31未学習 | 4/4 | 4/4 | 280 | 121 |
| layer 31蒸留済み | 4/4 | 4/4 | 269 | 98 |
| 既存7層 | 4/4 | 4/4 | 274 | 95 |
| 8層同時 | 4/4 | 4/4 | 251 | 112 |

全20応答・542生成tokenはEOSで終了し、同語連打・token上限到達はなかった。
同一token IDの最大連続数も全条件で1。ただし、異なるtoken列による反復をこの値だけでは除外できない。
算術・JSON・屋内2項目・屋外1活動という粗い内容・形式の基準は全条件で満たした。
短さ・流暢さ・言語混在は別に評価する。未学習でも通過する課題なので、
この成功率だけを蒸留による品質保持の証拠にはしない。

8層構成の屋内活動は次の2項目で、英語混入はなかった。

> お気に入りの音楽を流しながら、いつもと違うホットドリンクを淹れてゆっくり過ごす
>
> 窓の外を眺めながら、普段読まないジャンルの本や雑誌を手に取る

次のターンも近所の公園を散歩する提案へ切り替わり、活動数は1つだった。
ただし「日光を浴びてリフレッシュできる」「歩くことで気分転換になる」
「何も特別な支度をしなくても楽しめる」の3項目と締めの文を付け足した。
60生成tokens（EOS込み）となり、「1つだけ、短く」という依頼に対しては冗長だった。

蒸留済み単層の今回の4応答にも目立つ英語混入はなく、屋外活動は簡潔な1項目だった。
未学習単層の屋外回答には`sunlight`が混入。
既存7層は前回の`while`混入を含む屋内回答を再現した。
元モデル・未学習単層には「散歩がてらぶらぶら歩く」というやや冗長な表現もあった。
8層の今回の短い応答に混入がないことから、一般に言語混在が解消したとは判断しない。

全文・token IDs・時間は`generations.json`、assistantによる内容確認は`manual-review.json`に保存。
出力品質は記録し、ユーザーの方針どおり追加の補正訓練や言語混在対策は実施しない。

## 完了・再現性・解釈

exit code 0、5入力・20応答の検証が完了。
最初の層ロード記録から1,409.83秒（約23分30秒）、最大allocated VRAMは17.904 GiB。
終了後はGPUのモデル占有が解消された。集計コードと結果は`summarize.py` / `analysis-summary.json`。

- 既存7層構成の全5入力のKL/top-1は第7 QSA検証と完全一致。
- 元モデルと既存7層の計8応答は、前回のinput/output token IDsまで完全一致。
- 未置換の前段は単層条件でlayer 0〜30、複数層条件で0〜2のrouter入力・選択が教師と完全一致。
- 評価で記録した実行コードのhashは終了後も一致し、第7 QSA検証時の実装とも同一。

**layer 31単独では局所MSE、平均logit KL、集約したroutingの重なりが改善した。**
ただし固定5入力のうち行6338のKLは増加し、全入力での改善ではない。
8層構成では7層より短文平均KLが20.93%、3,929 token入力が2.43%増加した。
top-1は短文合計で同じ、長めの1入力で1つ改善しており、KLと区別して解釈する。
固定教師入力で独立に蒸留した層を組み合わせた際の誤差は残っている。
8層の短い生成に同語連打・英語混入はなかったが、回答の冗長さを観測。
長期対話・長期記憶・全10 QSA置換の品質は未検証。

新しい特徴抽出や訓練は起動していない。残るQSAは35/39で、次のlayer 35の抽出には
保存済み`qsa31-grouped-10k-4096-20261210/boundaries/after-0031`を利用し、layer 32から再開できる。
