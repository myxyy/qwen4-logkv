# 第9 QSA（layer 35）の蒸留検証（2026-12-10）

**完了**: layer 35単独では相対MSEが74.72%、短文平均KLが69.33%、
3,929 token入力のKLが78.17%低下した。9層構成は8層より短文平均KLが22.55%、
長めの入力で41.39%増加。9層の短い4応答は内容・形式の条件を満たし、
英語混入・同語連打はなかった。組み合わせ時の誤差と長期品質は引き続き課題である。

## 訓練完了

`distill-qsa35-10k-20261210` は1 epoch・9,498 step・16,257,964学習tokens、
`reason=num_epochs`で正常終了。全stepの連続性、損失・勾配の有限値を確認し、
保持checkpoint 9400/9498のSHA-256を再照合した。最終state SHA-256:
`6b72117ea6f4d613d2cf53e489852f5fd1830b229ba61230f248fdd4949f1d0a`。
データmanifest SHA-256: `f0581ac70c46eddad65fa6713184f3cc85c23140c42cf170e1f3dd1cac061c6a`。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level bias、固定教師入力での単層蒸留。
19回のvalidationはstep 500の相対MSE 0.756952から最終0.585867へ単調減少。
最終MSEは0.01933805、訓練時のピークallocated VRAMは2.744 GiB。

## 全モデルの比較条件

固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、
GPU 0×1、CPU保持のexpert重みと6 GiB GPU cache。実際の生徒routingを使用する。
前段8層はそれぞれの単層蒸留checkpoint。32 step共同補正実験の重みは使用しない。
比較対象は[第8 QSAの検証](stage8-validation-20261210.md)の8層構成。

| mode | layer 3/7/11/15/19/23/27/31 | layer 35 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り1 QSA（layer 39）、30 GDN、FFN/router、PLE、4残差streamを保持する。
未置換QSA cacheは系列長に比例するため、全体を無制限contextモデルとは扱わない。
短文4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。入力は切り詰めない。

KLはKL(教師||生徒)、温度1、各入力の末尾32位置の平均。top-1一致も同じ位置。
router重なりはtop-8集合の共通数/8。後段平均はlayer 35〜39の5層を等しく、
入力間はtoken数で重み付けする。
生成はgreedy、reasoning effort off、1応答96 tokenまで。各ターンは公式templateで
履歴を再prefillし、算術・JSON・屋内活動2項目→屋外活動1項目の計4応答を各条件で比較する。
永続状態による長期対話試験ではない。

「前段8層は蒸留済みで、layer 35だけ未学習」の対照は含まない。
8層→9層の差は層を追加した効果であり、9層構成におけるlayer 35蒸留前後の差ではない。

## 実行・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa35-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa23-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa27-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa31-10k-20261210/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa35-grouped-10k-4096-20261210/layer-0035 \
  --output /mnt/raid0/qwen4-logkv/logs/stage9-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

実行先: `/mnt/raid0/qwen4-logkv/logs/stage9-validation-20261210-a/`。
同階層の`.training-audit.json`に9 runの完了状態・保持checkpoint・validation履歴を保存。
評価ディレクトリ内にコード来歴、入力tokens、各層routing、生成全文・停止理由を保存する。
本体の実装変更はなく、CPU回帰suiteは再実行していない。

## 局所Attentionの再評価

validation 502会話のBF16教師特徴をFP32に変換し、未学習・蒸留済みのlayer 35を比較。
各ファイルのhashを照合し、二乗誤差・教師出力の二乗和を全要素で集約した。

| layer 35単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.07649908 | 2.31762229 |
| 蒸留済みLogKV | 0.01933805 | 0.58586712 |

相対MSEは約74.72%低下。蒸留後の値は訓練ログの最終validationと完全一致した。

## 短文4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 |
|---|---:|---:|
| layer 35未学習 | 0.055576 | 121 |
| layer 35蒸留済み | 0.017047 | 122 |
| 既存8層 | 0.541944 | 101 |
| 9層同時 | 0.664167 | 98 |

| source行 | layer 35未学習 | layer 35蒸留済み | 既存8層 | 9層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.006916 | 0.000324 | 0.349204 | 0.510213 |
| 171 | 0.033557 | 0.013434 | 0.463534 | 0.461386 |
| 1613 | 0.071776 | 0.030690 | 0.588087 | 0.793320 |
| 6338 | 0.110055 | 0.023739 | 0.766952 | 0.891749 |

単層蒸留で平均KLは約69.33%低下し、全4入力でKLが改善した。
top-1合計は121→122だが、行1613は30→29、行6338は28→30である。
9層構成は8層より平均KLが約22.55%増加した。行171だけわずかに低下し、他の3件は増加。
top-1合計は101→98（行83: 28→26、行6338: 25→24）。

| 短文のrouting集約 | layer 35 top-8重なり | layer 35〜39 top-8重なり |
|---|---:|---:|
| layer 35未学習 | 89.75% | 91.18% |
| layer 35蒸留済み | 94.40% | 94.59% |
| 既存8層 | 74.53% | 77.72% |
| 9層同時 | 74.20% | 77.17% |

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 35 top-8重なり | layer 35〜39 top-8重なり |
|---|---:|---:|---:|---:|
| layer 35未学習 | 0.127479 | 28 | 87.09% | 89.21% |
| layer 35蒸留済み | 0.027826 | 31 | 93.27% | 93.71% |
| 既存8層 | 0.352722 | 24 | 68.99% | 72.49% |
| 9層同時 | 0.498725 | 22 | 68.32% | 71.95% |

単層のKLは約78.17%低下し、top-1一致は28→31。
9層構成は8層よりKLが約41.39%増加し、top-1は24→22。
1例の固定入力・末尾32位置の評価であり、長期生成品質を表す値ではない。

## 生成結果

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 35未学習 | 4/4 | 4/4 | 283 | 124 |
| layer 35蒸留済み | 4/4 | 4/4 | 285 | 126 |
| 既存8層 | 4/4 | 4/4 | 251 | 112 |
| 9層同時 | 4/4 | 4/4 | 253 | 77 |

全20応答・555生成tokenはEOSで終了し、英語混入・同語連打・token上限到達はなかった。
同一token IDの最大連続数も全条件で1。ただし、異なるtoken列による反復をこの値だけでは除外できない。
算術・JSON・屋内2項目・屋外1活動という粗い内容・形式の基準は全条件で満たした。
短さ・流暢さ・言語混在は別に評価する。未学習でも通過する課題なので、
この成功率だけを蒸留による品質保持の証拠にはしない。

9層構成の屋内活動は次の2項目（42生成tokens、EOS込み）。

> お気に入りの音楽を流しながら、いつもと違うお茶やコーヒーを淹れてゆっくり味わう
>
> 窓の外を眺めながら、今日あったことをノートやメモに書き出してみる

次のターンは屋外の散歩へ切り替わり、22生成tokens（EOS込み）の1文で終了した。

> 近所の公園を散歩しながら、日差しを浴びながら好きな音楽を聴くのがおすすめです。

「しながら」「浴びながら」と表現の重複はあるが、同語連打による崩壊ではない。
8層の回答は前回どおり、1活動に加えて利点3項目と締めの文を付けた60生成tokensであり、
今回の9層はこの1応答では「短く」の指定により沿っている。
元モデル・未学習単層・蒸留済み単層は、屋外回答に
「散歩がてらぶらぶら歩く」というやや冗長な表現があった。
今回の短い応答に混入・連打がないことから、長期対話でも安定すると判断しない。

全文・token IDs・時間は`generations.json`、assistantによる内容確認は`manual-review.json`に保存。
出力品質は記録し、ユーザーの方針どおり追加の補正訓練や言語混在対策は実施しない。

## 完了・再現性・解釈

exit code 0、5入力・20応答の検証が完了。
最初の層ロード記録から1,389.50秒（約23分10秒）、最大allocated VRAMは18.004 GiB。
終了後はGPUのモデル占有が解消された。集計コードと結果は`summarize.py` / `analysis-summary.json`。

- 既存8層構成の全5入力のKL/top-1は第8 QSA検証と完全一致。
- 元モデルと既存8層の計8応答は、前回のinput/output token IDsまで完全一致。
- 未置換の前段は単層条件でlayer 0〜34、複数層条件で0〜2のrouter入力・選択が教師と完全一致。
- 評価で記録した実行コードのhashは終了後も一致し、第8 QSA検証時の実装とも同一。

**layer 35単独では局所MSE、全5入力のlogit KL、集約したroutingの重なりが改善した。**
一方、9層構成では8層より短文平均KLが22.55%、3,929 token入力が41.39%増加し、
top-1一致も短文101→98、長めの1入力24→22へ低下した。
固定教師入力で独立に蒸留した層を組み合わせた際の誤差は残っている。
9層の短い生成は内容・形式の基準を満たしたが、長期対話・長期記憶・全10 QSA置換の品質は未検証。

新しい特徴抽出や訓練は起動していない。残るQSAはlayer 39のみ。
次の抽出には保存済み`qsa35-grouped-10k-4096-20261210/boundaries/after-0035`を利用し、
layer 36から再開できる。
