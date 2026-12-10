# 第6 QSA（layer 23）の蒸留検証（2026-12-10）

**完了**: 単層では相対MSEが69.43%低下、短文4例の平均logit KLが82.79%低下。
6層構成では5層よりKLが増加する一方、今回の短い4応答は成立し、英語混入・同語連打は見られなかった。

## 訓練完了

`distill-qsa23-10k-20261209` は1 epoch・9,498 step・16,257,964学習tokens、
`reason=num_epochs`で正常終了。全stepの連続性、損失・勾配の有限値を確認し、
保持checkpoint 9400/9498のSHA-256を再照合した。最終state SHA-256:
`441cedca6417665d2d715adf58fc299be05bfc80d9f16b5bff74fcdcc061056f`。
データmanifestは `127789733da7191457be44bdc5ace9084b0f4eebcb25fc94d96f250d86f99a4b` と一致。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level bias、固定教師入力での単層蒸留。
19回のvalidationはstep 500の相対MSE 0.705722から最終0.445565へ単調減少した。
最終MSEは0.02105057、訓練時のピークallocated VRAMは2.744 GiB。

## 全モデルの比較条件

固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、
GPU 0×1、CPU保持のexpert重みと6 GiB GPU cache。実際の生徒routingを使用する。
前段5層はそれぞれの単層蒸留checkpointで、32 step共同補正実験とは別条件。
比較対象は[第5 QSAの検証](stage5-validation-20261209.md)の5層構成。

| mode | layer 3/7/11/15/19 | layer 23 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

残り4 QSA、30 GDN、FFN/router、PLE、4残差streamを保持する。
残るQSA cacheは系列長に比例するため、この構成を無制限contextモデルとは扱わない。
短文4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。入力は切り詰めない。

KLはKL(教師||生徒)、温度1、各入力の末尾32位置の平均。top-1一致も同じ位置。
router重なりはtop-8集合の共通数/8。後段平均はlayer 23〜39の17層を等しく、
入力間はtoken数で重み付けする。
生成はgreedy、reasoning effort off、1応答96 tokenまで。各ターンは公式templateで
履歴を再prefillし、算術・JSON・屋内活動2項目→屋外活動1項目の計4応答を各条件で比較する。
永続状態による長期対話試験ではない。

## 実行・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa23-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa23-grouped-10k-4096-20261209/layer-0023 \
  --output /mnt/raid0/qwen4-logkv/logs/stage6-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

実行先: `/mnt/raid0/qwen4-logkv/logs/stage6-validation-20261210-a/`。
同階層の `.training-audit.json` に6 runの完了状態・保持checkpoint・validation履歴を保存。
評価ディレクトリ内にコード来歴、入力tokens、各層routing、生成全文・停止理由を保存する。
本体の実装変更はなく、CPU回帰suiteは再実行していない。

## 局所Attentionの再評価

validation 502会話のBF16教師特徴をFP32に変換して、未学習・蒸留済みのlayer 23を比較した。
各ファイルのhashを照合し、二乗誤差・教師出力の二乗和を全要素で集約した。

| layer 23単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.06885062 | 1.45732170 |
| 蒸留済みLogKV | 0.02105057 | 0.44556544 |

相対MSEは約69.43%低下。蒸留済みの値は訓練ログの最終validationと完全一致した。

## 短文4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 |
|---|---:|---:|
| layer 23未学習 | 0.160329 | 118 |
| layer 23蒸留済み | 0.027589 | 120 |
| 既存5層 | 0.274099 | 109 |
| 6層同時 | 0.335424 | 107 |

| source行 | layer 23未学習 | layer 23蒸留済み | 既存5層 | 6層同時 |
|---|---:|---:|---:|---:|
| 83 | 0.173145 | 0.008015 | 0.036896 | 0.147232 |
| 171 | 0.114150 | 0.036056 | 0.397270 | 0.441872 |
| 1613 | 0.099599 | 0.022961 | 0.274819 | 0.386417 |
| 6338 | 0.254423 | 0.043323 | 0.387412 | 0.366175 |

単層蒸留では全4入力でKLが低下し、平均は約82.79%低下。
top-1合計は118→120。ただし行171ではKL低下と同時にtop-1が29→28で、指標は必ずしも同方向に変化しない。
6層同時は5層に対して平均KLが約22.37%増加し、top-1は109→107。
4入力中3件でKLが増加、行6338の1件は低下した。

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 23 top-8重なり | layer 23〜39 top-8重なり |
|---|---:|---:|---:|---:|
| layer 23未学習 | 0.085680 | 29 | 73.57% | 81.98% |
| layer 23蒸留済み | 0.030569 | 29 | 86.39% | 88.68% |
| 既存5層 | 0.292598 | 25 | 66.41% | 73.63% |
| 6層同時 | 0.340333 | 24 | 63.88% | 71.07% |

単層のKLは約64.32%低下し、top-1一致は29/32で同じ。
6層構成は5層に対してKLが約16.31%増加し、top-1は25→24。
1例の固定入力・末尾32位置の評価であり、長期生成品質を表す値ではない。

短文4例のrouting集約も以下のとおり。単層蒸留では重なりが増える一方、
5層から6層への追加では低下した。

| 置換条件 | layer 23 top-8重なり | layer 23〜39 top-8重なり |
|---|---:|---:|
| layer 23未学習 | 80.20% | 84.92% |
| layer 23蒸留済み | 88.78% | 90.43% |
| 既存5層 | 71.96% | 78.01% |
| 6層同時 | 70.34% | 76.23% |

「前段5層は蒸留済みで、layer 23だけ未学習」の対照は含まない。
5層→6層の差は層を追加した効果であり、6層構成におけるlayer 23蒸留前後の差ではない。

## 生成結果

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 23未学習 | 4/4 | 4/4 | 249 | 68 |
| layer 23蒸留済み | 4/4 | 4/4 | 274 | 111 |
| 既存5層 | 4/4 | 4/4 | 284 | 120 |
| 6層同時 | 4/4 | 4/4 | 253 | 79 |

全20応答・494生成tokenはEOSで終了し、同語連打・token上限到達はなかった。
算術・JSON・屋内2項目・屋外1項目という簡単な基準は全条件で満たした。
未学習でも満たす課題なので、この成功率だけを蒸留による品質保持の証拠にはしない。

今回の6層構成の屋内活動は以下の2項目で、英語混入は見られなかった。

> 好きな音楽を流しながら、いつもと違う場所（窓際や床など）でくつろぐ
>
> 温かい飲み物を作り、お気に入りの映画や本をゆっくり楽しむ

次のターンも「晴れた日の公園で、散歩がてら木々や空をぼーっと眺める」と、屋外の活動へ切り替わった。
蒸留済み単層も今回の4応答では目立つ言語混在はなかった。
既存5層は前回の`while`・`flower`混入を含む応答を再現した。
未学習単層の「好きなところに体を任せて」という不自然さも記録した。
6層の今回の短い応答に混入がないことから、一般に言語混在が解消したとは判断しない。

全文・token IDs・時間は`generations.json`、assistantによる内容確認は`manual-review.json`に保存。
出力品質は記録し、ユーザーの方針どおり追加の補正訓練や言語混在対策は実施しない。

## 完了・再現性・解釈

exit code 0、5入力・20応答の検証が完了。
最初の層ロード記録から1,488.62秒（約24分49秒）、最大allocated VRAMは17.703 GiB。
終了後はGPUのモデル占有が解消された。集計コードと結果は`summarize.py` / `analysis-summary.json`。

- 既存5層構成の全5入力のKL/top-1は第5 QSA検証と完全一致。
- 元モデルと既存5層の計8応答は、前回のinput/output token IDsまで完全一致。
- 未置換の前段は単層条件でlayer 0〜22、複数層条件で0〜2のrouter入力・選択が教師と完全一致。
- 評価で記録した実行コードのhashは終了後も一致。

**layer 23単独では局所MSE、全5入力のlogit KL、routingの重なりに蒸留の効果を確認した。**
6層構成は5層に対して短文平均KLが22.37%、3,929 token入力が16.31%増加し、
固定教師入力で独立に蒸留した層を組み合わせた際の誤差は残る。
短い生成は成立したが、長期対話・長期記憶・全10 QSA置換の品質は未検証。

新しい特徴抽出や訓練は起動していない。残るQSAは27/31/35/39で、
次のlayer 27の抽出には保存済み`qsa23-grouped-10k-4096-20261209/boundaries/after-0023`を利用できる。
