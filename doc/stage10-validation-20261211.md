# 最後のQSA（layer 39）と全10 QSAの蒸留検証（2026-12-11）

**完了**: 全10 QSAの単層蒸留と、全層を組み合わせた短い全モデル比較が完了。
layer 39単独では相対MSEが70.90%、短文平均KLが76.74%、3,929 token入力のKLが92.32%低下。
一方、9層→全10層では短文平均KLが91.23%、長めの入力のKLが18.86%増加した。
全10層の生成に長い同語連打はないが、算術誤答・色の順序違反・英語混入があり、
粗い内容・形式の基準は2/4。局所蒸留の改善と、組み合わせ後の品質低下を区別する。

## 訓練完了

`distill-qsa39-10k-20261211` は1 epoch・9,498 step・16,257,964学習tokens、
`reason=num_epochs`で正常終了。全stepの連続性、損失・勾配の有限値を確認し、
保持checkpoint 9400/9498のSHA-256を再照合した。最終state SHA-256:
`ad0339b0b7010c5c8c7ffb1315ad4d2552d61591fe7a23c8e79de26b9ded0274`。
データmanifest SHA-256: `e0dbb97bda74f5063a7e567cccf997d69be5c3fc17e51a92ad873ac8f6adf89a`。

FP32、学習率1e-5、relative MSE、chunk=4、fixed level bias、固定教師入力での単層蒸留。
19回のvalidationはstep 500の相対MSE 0.264943から最終0.204779へ単調減少。
最終MSEは0.01481025、訓練時のピークallocated VRAMは2.744 GiB。

## 全モデルの比較条件

固定revision `849378c8db0d4537b7c6731738147378729d8920`、FP32、TF32無効、
GPU 0×1、CPU保持のexpert重みと6 GiB GPU cache。実際の生徒routingを使用する。
前段9層はそれぞれの単層蒸留checkpoint。32 step共同補正実験の重みは使用しない。
比較対象は[第9 QSAの検証](stage9-validation-20261210.md)の9層構成。

| mode | layer 3/7/11/15/19/23/27/31/35 | layer 39 |
|---|---|---|
| base | 元QSA | 元QSA |
| untrained | 元QSA | 未学習LogKV |
| distilled | 元QSA | 蒸留済みLogKV |
| previous | 蒸留済みLogKV | 元QSA |
| combined | 蒸留済みLogKV | 蒸留済みLogKV |

combinedでは全10 QSAがLogKVとなる。30 GDN、FFN/router、PLE、4残差streamを保持する。
未置換QSAが残るprevious等の条件と、全QSAを置換したcombinedを区別する。
短文4入力はsource行83/171/1613/6338、計1,669 tokens。
長めの1入力はsource行184、3,929 tokens・2ターン。入力は切り詰めない。

KLはKL(教師||生徒)、温度1、各入力の末尾32位置の平均。top-1一致も同じ位置。
router重なりはtop-8集合の共通数/8。入力間はtoken数で重み付けする。
layer 39が最終層のため、従来の「対象層以降の平均」はlayer 39単体の値と同じである。
生成はgreedy、reasoning effort off、1応答96 tokenまで。各ターンは公式templateで
履歴を再prefillし、算術・JSON・屋内活動2項目→屋外活動1項目の計4応答を各条件で比較する。
永続状態による長期対話試験ではない。

「前段9層は蒸留済みで、layer 39だけ未学習」の対照は含まない。
9層→10層の差は層を追加した効果であり、10層構成におけるlayer 39蒸留前後の差ではない。

## 実行・保存先

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa39-10k-20261211/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa7-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa11-10k-20261208/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa15-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa19-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa23-10k-20261209/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa27-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa31-10k-20261210/step-000009498 \
  --previous-checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa35-10k-20261210/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa39-grouped-10k-4096-20261210/layer-0039 \
  --output /mnt/raid0/qwen4-logkv/logs/stage10-validation-NEW_NAME \
  --local-validation --long-prefix-examples 1
```

実行先: `/mnt/raid0/qwen4-logkv/logs/stage10-validation-20261211-a/`。
同階層の`.training-audit.json`に10 runの完了状態・保持checkpoint・validation履歴を保存。
評価ディレクトリ内にコード来歴、入力tokens、各層routing、生成全文・停止理由を保存する。
本体の実装変更はなく、CPU回帰suiteは再実行していない。

## 局所Attentionの再評価

validation 502会話のBF16教師特徴をFP32に変換し、未学習・蒸留済みのlayer 39を比較。
各ファイルのhashを照合し、二乗誤差・教師出力の二乗和を全要素で集約した。

| layer 39単独・教師入力 | MSE | 相対MSE |
|---|---:|---:|
| 未学習LogKV | 0.05090156 | 0.70380876 |
| 蒸留済みLogKV | 0.01481025 | 0.20477927 |

相対MSEは約70.90%低下。蒸留後の値は訓練ログの最終validationと完全一致した。

## 短文4入力

| 置換条件 | 平均logit KL | top-1一致 / 128 | layer 39 top-8重なり |
|---|---:|---:|---:|
| layer 39未学習 | 0.362914 | 112 | 89.78% |
| layer 39蒸留済み | 0.084410 | 122 | 95.03% |
| 既存9層 | 0.664167 | 98 | 82.47% |
| 全10層 | 1.270105 | 83 | 81.56% |

| source行 | layer 39未学習 | layer 39蒸留済み | 既存9層 | 全10層 |
|---|---:|---:|---:|---:|
| 83 | 0.808748 | 0.247708 | 0.510213 | 2.301889 |
| 171 | 0.171332 | 0.006265 | 0.461386 | 0.464037 |
| 1613 | 0.192812 | 0.037963 | 0.793320 | 1.171196 |
| 6338 | 0.278765 | 0.045704 | 0.891749 | 1.143299 |

単層蒸留で平均KLは約76.74%低下し、全4入力でKLとtop-1一致が改善した。
全10層構成は9層より全4件でKLが増加し、平均は約91.23%増加した。
特に行83の変化が大きく、KLは0.510213→2.301889、top-1は26/32→14/32。
行171のtop-1は24/32で同じ、行1613は24→22、行6338は24→23となった。

## 3,929 token・2ターン入力

| 置換条件 | logit KL | top-1一致 / 32 | layer 39 top-8重なり |
|---|---:|---:|---:|
| layer 39未学習 | 0.224253 | 29 | 87.67% |
| layer 39蒸留済み | 0.017233 | 32 | 94.45% |
| 既存9層 | 0.498725 | 22 | 77.49% |
| 全10層 | 0.592767 | 23 | 77.09% |

単層のKLは約92.32%低下し、top-1一致は29→32。
全10層構成は9層よりKLが約18.86%増加する一方、top-1は22→23となった。
1例の固定入力・末尾32位置の評価であり、長期生成品質を表す値ではない。

## 生成結果

| 条件 | 粗い内容・形式 | EOS終了 | 再prefill込み入力tokens | 生成tokens（EOS込み） |
|---|---:|---:|---:|---:|
| 元モデル | 4/4 | 4/4 | 278 | 116 |
| layer 39未学習 | 4/4 | 4/4 | 276 | 112 |
| layer 39蒸留済み | 4/4 | 4/4 | 278 | 116 |
| 既存9層 | 4/4 | 4/4 | 253 | 77 |
| 全10層 | 2/4 | 4/4 | 269 | 96 |

全20応答・517生成tokenはEOSで終了し、長い同語連打・token上限到達はなかった。
同一token IDの最大連続数も全条件で1。ただし、異なるtoken列による反復をこの値だけでは除外できない。
内容・形式は算術、色の順序を含むJSON、屋内2項目、話題変更後の屋外1活動を確認する。
短さ・流暢さ・言語混在は別に評価する。

layer 39単独の蒸留済みモデルは、4応答のinput/output token IDsまで元モデルと完全一致した。
ただし未学習単層でも通過する短い課題なので、一般的な品質保持を示す結果ではない。
元モデル・蒸留済み単層には「散歩がてらぶらぶら歩く」というやや冗長な表現がある。
未学習単層は屋内・屋外の回答に短い締めの文を付けたが、内容・形式を満たした。
既存9層は前回の4応答を再現し、英語混入・長い同語連打はなかった。

全10層構成では次の失敗を観測した。

- 算術 `17 + 28` に対し、正解の `45` ではなく `42` と回答。
- 赤・青・緑をこの順で求めたのに、`["赤", "緑", "青"]` と回答。
  JSONとしては有効だが、指定した順序に従っていない。
- 屋内活動の最初の項目に英語の `while` が混入。

屋内活動は2項目（58生成tokens、EOS込み）で、最初の項目は次のようになった。

> お気に入りの音楽や映画 while 紅茶を淹れる — 日常と少し違う時間を作ると気分転換になります。

次のターンは屋外の散歩へ切り替わり、25生成tokens（EOS込み）で終了した。

> 近所の公園を散歩して、日差しを浴びながら散歩するのがおすすめです。気分がリフレッシュされますよ。

「散歩して」「散歩する」と同じ内容を重ねる冗長さはあるが、長い同語連打には陥っていない。
今回の短い応答で連打がないことから、長期対話の安定性を判断しない。

全文・token IDs・時間は`generations.json`、assistantによる内容確認は`manual-review.json`に保存。

## 完了・再現性・解釈

exit code 0、5入力・20応答の検証が完了。
最初の層ロード記録から1,340.01秒（約22分20秒）、最大allocated VRAMは18.108 GiB。
終了後はGPUのモデル占有が解消された。集計コードと結果は`summarize.py` / `analysis-summary.json`。

- 既存9層構成の全5入力のKL/top-1は第9 QSA検証と完全一致。
- 元モデルと既存9層の計8応答は、前回のinput/output token IDsまで完全一致。
- 未置換の前段は単層条件でlayer 0〜38、複数層条件で0〜2のrouter入力・選択が教師と完全一致。
- 評価で記録した実行コードのhashは終了後も一致し、第9 QSA検証時の実装とも同一。
- 最終層39と前段3/7/11/15/19/23/27/31/35のcheckpoint来歴を確認し、全10 QSA分を使用。

**layer 39単独では局所MSE、全5入力のlogit KLとtop-1一致、集約したroutingの重なりが改善した。**
一方、全10層構成では9層より全5入力のKLが増加した。短文平均は91.23%増加し、
top-1一致は98/128→83/128。3,929 token入力のKLは18.86%増加したが、top-1は22/32→23/32。
短い生成でも算術・順序指定の失敗と英語混入を観測した。

これで全10 QSA分の独立した蒸留checkpointが揃い、全層を置換した推論が実行できた。
固定教師入力に対する局所MSEの改善だけでは、組み合わせたモデルの出力品質は回復していない。
前段からの入力分布の変化や最終層の出力への感度を含め、実際の生徒状態での補正を検討する段階。
今回の比較だけでroutingのみを原因と断定はしない。
全10層での出力KL補正は候補だが、以前の5層・32 step試験では長めの入力の改善を確認できておらず、
改善を前提にはしない。長期対話・長期記憶・広範な課題での品質維持は未検証。

追加の特徴抽出・訓練は起動していない。既存の全層checkpointと検証成果物を保持する。
