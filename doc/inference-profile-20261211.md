# WebUI推論のボトルネック調査（2026-12-11）

現行FP32推論では、MoEのexpert重みをCPUからGPUへ取得する処理が最大の負担だった。
同期を入れた内訳計測で、型変換・転送・cache管理は入力処理の83.6%、生成処理の67.0%。
生成時のLogKVは3.3%、Gated DeltaNetは4.4%だった。

## 条件と測定方法

- 全10層補正B: `recovery-10qsa-all-64step-20261211-a/step-000000064`。
  WebUIと同じ単一モデルloader、公式tokenizer、FP32、TF32無効、CPU 4 threads。
- RTX 3090のGPU 0を1台使用。開始時は全GPUが空いていた。
  CPUはThreadripper 1950X。負荷中のGPU 0接続はPCIe 3.0 ×8。
- 短い入力54 tokens＋greedy生成16 tokens。EOSは16 tokens内に出ていない。
  4 GiB→12 GiB→4 GiBの順でexpert cache容量を変え、各2回、同じ入力/生成列を測定。
  各試行のexpert cacheは空にし、ライブラリ・kernelの初回準備は先に行った。
- 通常の時間計測ではcomponent traceと内部の追加同期を無効化し、
  expert参照/missの軽量カウンタのみ有効。各forwardの前後でCUDA同期する。
  CPUへの比較用logits取得はforward時間の外で行う。
- 内訳は別の入力処理1回＋最初の生成4 tokensで測定。
  ネストした処理の境界で同期し、子処理の時間を引いたexclusive wall timeを集計した。
  同期の費用が加わるため、通常の速度測定とは分けて扱う。
- さらに1生成tokenのCPU/CUDA traceを保存。profilerのネストした範囲の時間を
  足し合わせて使用率とはせず、実際のMemcpy/kernelイベントも確認した。
- 生成速度はモデルのforward部分のみ。WebUIのtoken表示とは異なり、
  終了境界の追加処理、文字列化、HTTP通信、画面更新を含めない。
  特に数tokensだけの応答では終了境界処理の固定費が相対的に大きくなる。

## expert cacheの比較

| GPU expert cache | 生成速度 | 54 token入力 | 生成中のcache miss率 | peak PyTorch allocated |
|---|---:|---:|---:|---:|
| 4 GiB（4試行） | 約1.26 tokens/s | 約13.8秒 | 49.94% | 12.69 GiB |
| 12 GiB（2試行） | 約1.89 tokens/s | 約14.1秒 | 28.14% | 20.69 GiB |

生成は約1.50倍。全試行の生成token列とlogitsは完全一致した。
peak欄はPyTorchの割当量で、CUDA context等を含む`nvidia-smi`全体量ではない。
12 GiB設定では24 GiBカードの余裕が小さくなるので、同じGPUで他のモデルを同時起動しない。
サーバの既定値は4 GiBのまま。手動で試すコマンドは以下。

```bash
just chat --expert-cache-gib 12
```

入力を295 tokens（128＋128＋39の3 chunk）にした場合は、4 GiBで40.89秒、12 GiBで41.18秒。
両条件とも10,465回のexpert参照が全てmissだった。
prefillは1つのchunkで使うexpertの種類が多く、全40層の処理中に古い重みが追い出される。
今回の範囲ではcacheを増やしても入力処理は改善しなかった。

## 時間の内訳

| 処理（重複を除いたwall time） | 54 token入力 | 生成4 tokens |
|---|---:|---:|
| expert重み取得・型変換・転送 | 83.6% | 67.0% |
| routed expertの計算・索引操作等 | 14.8% | 16.6% |
| Gated DeltaNet | 0.5% | 4.4% |
| LogKV | 0.25% | 3.3% |
| 残差streamのmixing | 0.28% | 3.7% |
| PLE（lookup含む） | 0.30% | 0.84% |
| その他・計測境界 | 約0.3% | 約4.2% |

Gated DeltaNet/causal convolutionは参照PyTorch実装へfallbackしている。
ただし、今回の短い文脈・CPU offload構成では、その高速kernel化よりexpert転送の改善を
優先する根拠が得られた。長い会話での割合や、高速kernel導入後の速度は未測定。
70 token程度の状態のforkは約15〜18 ms/ターンで、今回の主要因ではなかった。

## 転送時の型変換

expert 1個は`gate_up`＋`down`で、元のBF16が6 MiB、GPU上のFP32が12 MiB。
現行の`tensor.to(device=device, dtype=torch.float32)`では、今回のPyTorch/CPU tensor条件で
**CPU側でFP32化してから12 MiBをHtoD転送**していた。traceで8 MiB＋4 MiBの転送を確認した。

4 GiB cacheでは1生成tokenあたり320参照、平均約160 miss。
missした元重みは約0.94 GiB/tokenだが、実際に転送するFP32は約1.87 GiB/tokenになる。
別の1 token trace（127 miss）でも、expert分だけで127×12 MiBのHtoD転送を確認した。

比較用の試作では`tensor.to(device=device).to(dtype=torch.float32)`とし、
BF16のままGPUへ送ってからFP32化した。転送は4 MiB＋2 MiBに半減し、
後続のexpert計算・GPU cacheのdtypeはFP32のまま。
これは推論のBF16化や量子化ではなく、変換する場所の変更である。

1 expert取得のmicrobenchmark（16種類の重み、各方式128回×2、順序を反転）では、
現行約3.36 ms、GPU側変換約1.25 msで約2.69倍。
転送した両行列の値は許容差ゼロで一致した。CPU page faultは事前にwarmupした。

### 実モデル全体での試作A/B

同じモデル・54入力＋16生成tokensで、現行→試作→試作→現行の順に測定した。
試作は検証プロセス内だけでexpert cacheの転送処理を差し替え、通常の推論ソースは変更していない。

| 転送方式 | expert cache | 54 token入力 | 生成速度 |
|---|---:|---:|---:|
| 現行（2回） | 4 GiB | 14.06秒 | 1.25 tokens/s |
| BF16転送後にGPUでFP32化（2回） | 4 GiB | 5.93秒 | 2.32 tokens/s |
| 同試作（1回） | 12 GiB | 6.15秒 | 2.99 tokens/s |

4 GiBのままで入力約2.37倍、生成約1.85倍。12 GiB併用では生成約2.39倍。
比較したprefill/各生成位置の全logitsとgreedy token列は完全一致し、
precisionやcheckpointの変更による速度差ではない。
12 GiB試作は1試行のみで、会話・長さを広げた性能/品質評価は行っていない。
`transfer_ab.py` / `transfer-ab.json` / `transfer-ab.log`にコード・各step時間・一致検証を保存した。

## 改善の優先順位

1. **expert転送とdtype変換の順序を変更する。** 今回の試作で最も直接的な改善を確認した。
   GPU cacheと計算をFP32のまま維持できる。通常の推論へ適用する際は、
   CPU実行・同一dtypeの転送・cache evictionの既存動作を保ち、回帰検証する。
2. **利用可能なVRAMに合わせてexpert cacheを増やす。** 既存引数で試せ、
   今回の生成では改善したが、入力処理や全expertの常駐は解決しない。
3. **expertごとのPythonループ、細かい同期・転送・行列演算をまとめる。**
   1生成tokenのtraceに9,853 CUDA kernel launchと660 stream synchronizeがあり、
   転送以外にも小さな処理の繰返しがある。非同期prefetchやgrouped GEMMは候補だが未実装。
4. **複数GPUへのexpert/layer配置を検討する。** CPU offloadそのものを減らせる可能性がある。
   全routed expertをFP32で置くと約120 GiB（40層×256個×12 MiB）で、
   これに他の重み・状態・一時領域が加わる。GPU配置と通信の設計・計測が必要。
5. Gated DeltaNet/causal convolutionの高速kernel化は後続候補。
   現行構成で測った割合は小さく、導入だけで全体が大幅に速くなるとは見込まない。

この調査は短い文脈の計測であり、長期会話のLogKV段数や状態forkコストの増加は別途検証する。
通常サーバの既定値・推論実装・依存関係は今回変更していない。
全検証プロセスは終了し、GPUを解放した。

## 再現と保存先

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/profile_chat_inference.py \
  --output /mnt/raid0/qwen4-logkv/logs/inference-profile-NEW \
  --cache-gib 4 12 4 --decode-tokens 16 --repeats 2 --trace
```

既存の出力ディレクトリは拒否する。通常サーバの設定やcheckpointは変更しない。
起動時のコードは`dc54c94`＋追加のprofiling scriptで、ファイルhashをreportへ記録した。

保存先: `/mnt/raid0/qwen4-logkv/logs/inference-profile-20261211-a/`。
`report.json`、`environment.json`、`decode-trace.json`、profiler表、`trace-summary.json`、
`transfer_microbench.py` / `transfer-microbench.json`と両転送方式のtraceを保持する。
起動ログは同ディレクトリ名＋`.launch.log`。
