# マルチGPU・BF16推論（2026-12-11）

`--device`に指定したGPUへ、**1つのモデルを層単位で分割**して載せる。
MoEのexpertを各層と同じGPUへ常駐させ、空きVRAMが不足する層だけCPU offloadする。
起動時に1モデルを選ぶ方式、ブラウザごとの会話状態、思考履歴、停止/リセットは維持する。

## 起動

```bash
cd /home/myxy/qwen4-logkv

# GPU 0/1/2へ分割。複数GPU指定時はBF16が既定。
just chat --device 0,1,2

# 全expertのGPU常駐を必須にする。入らなければ重み読込前に停止する。
just chat --device 0,1,2 --dtype bfloat16 --expert-placement resident

# 6台に広げ、GPUごとの余裕を増やす
just chat --device 0,1,2,3,4,5 --dtype bfloat16

# 最終層補正Aを使う場合
just chat --device 0,1,2 --run-name recovery-10qsa-last-64step-20261211-a

# 従来の単一GPU・FP32・CPU expert offload
just chat

# 単一GPUでのBF16 + CPU expert offload
just chat --device 0 --dtype bfloat16
```

待受は従来どおり`0.0.0.0:7860`。端末のCtrl+Cで終了する。
GPU番号は`CUDA_VISIBLE_DEVICES`から見た番号で、`cuda:0,cuda:1,cuda:2`形式も受け付ける。
指定順を保ち、最初のGPUに入力埋め込み、最後のGPUに出力headを載せる。
不正な番号・重複・CPU/GPU混在・存在しないGPUは拒否する。

これはモデル並列であり、リクエストごとにモデルを複製する方式ではない。
1応答を全指定GPUで順番に計算し、同時生成は従来どおり1リクエスト。
速度改善の主因はexpert重みのCPU転送を避けられることで、GPU台数倍の演算並列を意味しない。

## オプションと配置

| 引数 | 動作 |
|---|---|
| `--dtype auto`（既定） | 複数GPUなら`bfloat16`、単一デバイスなら`float32` |
| `--dtype bfloat16` / `bf16` | BF16の重み・演算。元モデルがFP32で扱うDeltaNetの`A_log`はFP32を維持 |
| `--dtype float32` / `fp32` | 従来のFP32。常駐に必要なVRAMも大きくなる |
| `--expert-placement auto`（既定） | 複数GPUでは空き容量内で常駐を優先。単一デバイスでは従来のoffload |
| `--expert-placement resident` | 全expertの常駐を必須にする |
| `--expert-placement offload` | expertをCPUへ置き、GPUのbounded cacheへ必要分を転送 |
| `--memory-reserve-gib 1`（既定） | 各GPUの空き容量から、状態・一時領域用に1 GiBを除いて配置計画を作る |
| `--expert-cache-gib 4`（既定） | offload層を持つGPUごとのexpert cache容量。全常駐GPUでは確保しない |

配置はsafetensorsのshape、選択したdtype、現在の空きVRAMから計算する。
連続した層の範囲を各GPUへ割り当て、offloadするexpert量を減らす。
checkpointで置き換えるQSAの不要な重みと、CPUに残すPLE表はGPU重量見積もりから除く。
入力埋め込み・最終mixer/head・offload用cacheも容量に含める。

起動ログの`placement`と各`load_layer`イベントにGPU・resident/offloadを表示し、
LOG_DIRの起動manifestにも全配置を記録する。自動配置で一部のexpertがCPUに残る場合も明示する。
状態・activation用の予約は初期見積もりであり、元モデルのnative QSA cache等の長期増加まで
無制限に収容できる保証ではない。余裕を増やすにはGPU台数またはreserveを増やす。

expertだけでBF16約60 GiBあり、このマシンでは3台が全常駐の目安。
通常のtoken embeddingもGPUへ載せるが、約41 GBの**PLE n-gram埋め込み表はCPUのまま**。
PLEは必要な行のみを参照する。モデルを構成する全ての表がVRAMへ移るわけではない。

## 実装と検証

- `inference_placement.py`: GPU指定の解析と、空き容量を考慮した連続層配置。
- `weights.py`: 実際のtensor shape/dtypeから容量を見積もり、native expertを直接GPUへ読む。
- `full_inference.py`: 層境界でhidden/位置情報/入力IDを移し、各層のGDN/PLE/LogKV状態は
  そのGPUに保持する。状態をCPUへ戻して履歴を読み直す処理はない。
- 元の単一GPU比較・訓練経路は既定のCPU expert offloadを保つ。
  マルチGPU/常駐はWebUIと同じsingle-model経路で使用する。
- CPUで配置・dtype・offload/常駐の一致を確認。2 GPUの小型実モデルで、
  FP32/BF16×native/LogKVの継続推論を1 GPUと比較した。
  指定順を逆にした配置、最終GPU上のlogits、状態の所在、forkの分離も検証した。
- CPU回帰は**276 passed / 5 CUDA tests skipped**、GPUテストは**5 passed**。
  後者は物理GPU 0/3（異なるPCIe経路）で実行し、VRAM不足時の部分offloadと
  GPUごとのexpert cacheも確認した。既知のsearchsorted警告1件がCPU検証に残る。

実重みは全10層補正B、RTX 3090のGPU 0/1/2、BF16、既定reserve 1 GiBで確認した。
全40層のexpertがGPUに常駐し、CPU expert cacheの参照/missはゼロ。

| GPU | decoder層（0-based） | peak PyTorch allocated |
|---|---|---:|
| 0 | 0〜12＋入力埋め込み | 21.61 GiB |
| 1 | 13〜26 | 22.21 GiB |
| 2 | 27〜39＋最終mixer/head | 21.57 GiB |

同じ54入力tokens＋16生成tokensの短い計測で、入力2.24秒、生成4.42 tokens/s。
前回の単一GPU・FP32・CPU offloadは入力約13.8秒、生成約1.26 tokens/sだった。
この比較には配置とdtypeの両方の変更が含まれる。

実HTTPで2ターン会話・思考中断/続行、Chromiumでも2ターン生成を確認した。
初回41入力＋3生成で状態45、次回は新規22入力＋3生成のみで状態71へ継続。
warmup後のブラウザ実測は初回約2.0秒、次回約1.6秒だった。
通常の起動スクリプトから立ち上げた最終確認では、初回約3.0秒、次回約1.6秒。
BF16の算術回答は`44`→`18`で、以前のFP32の`42`→`18`と異なる。
いずれも誤答が残っており、速度改善を品質改善とは扱わない。

### 分割とprecisionの切り分け

同じ入力と固定した16生成token列で、prefill後＋16生成位置の計17 logitsを比較した。

- **3 GPU常駐BF16と1 GPU＋CPU offload BF16は全logits完全一致**。
  最大絶対差0、top-1一致17/17。層分割やexpert配置による数値差はこの範囲ではなかった。
- FP32との比較はtop-1一致16/17、平均KL（FP32→BF16）0.02889、
  logitsの最大絶対差3.1572、RMS差0.3697。
  BF16化の誤差はゼロではなく、実会話でも回答の変化を確認している。

これは短い固定列でのチェックであり、BF16の長期会話品質を保証するものではない。
従来のFP32は`--dtype float32`で選べるが、expertの全GPU常駐にはさらにVRAMが必要。

記録: `/mnt/raid0/qwen4-logkv/logs/multigpu-chat-20261211/`。
配置・dtype・転送なしの監査と速度は`real-model.json`、HTTP結果は
`smoke-http-results.json`、ブラウザ結果は`browser-live.json`と画面、
CPU/GPUテストは`pytest-*-final.log`。precision比較は`precision.json`と
`bf16-reference.pt`。通常の起動スクリプトを使った最終確認は`final/`。
実装commitは`6455bb4`。検証サーバーは終了し、ユーザーが上記コマンドで起動する。
