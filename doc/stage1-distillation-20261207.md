# QSA 1層のAttention出力蒸留（2026-12-07）

2026-12-08追記: 全33 shardの取得・SHA-256照合、1万件の特徴抽出、
`distill-qsa3-10k-20261207` の1 epoch学習（step 9498）が完了。
checkpointを全モデルへ組み込む比較用推論経路を追加した。
結果は [段階1 checkpointの検証](stage1-validation-20261208.md) を参照。
以下の取得ジョブの説明・初期検証件数は実装当時の記録。

引き継ぎ書の段階1を実装した。教師と生徒へ同じ教師Attention入力を与え、
LogKVのQ/K/V/O射影をフルパラメータ更新する。Q射影に含まれる出力ゲートも更新する。
Q/K RMSNormは凍結し、元の部分M-RoPE、sigmoidゲート、GQA射影を保持する。
LogKVはchunk=4、self-slotあり、固定level decayが既定。`--no-level-bias`でbiasを外せる。
圧縮前にKVをQ head数へ展開するため、上位状態は16 headであり2 KV head共有ではない。
LogKV参照コア自体は無改変。

FFN・router・GatedDeltaNet・4本の残差streamは教師特徴の抽出時に元の計算を使う。
これらは訓練対象ではない。現在のcheckpointは単一Attention層の重みと学習状態であり、
そのまま全モデル用の `from_pretrained` やチャットサーバへ渡す形式ではない。
生徒自身のroutingを使う全体調整、logit KLによる訓練、全10 QSA変換、長期対話評価は次の段階。
logit KLの測定と実際の生徒routingによる短い生成比較は上記の検証スクリプトで行う。

## 重み取得

```bash
cd /home/myxy/qwen4-logkv
just weights
# 取得済みの33 shardをHubのLFS SHA-256・サイズと照合するだけなら:
./scripts/uv.sh run --locked python scripts/download_weights.py --verify-only
```

固定revisionはMODEL.jsonを参照。保存先は
`/mnt/raid0/qwen4-logkv/models/Qwen--Qwen4-35B-A3B/849378c8db0d4537b7c6731738147378729d8920/`。
索引上の重み合計は113,646,523,896 bytes（約105.84 GiB）。
検証完了後に同ディレクトリへ `weights-manifest-*.json` を書く。
全ファイルの検証を終えるまで検証済みmanifestを作らない。

今回の取得ジョブはバックグラウンドで実行中。進捗は
`/mnt/raid0/qwen4-logkv/logs/weights-20261207/download-status.json`、
通信ログは同ディレクトリの `download.log` と `attention-shards.log`。
`finalize_download.py` が取得終了を監視し、不足があれば再取得、全shardのSHA照合まで進める。
最終結果は `finalize.log` とstatusの `phase`（`verified` または `failed`）を確認する。
この監視処理はGPU学習を自動起動しない。
段階1 Attention確認に必要なshard 32・33は取得・SHA照合済み。

## 教師特徴の作成

入力は1行1例のJSONL。`{"text":"..."}` または `{"messages":[...]}`。
messagesは任意の先頭systemと完全なuser/assistantの組を使い、assistantで終える。
assistantの `reasoning_content` は保持する。tool・画像・不完全な会話はエラー。
公式tokenizerを使い、長すぎる例は切り詰めず除外する。重複token列も除外する。
validationはtoken列のhashで固定分割し、同じ会話がtrainとvalidationに跨らない。

```bash
# まず配線確認用の4会話で実施。品質評価用データではない。
./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input examples/multiturn-smoke.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 \
  --layer 3 --device cuda:0 --max-length 4096 --validation-fraction 0

# 実験用は別の入力・新しい出力ディレクトリで作成する。
./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa3-conversations-4096 \
  --layer 3 --device cuda:0 --max-length 4096 \
  --max-samples 1000 --validation-fraction 0.05
```

`--layer` は0始まりで、3が最初のQSA。7、11なども選べる。
複数QSAの一括抽出・数層のGPU内処理・ブロック境界からの再開には、新しい `--layers` を使う。
詳細は [層グループ単位の抽出](extraction-grouped-20261208.md)。この形式では訓練の `--data` に
出力先の `layer-0015/` 等の子ディレクトリを指定する。
教師はembedding→対象層までを層ごとにGPUへ読み込み、途中の4-stream状態をRAIDへ保存する。
約41 GBのPLE n-gram tableはCPUのmmapで必要行だけ参照し、結合・GPU常駐を避ける。
対象QSAへ入る、attn hyper-connection適用後の2048次元入力と、
sigmoidゲート＋O射影適用後の2048次元出力、およびRoPE cos/sinを保存する。

CUDAでは教師BF16が既定で、`--precision fp32` でも抽出できる。CPUは常にFP32。
各例はpadding・packingなしの独立系列。
4096 tokenのBF16最終特徴は概ね33 MiB/例で、100,000例なら約3.2 TiBになる。
生成中は4-streamの中間特徴も必要なので、token数から空き容量を事前検査する。
大規模データでは、まず `--max-samples` で必要量・所要時間を測る。
既存ディレクトリは上書きせず、失敗時の `incomplete.json` 付きcacheは学習に使えない。
抽出途中の再開は未対応。入力hash・行番号・ターン数・各特徴hashをmanifestへ記録する。

## 学習・停止・再開

```bash
./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name qsa3-smoke-20261207 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 \
  --device cuda:0

just save-and-exit

./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name qsa3-smoke-20261207 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 \
  --device cuda:0 --resume latest

just tensorboard
```

既定は**通算1 epoch・時間制限なし**。`--max-hours` は起動ごとの時間制限を明示する場合のみ。
`--max-steps` は再開前を含む通算optimizer step上限。
`--num-epochs` も通算値で、完了済み1 epochからさらに学ぶ場合は2以上を指定する。
学習率は既定1e-5、AdamW（weight decay=0）、一定LR、clip norm=1。
`--gradient-accumulation` 個の例を1 stepに使い、系列長を考慮して集約する。
CUDAではBF16 autocast、master weights・optimizer stateはFP32。`--precision fp32` で
GPUでもFP32計算を選べる。再開時の計算精度は変更不可。単一GPUで動く。
この段階にはLoRAやDDP/FSDPのオプションはない。

既定lossは `sum((student-teacher)^2) / max(sum(teacher^2), elements*1e-8)`。
`--loss attention-mse` で正規化しないMSEにも切り替えられる。
損失係数0.1を流用せず、局所Attention出力だけを目的関数とする。
validation特徴があれば100 stepごと（`--eval-every`）と通常終了時に評価する。
保存終了時は評価を追加せず、optimizer step境界で保存して終了する。

checkpointは100 stepごと（`--save-every`）と終了時。最新2個保持（`--max-checkpoints`）。
再開では射影・norm、AdamW、scheduler、epoch内データ位置、RNGを復元する。
同じデータmanifest・layer・構造・学習条件が必要。巻き戻しや同じrunの二重起動は拒否する。
主な保存先は `logs/RUN/training.log`、`logs/RUN/tensorboard/`、
`checkpoints/RUN/step-N/`、`experiments/RUN/sessions/SESSION/`。
完成済み1 epochの再開は進捗を確認して終了し、勝手に新たな1 epochを追加しない。

TensorBoard: `loss/total`、`loss/attention_mse`、`loss/relative_mse`、
`optim/learning_rate`、`optim/grad_norm`、`progress/epoch`、`progress/tokens`、
`performance/step_seconds`、`performance/tokens_per_second`、CUDA時のVRAM指標、
validationがある場合のMSE。KLやrouter overlapは未計算なので記録しない。

## 検証

- CPU回帰 **196 passed**。既存の独立FP64参照・streaming・勾配テストも含む。
- 小規模Qwen4（GDN、QSA、MoE、PLE、4-streamあり）で、層別の教師特徴抽出が
  元の全体forwardのAttention入出力とCPU FP32で完全一致。
  同じ比較はCUDA BF16でも完全一致（`tiny-teacher-cuda.log`）。
- Qwenの射影・ゲート・部分RoPEを含むLogKVを、圧縮前は独立FP64 dense参照と比較。
  圧縮後の一括・分割streamingおよび勾配も一致。
  native QSAのsoftmaxはFP32固定なので、その比較だけatol=1e-7、rtol=1e-6。
- 保存終了→latest再開と連続5 step学習で、最終モデル・AdamW stateが完全一致。
  TensorBoardにstep 1〜5が連続し、最新2 checkpoint保持とcache改変検知も確認。
  端数の勾配蓄積、validation中の停止、定期保存直後の停止も検証済み。
  小規模モデルのCUDA FP32/BF16でも訓練本体の保存・latest再開が動作
  （`tiny-trainer-cuda.log`。CUDAでの連続実行とのbit一致を主張するものではない）。
- RTX 3090×1、実モデルと同じAttention寸法、**ランダム重み・ランダム入力**の4096 token確認:
  3 stepの相対MSEは79.34→78.35→77.36、peak allocated VRAM約2.55 GiB。
  BF16一括／分割の最大絶対差0.00390625（許容atol=0.02、rtol=0.05）。
  実重み・実会話の品質結果ではなく、全モデルの必要VRAMでもない。
  ログ: `/mnt/raid0/qwen4-logkv/logs/stage1-validation-20261207/random-attention-4096.log`。

### 実重みのAttention単層確認

固定revisionのlayer 3、ランダム入力4096 token、RTX 3090×1。
ここでも元モデルの言語品質・教師の実際の隠れ状態分布は評価していない。

| 計算精度 | 3 stepの相対MSE | peak allocated VRAM | 一括／分割の比較 |
|---|---|---|---|
| FP32 | 2.46415 → 2.44964 → 2.43519 | 約2.61 GiB | atol=1e-5、rtol=1e-4で全要素通過。最大絶対差1.96e-5、相対L2差1.21e-6 |
| BF16 autocast | 2.46451 → 2.46219 → 2.45556 | 約2.55 GiB | atol=0.02、rtol=0.05を8,388,608要素中39要素が超過。最大絶対差0.0625、相対L2差0.00468 |

BF16の最初のassertion失敗ログも `real-attention-4096.log` として保持。
閾値を緩めて合格扱いにはせず、診断スクリプトはBF16の超過数を明示して学習確認を続行する。
FP32では許容差超過をエラーにする。BF16の一致を保証したとは扱わない。
詳細は同ログディレクトリの `real-attention-4096-fp32.log` と
`real-attention-4096-bf16-diagnostics.log`。

次は全重みの取得・SHA検証完了後、上記の実会話による教師特徴抽出・学習を確認する。
`scripts/validate_attention.py --length 4096 --precision fp32` で単層確認を再現できる。
重みの取得・SHA検証の完了状況はモデルディレクトリのmanifestとdownloadログを確認する。
