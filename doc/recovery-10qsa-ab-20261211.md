# 全10 QSAの補正比較: 最終層のみ / 全層（2026-12-11）

**並列実行中**: 2026-12-11 11:41:50 JSTにAを起動し、11:48:13 JSTにBも起動した。
ユーザーから「今から6時間程度、空いているGPUで並列実験してよい」と追加の指示を受け、
AをGPU 0、BをGPU 3へ割り当てた。Aの訓練PID 3134890とsessionは継続し、停止・再開していない。
待機中の逐次coordinatorだけを終了し、並列coordinator PID 3139985が既存Aを引き継いだ。
Bの訓練PIDは3140014。GPU 3はGPU 0と別のPCIeホストブリッジにつながる空きデバイス。
ユーザーの指示でA/B双方を実行する。CPU検証233件、
実重みの長文1 step・検証・保存・重み監査が両条件で通過した。
各条件とも64 step・90,440 tokens、同じ64会話を1 epoch。
それぞれ訓練→監査→評価まで独立して進め、最後に比較を集計する。
並列化後の見積もりは評価込み約3〜5時間。計算・データ・seed・optimizer条件は変更しない。
利用枠は同日17:45 JSTまでと記録し、17:30時点で未完の訓練には保存停止を要求する。
その場合は終了時評価を開始しない。独立した評価のみ17:45を超えれば終了し、部分ログを保持する。
この記録時点では本訓練の比較結果はまだ出ていない。
実行コードはA起動時 `e08be5d`、B起動時 `60cae16`。差分は文書のみで、訓練変更は `47bee4e`。
元の逐次planを保持し、変更は別の `parallel-plan.json` に記録した。
元plan SHA-256は `c32497241fc02575a340db0a59cc7b8deb82efce3430f0acbc0b186d433c6eef`。
並列plan SHA-256は `26c3f551c2013675671f9cad4bcefbba4ef1dd634c8f8e28113d8ded0c2bf973`。
切替後に両GPUの計算とAのPID/session継続を確認した。
A/Bの訓練ソース全ファイルhashは一致し、最初の共通検証入力（source行9435）の
初期KLも `1.3801885470747948` で完全一致した。これは初期1件の確認で、
訓練後の性能比較ではない。監査記録は `parallel-start-validation.json`。

## 比較条件

- 両条件で全10 QSAを、それぞれの元の単層蒸留checkpointからLogKVへ置換。
  5層共同補正や今回のpreflightで更新した重みは本runに持ち込まない。
- A: layer 39のQ/K/V/O（Q側gateを含む）だけ更新。
  layer 3〜35の9 LogKVは凍結して有効なまま使用する。
- B: 全10 LogKVのQ/K/V/Oを更新。
- FFN、router、GDN、PLE、norm、残差処理、lm_headは両条件で凍結。
  必要な凍結部分は入力への勾配を伝える。実際の生徒routingを使用する。
- 同じ元教師、FP32・TF32無効、全語彙KL(教師||生徒)、温度1。
  各会話の末尾を除く全roleから固定32位置を一様抽出する。
- 同じデータ・初期重み・shuffle seed・学習率1e-6・AdamW・勾配clip 1。
  別runに保存し、同じ学習step数とtoken数で比較する。

## 実装

`run_recovery.py --trainable-layers 39`で更新層を限定する。
省略時は従来どおり全checkpointのQ/K/V/Oを更新する。
全checkpointは常に有効で、保存するmodel stateも全置換層を含む。
最初の更新層より前はno_gradで計算し、不要な逆伝播・再計算を省く。
限定した更新層はrun signatureに記録し、再開時の変更を拒否する。
既存の全層更新runのsignatureは維持し、従来のresumeと互換にする。

`just save-and-exit RUN_NAME`、`--resume latest`、最新2 checkpoint、TensorBoardを維持。
CPU検証は233 passed（既知のsearchsorted警告1件）。新しい検証は、凍結した前段の
LogKVが有効なこと、更新層だけの勾配、checkpoint有無の勾配一致、保存停止/再開の
一致、凍結重みの不変、更新層変更の拒否、長さ・ターン別抽出を含む。

## データと資源検査

新規データ: `datasets/recovery-10qsa-balanced-64-4096-20261211`（DATA_DIR以下）。
元のlayer 39 cacheのtrain/validation区分を保持し、会話は切り詰めない。
学習64件90,440 tokens、検証16件24,416 tokens。全体114,856 tokens。
長さ区分は≤512、513〜1024、1025〜2048、2049〜4096。
各区分の学習16件は1ターン8件＋マルチターン8件。
検証は各区分4件、短文区分だけ候補不足により1ターン3件＋マルチターン1件、
ほかは2件ずつ。選択はseed固定で、過去の評価成績から選び直さない。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/uv.sh run --locked python scripts/prepare_recovery_data.py \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa39-grouped-10k-4096-20261210/layer-0039 \
  --output /mnt/raid0/qwen4-logkv/datasets/recovery-10qsa-balanced-64-4096-NEW_NAME \
  --train-examples 64 --validation-examples 16 --max-tokens 4096 --positions 32 \
  --length-buckets 512 1024 2048 4096 --balance-turns --seed 20261211
```

資源検査用データは上記の最長学習会話（source行7688、4,058 tokens）と
最長検証会話（行9805、4,044 tokens）。全体と別のmanifest/runを使う。
両条件ともGPU 0×1、expert cache 2 GiBで1 step＋検証・保存が完了した。
開始前に全GPUの空きとRAID空き約1.1 TiBを確認した。

| 条件 | 更新parameter数 | 4,058 tokenの訓練step | peak allocated VRAM | 検証・保存を含むプロセス時間 |
|---|---:|---:|---:|---:|
| A: layer 39だけ | 27,262,976 | 94.23秒 | 14.91 GiB | 203.87秒 |
| B: 全10層 | 272,629,760 | 157.66秒 | 19.37 GiB | 275.53秒 |

両条件の更新前の同一train会話KLは0.4875894263で一致。
Aは4 tensorのみ更新・56 tensor不変、Bは40 tensor更新・20 tensor不変を確認した。
凍結したnormと前段adapterは元checkpointと完全一致。全optimizer stateは有限値。
preflightの1件の検証値は資源動作確認用で、条件の優劣の判断には用いない。

当初の逐次実行の見積もりは、全64 stepを最長会話と同じ時間で計算した約4.48時間に、
16会話の初期/32/64 step検証、固定入力・生成比較、ロード/監査を加算したもの。
検証教師logitsは初回のみ計算し、同run内でhashを検査して再利用する。
実際の訓練平均長は1,413 tokensなので、終了が早まる可能性がある。
逐次では計6〜7時間の見積もりだった。追加指示に従い2条件を並列化した。
ホストメモリは251 GiB中約241 GiBが利用可能。Aの約57 GiBのRSSの大部分は
重みのfile-backed mappingで、匿名メモリは約1.2 GiB。別runでも同じファイルのページを
共有できる。PCIe/メモリ帯域の競合はあり得るため、時間は単純に半分とは見込まない。

## 本runと評価

| 条件 | run-name | 更新層 |
|---|---|---|
| A | `recovery-10qsa-last-64step-20261211-a` | 39 |
| B | `recovery-10qsa-all-64step-20261211-a` | 3,7,11,15,19,23,27,31,35,39 |

共通指定は `--num-epochs 1 --max-steps 64 --learning-rate 1e-6 --seed 42`
`--eval-every 32 --save-every 16 --max-checkpoints 2 --expert-cache-gib 2`。
初期検証を省略しない。訓練shuffle順と各会話の32 loss位置も一致させる。
保存対象はどちらも全10 adapterで、Aの保存物にも凍結した前段9層を含む。
FFN/router等は凍結し、hidden MSEやrouter教師強制は追加しない。

各runの終了後は以下を自動実行する。

1. 64 step/90,440 tokens、データ順、checkpoint SHA-256、有限値、凍結・更新箇所の監査。
2. 未学習16会話の全体・長さ区分・single/multi-turn別KLの集計。
3. 既存と同じ短文4入力＋3,929 tokenのマルチターン入力で、
   元モデル/補正前10層/補正後を比較。KL・top-1一致・router入力/割当を記録。
4. 算術・JSON順序・2ターンの短い対話をgreedy、reasoning off、最大96 tokensで生成。
   元モデル/補正前の入力・出力token IDsが既存結果と一致することも監査。

訓練データに上記固定評価5会話の混入はない。検証16会話と固定評価の間には
source行6338の1件が重なるので、両評価集合を完全に独立とは扱わない。
生成内容の詳細な人手評価は完了後に行う。短い生成比較は長期対話の安定性を保証しない。

## 操作と成果物

元の逐次手順 `run_jobs.py` / `plan.json` を保持し、現在の実行手順は
RAID内の `run_parallel_jobs.py` / `parallel-plan.json` に保存する。
planには両条件の完全な訓練/監査/評価コマンド、元checkpoint一覧、コード・データhashを記録。
並列planはGPU割当・利用枠・Aの引継ぎsession/PIDを追加する。
コードやデータが変わった場合は起動/続行を拒否する。元の逐次coordinatorは再起動しない。

```bash
cd /home/myxy/qwen4-logkv
# 並列実行中なのでrun-nameを指定する。停止した条件の終了時評価は開始しない。
just save-and-exit recovery-10qsa-last-64step-20261211-a
just save-and-exit recovery-10qsa-all-64step-20261211-a
# 両条件の終了/保存停止とcoordinator終了を確認してから続行する。
# 今回の17:45 JSTまでの利用枠内でのみ有効。期限後の続行は新しい実行枠で計画する。
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./scripts/uv.sh run --locked python \
  /mnt/raid0/qwen4-logkv/logs/recovery-10qsa-ab-20261211/run_parallel_jobs.py --resume

just tensorboard  # 0.0.0.0:6006
cat /mnt/raid0/qwen4-logkv/logs/recovery-10qsa-ab-20261211/job-status.json
tail -f /mnt/raid0/qwen4-logkv/logs/recovery-10qsa-last-64step-20261211-a/training.log
```

再開は未完の訓練に `--resume latest` を追加し、既に終了した条件は再訓練しない。
独立した評価の途中で異常終了した場合は部分成果物を保存して停止し、確認なしに上書きしない。
並列中は両条件が既に実行されているため、片方を保存停止しても他方は継続する。
名前なしの `just save-and-exit` は複数run稼働時にエラーになる。
実行中Aの引継ぎで再起動しないこと、保存停止時に評価しないこと、
利用枠末尾で新規訓練を開始しないこと・既存訓練へ保存停止を要求することを確認した。

`logs/recovery-10qsa-ab-20261211/` 内:

- `job-status.json`, `job-events.jsonl`, `parallel-driver.log`: 現在の各条件の段階・PID・履歴。
- `plan.json`, `initial-checkpoints.json`: 元の条件・コマンド・来歴。
- `parallel-plan.json`, `parallel-launch.json`: GPU割当・利用枠・無停止引継ぎの記録。
- `serial-status-before-parallel.json`, `driver.log`: 切替前の逐次実行の履歴。
- `preflight-results.json`, `preflight-{last,all}-audit.json`: 資源測定・実重み監査。
- `{last,all}-training.log`, `{last,all}-training-audit.json`: 各訓練のコンソール/監査。
- `{last,all}-evaluation.log`: 固定入力・生成比較のコンソール。
- `comparison-summary.json`: 両条件が正常終了して監査を通過したときに作成する比較集計。

評価の詳細出力は `logs/recovery-10qsa-{last,all}-validation-20261211-a/`。
TensorBoardは各runの `logs/RUN_NAME/tensorboard/`。
訓練共通ログの `validation/logit_kl`、`loss/logit_kl`、層ごとの `grad/layer_*`、
`memory/gpu/peak_allocated_gib`、`performance/step_seconds` を確認できる。

実験のログ・手順・見積もりは `logs/recovery-10qsa-ab-20261211/` に保存する。
