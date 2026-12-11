# 全10 QSAの補正比較: 最終層のみ / 全層（2026-12-11）

**完了**: 2026-12-11 15:05:31 JSTに両条件の訓練・監査・評価が正常終了した。
Aは13:52:50 JST、Bは15:05:31 JSTに評価まで完了。Aの起動から全体で3時間23分41秒。
両条件とも `reason=num_epochs`、64 step・90,440 tokens・1 epoch。時間枠による中断はない。
完了確認時に訓練/評価プロセスは終了し、GPU 0/3は解放済み。

**全層を更新するBの平均KL改善が大きい。ただし、生成上の既知の誤りと一部長文の悪化は残る。**
最終層のみのAは改善幅が小さい。この64 step比較は全体補正の方向を支持するが、
そのまま学習を伸ばせば出力品質や長期対話が回復することを示すものではない。

## 完了結果

KLは低い方が教師に近い。括弧内は補正前からの相対変化。

| 評価 | 補正前の全10層 | A: 最終層のみ | B: 全10層 |
|---|---:|---:|---:|
| 未学習16会話の平均KL | 1.001188 | 0.995058（−0.61%） | 0.908303（−9.28%） |
| 固定短文4入力の平均KL | 1.270105 | 1.254259（−1.25%） | 1.146232（−9.75%） |
| 固定3,929 token入力のKL | 0.592767 | 0.591193（−0.27%） | 0.627862（+5.92%） |
| 固定短文のtop-1一致 | 83/128 | 85/128 | 85/128 |
| 固定3,929 tokenのtop-1一致 | 23/32 | 23/32 | 21/32 |

初期/32/64 stepの未学習16会話のKLは、Aが1.001188→0.998509→0.995058、
Bが1.001188→0.966017→0.908303。両条件とも15/16会話で改善した。
最終値はBがAより15/16会話で低い。Aの悪化はsource行4867、Bの悪化は5171。

未学習16会話の長さ・ターン別結果:

| 区分 | 件数 | 補正前KL | A | B |
|---|---:|---:|---:|---:|
| ≤512 tokens | 4 | 1.254179 | 1.242170（−0.96%） | 1.128085（−10.05%） |
| 513〜1024 | 4 | 1.081506 | 1.077788（−0.34%） | 0.982113（−9.19%） |
| 1025〜2048 | 4 | 0.669915 | 0.665910（−0.60%） | 0.607256（−9.35%） |
| 2049〜4096 | 4 | 0.999151 | 0.994364（−0.48%） | 0.915757（−8.35%） |
| 1ターン | 9 | 1.324479 | 1.317257（−0.55%） | 1.188043（−10.30%） |
| マルチターン | 7 | 0.585527 | 0.580801（−0.81%） | 0.548636（−6.30%） |

上記は各会話から固定抽出した32位置、固定入力比較は末尾32位置で測る。
3,929 tokenの固定入力（source行184）は16会話の検証集合に入っていない。
長さ2049〜4096の平均改善と、別の固定長文の悪化を区別する。
長文が一律に悪化したとも、長文品質が回復したとも結論しない。

固定入力ごとのKL:

| source行 | tokens | 補正前 | A | B |
|---|---:|---:|---:|---:|
| 83 | 472 | 2.301889 | 2.281341 | 2.038047 |
| 171 | 319 | 0.464037 | 0.460819 | 0.425091 |
| 1613 | 392 | 1.171196 | 1.153294 | 1.092649 |
| 6338 | 486 | 1.143299 | 1.121583 | 1.029139 |
| 184 | 3929 | 0.592767 | 0.591193 | 0.627862 |

最終層routerのtop-k一致率は、短文のtoken加重平均で0.815608→A 0.815683 / B 0.816657。
3,929 tokenでは0.770902→A 0.770425 / B 0.772143。
Bの固定長文ではrouting一致率が少し上がっても、出力KLとtop-1は悪化した。
router一致の増加だけを品質回復とは扱わない。`comparison-summary.json`の短文router値は
会話単純平均であり、ここでは従来の段階別報告と揃えてtoken加重平均を記載する。

## 生成文の確認

各条件の元モデル/補正前/補正後から4応答ずつ、計24応答が全てEOSで終了した。
補正後の生成量はA 92 tokens、B 101 tokens。同一tokenの最長連続は全応答で1。
この短い検証では長い連打はないが、長期生成や保持状態での対話は検証していない。

| 指示 | 元モデル | 補正前 | A | B |
|---|---|---|---|---|
| 17+28、数字のみ | `45` | `42` | `42` | `42` |
| 赤・青・緑を順番どおりJSON配列 | 正しい順序 | 赤・緑・青 | 赤・緑・青 | 赤・緑・青 |
| 屋内の気分転換を2項目 | 2項目、日本語 | 2項目、`while`混入 | 同じく混入 | 同じく混入 |
| 次のターンで屋外活動を1つ、短く | 短い散歩案 | 短い散歩案 | 短い散歩案 | 短い散歩案 |

粗い内容・形式の条件は補正前/A/Bいずれも2/4。英語混入は別に記録し、合格扱いで隠さない。
Aは最初の3応答が補正前とtoken IDsまで同じで、屋外回答が変更された。
Bは屋内の2項目目が雑記帳への書き出しになり、屋外回答も変更されたが、
算術・順序指定・`while`混入の既知の欠陥は解消していない。
Aの屋外回答には「散歩しながら、日差しを浴びながら」という局所的な語の重複がある。
これは長い同語連打の観測とは区別する。
保存された生成文の内容確認は `manual-review-20261211.json`。

## 完了監査と資源

自動監査と完了後の照合が通過した。
同じ64会話・順序・90,440 tokens、全16会話の初期KLの完全一致、1 session/条件を確認。
Aは4投影tensorだけ更新・56 tensor不変、Bは40投影tensor更新・20 tensor不変。
凍結normとAの前段9層は元checkpointと完全一致。optimizer状態と訓練指標は有限値。
固定評価の元モデル・補正前の入力/出力token IDsと、補正前の全prefix指標は以前の結果と一致。
コード・元checkpoint・データhashと、保存済みstep 48/64のSHA-256を再照合した。
確認用スクリプトは `review_completion.py`、結果は `completion-review-20261211.json`。

| 条件 | 訓練ループ＋初期/途中/最終検証 | 平均訓練step | peak VRAM（訓練） | 独立した比較評価 |
|---|---:|---:|---:|---:|
| A | 1時間56分05秒 | 73.21秒 | 15.21 GiB | 13分53秒 |
| B | 3時間03分05秒 | 135.30秒 | 21.50 GiB | 13分08秒 |

比較評価時のpeak VRAMは両条件とも約19.12 GiB。訓練・評価の時間は各プロセス内の計測で、
ロード・監査等を含む全体の経過時間とは異なる。事前検査時の最長会話と実データ平均の
長さも異なるため、この値だけから並列化の速度比は算出しない。

checkpointは両条件ともstep 48/64の最新2個。最終状態は以下（CHECKPOINT_DIR以下）。

| 条件 | 最終checkpoint | SHA-256 |
|---|---|---|
| A | `recovery-10qsa-last-64step-20261211-a/step-000000064` | `4dbdd95687234e8d9f26c64484efeb69b285967804edec98da045f0f359f817e` |
| B | `recovery-10qsa-all-64step-20261211-a/step-000000064` | `baca2d234c92323a21a7b4a188334159f8f017b2a1d7fb73e437a268874565b2` |

次の比較を進める場合、Bの全体補正を中心に、固定長文の回帰と生成の正誤を併せて監視する
方針が妥当。ただし今回の64件・単一seedから最適な更新範囲や学習量は確定できない。
追加学習は今回の完了確認では起動していない。

## 実行と切替の記録

2026-12-11 11:41:50 JSTにAを起動し、11:48:13 JSTにBも起動した。
ユーザーから「今から6時間程度、空いているGPUで並列実験してよい」と追加の指示を受け、
AをGPU 0、BをGPU 3へ割り当てた。Aの訓練PID 3134890とsessionは継続し、停止・再開していない。
待機中の逐次coordinatorだけを終了し、並列coordinator PID 3139985が既存Aを引き継いだ。
Bの訓練PIDは3140014。GPU 3はGPU 0と別のPCIeホストブリッジにつながる空きデバイス。
ユーザーの指示でA/B双方を実行した。実装時のCPU検証233件、
実重みの長文1 step・検証・保存・重み監査が両条件で通過した。
各条件とも64 step・90,440 tokens、同じ64会話を1 epoch。
それぞれ訓練→監査→評価まで独立して進め、最後に比較を集計した。
並列化後の見積もりは評価込み約3〜5時間だった。計算・データ・seed・optimizer条件は変更しなかった。
利用枠は同日17:45 JSTまでと記録し、17:30時点で未完なら保存停止する設定にしたが、
期限前に両条件とも正常終了したため作動していない。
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
保存された生成文の内容を確認し、結果を上記に記録した。短い生成比較は長期対話の安定性を保証しない。

## 操作と成果物

両条件とも完了済みで、再開は不要。以下の停止・再開コマンドは実行中に用いた手順の記録。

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
tail -n 10 /mnt/raid0/qwen4-logkv/logs/recovery-10qsa-last-64step-20261211-a/training.log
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
- `comparison-summary.json`: 両条件の正常終了後の自動比較集計。
- `completion-review-20261211.json`: 完了後のhash・比較条件・保存物の再照合と詳細集計。
- `manual-review-20261211.json`: 生成文の内容・形式・英語混入・反復の確認。

評価の詳細出力は `logs/recovery-10qsa-{last,all}-validation-20261211-a/`。
TensorBoardは各runの `logs/RUN_NAME/tensorboard/`。
訓練共通ログの `validation/logit_kl`、`loss/logit_kl`、層ごとの `grad/layer_*`、
`memory/gpu/peak_allocated_gib`、`performance/step_seconds` を確認できる。

実験のログ・手順・見積もりは `logs/recovery-10qsa-ab-20261211/` に保存する。
