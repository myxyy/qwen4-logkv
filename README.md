# qwen4-logkv

Qwen4-35B-A3BのQwen Sparse AttentionをLogKVへ変換する研究用リポジトリ。
現在はQSA単層のLogKVアダプター、教師特徴抽出、Attention出力蒸留を実装しています。
複数QSAを全モデルへ組み込む比較用の推論経路も実装しています。
全10 QSAの単層蒸留と全層を組み合わせた短い検証が完了しました。
全10層では算術・順序指定の失敗や英語混入があり、出力品質の補正と長期品質評価が残っています。
選択済みQSAを共同で補正する訓練経路を追加しました。
条件・制限と実行結果は [5 QSAの共同補正](doc/recovery-5qsa-20261209.md) を参照してください。
32 stepの補正・検証が完了し、未学習16会話のKLは1.13%低下しました。
3,929 token入力ではKLが2.19%増加し、英語混入も残っているため、長文品質の回復は未確認です。
全10層を置換した状態で最終層だけを更新するAと全層を更新するBの
[補正比較](doc/recovery-10qsa-ab-20261211.md)は、12月11日15:05 JSTに評価まで完了しました。
各64 step・同じ90,440 tokensをGPU 0/3で並列実行し、全体で約3時間24分。
未学習16会話の平均KLはAが0.61%、Bが9.28%低下しました。
Bは固定短文4入力でも9.75%改善しましたが、固定3,929 token入力では5.92%悪化。
算術・順序指定の誤りと英語混入は両条件で残り、長文・対話品質の回復は未確認です。
`run_recovery.py --trainable-layers 39`で更新層を限定できます。省略時は全置換層を更新します。

12月12日の[全層補正Bの状態保持対話](doc/casual-dialogue-20261212.md)では、
temperature=1・BF16・3 GPUで2ターン目から`collaborative`の連打を確認しました。
最大126連続、一時回復後も10・11ターン目に別の語で再発したため12ターンで終了。
入力489＋生成3,283＝3,772 tokensで、予定した2万生成tokensには進めていません。
言語混在だけを停止理由にはしておらず、長文になる前の反復として記録しています。

## ブラウザで対話

```bash
just chat --device 0,1,2
```

`http://<このマシンのIP>:7860`で対話できます。
上記はGPU 0/1/2へ1モデルを分割し、BF16でexpertのGPU常駐を優先します。
待受は`0.0.0.0:7860`、全層補正Bだけを読み込みます。
引数なしの`just chat`は従来の単一GPU・FP32・CPU offloadです。
モデルは起動時に1つ選び、画面内では切り替えません。

```bash
# 最終層補正Aだけを読み込む
just chat --run-name recovery-10qsa-last-64step-20261211-a
# 補正前の全10層LogKV / 元モデル（それぞれ単独で起動）
just chat --model initial
just chat --model base
```

思考と回答をストリーム表示し、会話ごとに状態を保持して新しい入力だけを処理します。
入力・履歴の固定token上限はなく、生成上限は各ターン512 tokens（思考込み）。
Reasoning effortの変更は「新しい会話」から。モデル変更はCtrl+Cで終了して再起動します。

`just chat --device cuda:1 --port 7861 --max-new-tokens 2048`で指定を変更できます。
指定したGPU群で1応答ずつ生成します。ポートの二重使用は重み読み込み前に検出します。
詳細・停止/リセット動作・検証結果は
[WebUIの使い方](doc/chat-webui-20261211.md)と
[マルチGPU・BF16の設定](doc/multigpu-chat-20261211.md)を参照してください。

[推論の性能調査](doc/inference-profile-20261211.md)では、expert重みの型変換・転送が
主なボトルネックでした。`--expert-cache-gib 12`は短文生成で約1.5倍になりましたが、
入力処理には改善がなく、VRAM割当は約8 GiB増えます。
転送後にGPU側でFP32化する検証用の試作は、4 GiB cacheのまま生成約1.85倍を確認しました。
転送方式の試作は通常経路へ適用していません。
その後、3 GPU・BF16・全expert常駐で生成約4.42 tokens/sを確認しました。
再現用の旧offload計測は`scripts/profile_chat_inference.py`です。

## セットアップ

```bash
cd /home/myxy/qwen4-logkv
# 初回のみ .env.example を .env にコピーする。このマシンでは作成済み。
./scripts/uv.sh sync --locked
./scripts/uv.sh run --locked qwen4-logkv prepare-storage
./scripts/uv.sh run --locked qwen4-logkv doctor
# metadata/tokenizerのみ取得。重みのダウンロードは行わない。
./scripts/uv.sh run --locked qwen4-logkv download-metadata
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/uv.sh run --locked pytest -q
```

`.env` は信頼できるローカル設定としてシェルから読み込むため、秘密情報とともにGit管理外です。
uv実行前に設定を読み、継承されたHF/uvパスより優先します。直接 `uv` を実行せずラッパーを使います。

## 保存先

ソース: `/home/myxy/qwen4-logkv`。大容量ファイル: `/mnt/raid0/qwen4-logkv`。

| ディレクトリ（DATA_DIR以下） | 用途 |
|---|---|
| `models/`, `datasets/` | 固定revisionのモデル、独自tokenizerによるデータ |
| `checkpoints/`, `experiments/`, `logs/` | 学習状態、生成記録、検証ログ |
| `cache/` | Hugging Face、torch、tiktoken、uv等のキャッシュ |
| `venvs/py312/`, `python/`, `tmp/` | 仮想環境、uv管理Python、一時ファイル |

`.venv` はRAID上の環境へのリンクです。既存llm-jpの環境・キャッシュ・成果物は変更しません。
モデルの取得手順と検証結果は [初期検証記録](doc/setup-validation-20261207.md)、
研究方針は [引き継ぎ書](doc/handoff-20261207.md) を参照してください。

2026-12-14に全10層のQSA教師特徴、再開用のブロック境界状態、試験・計測用の中間状態を削除し、
約3.13 TiBを解放しました。抽出記録のJSONは `logs/qsa-cleanup-20261214-01/metadata/` に
元の `datasets/` と同じ階層で保存しています。元のSFT会話、補正用データ、チェックポイントは残っています。
既存のチャットはそのまま使えます。過去の実験記録にある単層蒸留を再開するには教師特徴の再抽出が必要です。

## 訓練の停止・再開とTensorBoard

単層のQ/K/V/Oをフルパラメータ更新する訓練CLIへ `TrainingRun` を接続しています。
FFN・routerは更新しません。既定は通算1 epoch、時間制限なし。
重み取得、データ形式、教師cache作成、学習条件と制限は
[段階1の蒸留手順](doc/stage1-distillation-20261207.md) を参照してください。
公開SFTから1万件を準備・抽出する実行条件は [1万件の特徴抽出](doc/extraction-10k-20261207.md)。
次のQSA（layer 7）用の抽出条件と進捗確認は [layer 7の特徴抽出](doc/extraction-qsa7-20261208.md)。
続くlayer 11の準備・実行条件は [layer 11の特徴抽出](doc/extraction-qsa11-20261208.md)。
次層へ進む前の再計算・中間I/Oの調査と改善案は
[特徴抽出の効率調査](doc/extraction-efficiency-20261208.md) を参照してください。
複数QSAの一括抽出・ブロック境界からの再開・数層のGPU内処理を実装しました。
新CLIとlayer 15の抽出条件は [層グループ単位の特徴抽出](doc/extraction-grouped-20261208.md) を参照してください。
layer 15の1万件抽出と全件監査は約5時間30分で完了。同文書に完了結果と蒸留コマンドを記録しています。
次のlayer 19は保存済み状態から続行します。[layer 19の抽出条件・進捗確認](doc/extraction-qsa19-20261209.md)を参照してください。
layer 19も全件監査まで約2時間24分で完了し、同文書に蒸留コマンドを追記しました。
次の第6 QSA（layer 23）は保存済みlayer 19状態から続行します。
[layer 23の抽出条件・進捗確認](doc/extraction-qsa23-20261209.md)を参照してください。
layer 23も全件監査まで約2時間25分で完了し、同文書に蒸留コマンドを追記しました。
続く第7 QSA（layer 27）は保存済みlayer 23状態から抽出します。
[layer 27の抽出条件・進捗確認](doc/extraction-qsa27-20261210.md)を参照してください。
layer 27も全件監査まで約2時間24分で完了し、同文書に蒸留コマンドを追記しました。
続く第8 QSA（layer 31）は保存済みlayer 27状態から抽出します。
[layer 31の抽出条件・進捗確認](doc/extraction-qsa31-20261210.md)を参照してください。
layer 31も全件監査まで約2時間28分で完了し、同文書に蒸留コマンドを追記しました。
続く第9 QSA（layer 35）は保存済みlayer 31状態から抽出します。
[layer 35の抽出条件・進捗確認](doc/extraction-qsa35-20261210.md)を参照してください。
layer 35も全件監査まで約2時間28分で完了し、同文書に蒸留コマンドを追記しました。
最後の第10 QSA（layer 39）は保存済みlayer 35状態から抽出します。
[layer 39の抽出条件・進捗確認](doc/extraction-qsa39-20261210.md)を参照してください。
layer 39も12月11日02:12 JSTに全件監査まで約2時間30分で完了しました。
同文書に `distill-qsa39-10k-20261211` の蒸留コマンドを追記しています。

```bash
just weights  # 固定revisionの重み取得と全shardのSHA-256検証
./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input examples/multiturn-smoke.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 \
  --layer 3 --device cuda:0 --validation-fraction 0
./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name qsa3-smoke-20261207 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa3-smoke-20261207 --device cuda:0
```

```bash
just save-and-exit             # 実行中のrunが1つなら自動選択
just save-and-exit RUN_NAME    # 複数runがある場合に対象を指定
just tensorboard              # 0.0.0.0:6006で待ち受け
just tensorboard 6007          # ポート変更
just tensorboard 6006 127.0.0.1 # 待ち受けアドレスを変更
```

停止コマンドは要求を送信し、対応した訓練ループがoptimizer step境界でcheckpointを保存して終了します。
コマンドの成功は保存完了の通知ではありません。実行中のrunがなければエラーになり、
次の訓練を誤って停止させる要求は作りません。
再開は同じコマンドへ `--resume latest` を追加します。
最新2 checkpointを保持し、`--max-checkpoints N` で変更できます。

TensorBoardログは `logs/RUN_NAME/tensorboard/`、checkpointは `checkpoints/RUN_NAME/`。
どちらもDATA_DIR以下です。再開後も同じrun・通算stepで記録し、最新checkpointより後の
未保存stepのイベントは表示から除外します。
外部マシンからは `http://<訓練マシンのIPアドレス>:6006` で閲覧できます。
主要指標のタグと訓練ループへの接続方法は [訓練共通機能](doc/training-runtime-20261207.md) を参照してください。

## 段階1 checkpointの全モデル検証

結果と検証範囲は [2026-12-08の検証記録](doc/stage1-validation-20261208.md) を参照してください。
layer 7とlayer 3＋7の同時置換については [第2 QSAの検証記録](doc/stage2-validation-20261208.md) を参照してください。
layer 11とlayer 3＋7＋11の同時置換については [第3 QSAの検証記録](doc/stage3-validation-20261208.md) を参照してください。
layer 15とlayer 3＋7＋11＋15の同時置換については [第4 QSAの検証記録](doc/stage4-validation-20261209.md) を参照してください。
layer 19と5 QSAの同時置換については [第5 QSAの検証記録](doc/stage5-validation-20261209.md) を参照してください。
layer 23と6 QSAの同時置換については [第6 QSAの検証記録](doc/stage6-validation-20261210.md) を参照してください。
layer 27と7 QSAの同時置換については [第7 QSAの検証記録](doc/stage7-validation-20261210.md) を参照してください。
layer 31と8 QSAの同時置換については [第8 QSAの検証記録](doc/stage8-validation-20261210.md) を参照してください。
layer 35と9 QSAの同時置換については [第9 QSAの検証記録](doc/stage9-validation-20261210.md) を参照してください。
単層の相対MSEは74.72%低下しましたが、9層構成のKLは8層より短文平均で22.55%、
3,929 token入力で41.39%増加しました。9層の短い4応答に同語連打・英語混入はありませんでした。
最後のlayer 39と全10 QSAの同時置換については [全10 QSAの検証記録](doc/stage10-validation-20261211.md) を参照してください。
layer 39単独の相対MSEは70.90%低下しましたが、9層→10層でKLは短文平均91.23%、
3,929 token入力18.86%増加しました。全10層の短い4課題は2/4で、算術誤答・色の順序違反と
英語混入を観測しました。長い同語連打はありませんでしたが、長期対話の安定性は未検証です。

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/uv.sh run --locked python scripts/validate_full_model.py \
  --checkpoint /mnt/raid0/qwen4-logkv/checkpoints/distill-qsa3-10k-20261207/step-000009498 \
  --data /mnt/raid0/qwen4-logkv/logs/qsa-cleanup-20261214-01/metadata/qsa3-sft-10k-4096-20261207 \
  --output /mnt/raid0/qwen4-logkv/logs/full-validation-NEW_NAME
```

この例では保存した `manifest.json` と元のSFT会話を使います。単層のMSEも測る場合は
教師特徴を再抽出し、その出力先を `--data` に指定して `--local-validation` を追加します。
新しい出力先を指定します。元モデル・未学習LogKV・蒸留済みLogKVの3条件で、
同じ入力の最終logit、実際のtop-k routing、短い日本語応答を比較します。
対象は最初のQSA（0始まりlayer 3）のみ。教師routingを強制しません。
FP32、GPU 1台、CPU側のexpert重みとGPU上の6 GiB LRU cacheを使う検証専用実装です。
CPU RAMにも余裕が必要です。`--expert-cache-gib` でGPU cache量を調節できます。
生成はgreedy、reasoning effort off、1応答96 tokenまで。短い会話の各ターンは公式templateで
再構築し、各応答内の生成にはcacheを使います。チャットサーバ用の永続session実装ではありません。
残り9 QSAのKV cacheは系列長に比例するため、この段階を無制限contextモデルとは扱いません。

次のQSAを蒸留した後は、その層のcheckpoint/dataを指定すると対象層が自動選択されます。
さらに `--previous-checkpoint CHECKPOINT` で前の層の学習済みcheckpointを指定すると、
「前の層だけ置換」と「両方を置換」の比較が加わります（複数指定可）。
`--long-prefix-examples 1` はvalidationから3584〜4096 tokenの完全なマルチターン会話を
source順で1件追加します。実際の生徒routingで評価し、過去の層は各条件に応じて復元します。

## 出典と範囲

LogKVコアは [UPSTREAM.json](UPSTREAM.json) に記録した参照元の無改変コピーです。
テストのimport先のみ変更し、独立FP64参照・分割prefill・逐次生成・勾配の検証を維持します。
実行時にRecursiveCompressorやllm-jp-logkv作業ツリーへ依存しません。
Qwen4のモデル仕様は [MODEL.json](MODEL.json) に出典を固定します。
コードは [MIT](LICENSE)。モデルとtokenizerのライセンスは固定revisionのLICENSEを参照してください。
