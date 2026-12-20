# Qwen4 LogKV WebUI（2026-12-11）

同日追記: `just chat --device 0,1,2`で1モデルを複数GPUへ分割し、BF16でexpertの
GPU常駐を優先できる。[マルチGPU・BF16推論](multigpu-chat-20261211.md)を参照。
以下の単一GPU・FP32 offloadは、引数なしの`just chat`で引き続き使用できる。

チェックポイントを読み込み、ブラウザで対話するローカルWebUIを実装した。
起動時に元モデル、全10 QSAの補正前、全層補正B、最終層補正Aから1つを選ぶ。
既定はBのみ。CPUへ置いたexpert重みを必要に応じてGPUへ転送する既存のFP32推論を使う。
モデルの既知の誤答・英語混入は残っており、このWebUIの動作確認は品質回復の評価ではない。

## 起動

```bash
cd /home/myxy/qwen4-logkv
just chat
```

既定は `0.0.0.0:7860`、GPU 0。起動したマシンでは `http://127.0.0.1:7860`、
同じLAN内の別端末では `http://<サーバーのLAN内IPアドレス>:7860` で接続できる。
手動起動したサーバの終了は端末でCtrl+C。

`just chat`は次のコマンドに相当する。

```bash
./scripts/uv.sh run --locked python scripts/chat_server.py \
  --run-name recovery-10qsa-all-64step-20261211-a \
  --model recovered \
  --device cuda:0 --host 0.0.0.0 --port 7860
```

指定runの最新の完了checkpointを読み込む。今回は両条件ともstep 64。
元の単層checkpoint群は補正checkpointのsignatureから解決し、hashとモデルrevisionを検査する。
`--model recovered`は補正済み、`initial`はそのrunの補正前LogKV構成、`base`はnative Qwen4。
`base`はcheckpointを読み込まず、`--run-name` / `--checkpoint`を使用しない。
`--compare-run`は廃止した。画面内でのモデル切替はなく、変更する場合はサーバを再起動する。
選択していないAttention bankは構築しない。補正モデルでは各ブロックの読込時に
元QSAを置き換えて解放し、補正前・他runのアダプターをGPUに残さない。
比較用評価スクリプトの複数bank機能は従来通り使用できる。
WebUIは選択したGPU群で1応答ずつ生成する。他のタブで生成中の場合は、その終了後に再送する。

```bash
# 別のGPU/ポート、各ターン最大2048生成tokens
just chat --device cuda:1 --port 7861 --max-new-tokens 2048

# 全層補正Bの特定stepだけ読み込む
./scripts/uv.sh run --locked python scripts/chat_server.py \
  --run-name recovery-10qsa-all-64step-20261211-a --checkpoint step-000000064

# 最終層補正Aだけ読み込む
just chat --run-name recovery-10qsa-last-64step-20261211-a

# 補正前の全10層LogKV、または元モデル（それぞれ単独で起動）
just chat --model initial
just chat --model base

# localhostだけで待ち受ける場合
just chat --host 127.0.0.1
```

認証のないローカル/LAN用サーバ。GPU番号は `CUDA_VISIBLE_DEVICES` から見た番号。
実験時のような6時間タイマーはWebUIには設定していない。
同じポートで再起動すると、重み読込やCUDA初期化より前にエラーで終了する。
別ポートのサーバを並列起動する場合は、空いている別GPUも指定する。

## 画面と会話状態

- 生成をストリーム表示し、思考部分・回答・特殊tokenを含む生出力を別々に確認できる。
- Reasoning effortは公式Qwen4の `off / low / high / xhigh`。既定は`off`。
  公式tokenizerがsystem指示と`<think>`境界を構成する。`medium`はQwen4公式の選択肢にない。
- Temperature 0はgreedy。Temperature、top-p、生成上限はターンごとに変更可能。
- モデルは起動時に固定して画面上部に表示する。Reasoning effortの変更には「新しい会話」を押す。
- Enterで送信、Shift+Enterで改行。2ターン目以降も送信時に末尾へスクロールする。
  生成中に上へスクロールした場合は過去の発言を読める。
- ブラウザの会話ごとにLogKV/GDN/PLE状態を分離し、思考を含む生成履歴を保持する。
  次のターンには新しいuser入力だけを追加し、過去の会話を再prefillしない。
- 「新しい会話」、ページ再読込/離脱、無操作30分で状態を解放する。
  同時保持は既定4会話。`--session-ttl` / `--max-sessions`で変更可能。
- 生成文と入力文は画面でプレーンテキストとして表示し、HTMLとして実行しない。
  会話本文のディスク保存は行わない。起動条件・checkpoint来歴だけをLOG_DIRへ保存する。

入力や履歴の固定token上限は設けていない。`--prefill-chunk-size`（既定128）は
1回の処理単位であり、入力を切り捨てる上限ではない。元モデルを選んだ場合はnative QSAの
KV cacheが会話長に応じて増える。全10層以外の補正runを使った場合も未置換QSAは残る。

`--max-new-tokens`は**各ターンの生成上限**で、思考とEOSを含む。既定512。
画面ではその範囲内の値を選べる。停止要求は現在のモデル呼び出しの終了後に処理するため、
prefillや生成の途中ですぐには停止しない場合がある。

状態はターン開始時に分岐コピーして更新する。入力読込途中の停止や例外・通信切断では
直前までの状態を変更しない。入力を最後まで読んだ後の停止/生成上限では、
途中までの思考と応答を保持し、思考/assistant境界を閉じて次の質問へ進める。
自然終了時も公式のpast-turn境界である`<|im_end|>\n`を状態へ追加する。
終端の送信成功後に会話状態を反映し、turn番号で重複送信や古いブラウザ状態を検出する。

表示例の`41+3 tokens`は新規入力41＋生成3。`tok/s`は生成部分のtoken数/時間で、
入力読込時間を除く。状態累計には会話境界や中断時に補った閉じtokenも含む。

## 初版の検証（複数モデル切替版）

- CPUテスト **251 passed**（既知のsearchsorted警告1件）。
  native QSA/GDN/PLE/LogKVを含むcacheの分岐・不変、複数補正bankの切替、
  状態とモデルの組合せ拒否、停止・切断時のrollback、sessionの分離/期限/上限、
  HTTP streaming、古いturn番号や不正入力の拒否を確認した。
- 固定revisionの公式tokenizerで全4 effortを確認。
  過去の会話を公式templateで符号化した列＋新規入力列が、全履歴の公式符号化と一致。
  本文中の`<think>`等は実際の制御tokenとして扱わない。
- 実重みで4モデル×2ターン＝8ターンのHTTP streamingがEOS終了。
  初回41入力tokens→状態45、2回目は新しい22入力tokensだけを読み、状態71へ進んだ。
  元モデルの回答は`45`→`46`、補正前/A/Bは`42`→`18`。後者の誤答をUIの成功で隠さない。
- Bのlow effortで生成中の停止と次ターンの続行も確認した。
  部分思考を保持して境界を閉じ、次の入力へ継続した（追加2ターン）。
- Chromiumで表示用応答を使った2ターン目の自動スクロール、モデル/effortの固定とリセット、
  思考表示、生出力、HTML文字列の無害な表示、390px幅での横はみ出しなしを確認。
- 実モデルにつないだブラウザでもBの2ターンを送信し、入力/出力/状態累計表示を確認。

この短い確認で、長期生成の安定性やマルチターンの回答品質が保証されるわけではない。
初版のCPU expert offloadで確認した短文例は初回入力〜終了で約16〜17秒、
2ターン目は約12秒だった。GPUメモリ使用量はこの構成で約16.3 GiB（nvidia-smiによる観測）。

実装commit: `ddb1c01`。実重み確認ログ・画面・ブラウザ検査は
`/mnt/raid0/qwen4-logkv/logs/chat-webui-20261211/`。
`smoke-http-results.json` / `smoke-http-completed.json`、`browser-smoke.json`、
`browser-live.json`と各スクリーンショットを保持する。
起動manifestは `logs/chat-20261211T152650-376423.json`。
実装はllm-jp版のHTTP/session/UI設計を参考にしたが、Qwen4公式token境界で実装し、
他repoのコード・作業treeには実行時依存しない。LogKVコアは変更していない。

## 単一モデル化とOOM対応（同日追記）

ユーザーから`just chat`の起動時OOMの報告があった。調査時には前回の検証用サーバー
（PID 3412167）がGPU 0で16,656 MiBを占有し、ポート7860で動作を継続していた。
この状態での二重起動が有力原因。ユーザー端末のOOM traceback自体は取得していない。
初版はポート確保が全重み読込の後だったため、二重起動時に先にVRAMが不足し得た。
旧検証サーバーを停止したうえで、以下を修正・確認した。

- `FullTextInference(single_mode=...)`は選択モデルのAttentionだけを構築し、
  元QSA・補正前・他の補正runを比較用に保持しない。補正重みを直接ロードする。
  checkpointはCPU mmapで読み、推論に不要なoptimizerのtensorを実メモリへ読み込まない。
  revision・hash・初期checkpoint来歴の検証は維持する。
- WebUIはポートを確保してから重みを読む。同ポートへの`just chat`は約0.15秒で
  `No model was loaded`を伴うエラーとなり、重み読込へ進まなかった。
- CPU **258 passed**、既知のsearchsorted警告1件。
  元モデル・補正前・補正済みで従来の比較経路と一括/分割logitsが完全一致（小型FP32）。
  登録パラメータが実際の実行ブロックだけに属すること、未選択checkpoint重みの非ロード、
  起動後のモデル変更拒否、読込失敗時のポート解放も確認した。
- RTX 3090 / GPU 0で既定B（FP32、expert cache 4 GiB）を単独起動。
  起動完了直後のGPU全体使用量は9,191 MiB、実ブラウザで2ターン生成後は13,419 MiB、
  サーバープロセス単体は13,396 MiB（約13.1 GiB）。旧サーバーの16,656 MiBから
  約3.2 GiB減少した。`nvidia-smi`観測値であり、長期対話の上限値ではない。
- 実ブラウザ2ターンは`41+3 tokens / 状態45`、`22+3 tokens / 状態71`でEOS終了。
  回答は初版と同じ`42`→`18`で、今回の変更は品質の修正ではない。
  表示用応答で2ターン目のscroll、effort固定/リセット、思考・生出力、
  HTML文字列の安全な表示、390px幅も確認した。

修正検証後は一時サーバーも停止した。自動起動中のWebUIはなく、ユーザーが`just chat`で
起動できる。今回の記録は `/mnt/raid0/qwen4-logkv/logs/chat-single-model-fix-20261211/`。
`before.json` / `launch.json` / `startup.json` / `duplicate-port.json` / `memory.json` /
`pytest.log` / `browser-smoke.json` / `browser-live.json` / `stopped.json`と画面を保存した。
