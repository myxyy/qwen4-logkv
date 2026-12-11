# Qwen4 LogKV WebUI（2026-12-11）

チェックポイントを読み込み、ブラウザで対話するローカルWebUIを実装した。
元モデル、全10 QSAの補正前、全層補正B、最終層補正Aを同じ画面から選べる。
初期選択はB。CPUへ置いたexpert重みを必要に応じてGPUへ転送する既存のFP32推論を使う。
モデルの既知の誤答・英語混入は残っており、このWebUIの動作確認は品質回復の評価ではない。

## 起動

```bash
cd /home/myxy/qwen4-logkv
just chat
```

既定は `0.0.0.0:7860`、GPU 0。今回のサーバは起動済みで、同じLAN内から
`http://192.168.50.32:7860` で接続できる。同じポートで二重に起動しない。
手動起動したサーバの終了は端末でCtrl+C。

`just chat`は次のコマンドに相当する。

```bash
./scripts/uv.sh run --locked python scripts/chat_server.py \
  --run-name recovery-10qsa-all-64step-20261211-a \
  --compare-run recovery-10qsa-last-64step-20261211-a \
  --device cuda:0 --host 0.0.0.0 --port 7860
```

各runの最新の完了checkpointを読み込む。今回は両条件ともstep 64。
元の単層checkpoint群は補正checkpointのsignatureから解決し、hashとモデルrevisionを検査する。
`--compare-run`は省略可能で、追加する場合は同じ初期checkpoint構成の補正runに限る。
現在のWebUIは単一GPUで1応答ずつ生成する。他のタブで生成中の場合は、その終了後に再送する。

```bash
# 別のGPU/ポート、各ターン最大2048生成tokens
just chat --device cuda:1 --port 7861 --max-new-tokens 2048

# 1つの補正runだけ読み込む（元モデル・補正前も選択可能）
./scripts/uv.sh run --locked python scripts/chat_server.py \
  --run-name recovery-10qsa-all-64step-20261211-a --checkpoint step-000000064

# localhostだけで待ち受ける場合
just chat --host 127.0.0.1
```

認証のないローカル/LAN用サーバ。GPU番号は `CUDA_VISIBLE_DEVICES` から見た番号。
実験時のような6時間タイマーはWebUIには設定していない。

## 画面と会話状態

- 生成をストリーム表示し、思考部分・回答・特殊tokenを含む生出力を別々に確認できる。
- Reasoning effortは公式Qwen4の `off / low / high / xhigh`。既定は`off`。
  公式tokenizerがsystem指示と`<think>`境界を構成する。`medium`はQwen4公式の選択肢にない。
- Temperature 0はgreedy。Temperature、top-p、生成上限はターンごとに変更可能。
- モデルとReasoning effortは会話中に固定。変更するには「新しい会話」を押す。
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

## 検証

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
現在のCPU expert offloadでは生成速度は低く、確認した短文例は初回入力〜終了で約16〜17秒、
2ターン目は約12秒だった。GPUメモリ使用量はこの構成で約16.3 GiB（nvidia-smiによる観測）。

実装commit: `ddb1c01`。実重み確認ログ・画面・ブラウザ検査は
`/mnt/raid0/qwen4-logkv/logs/chat-webui-20261211/`。
`smoke-http-results.json` / `smoke-http-completed.json`、`browser-smoke.json`、
`browser-live.json`と各スクリーンショットを保持する。
起動manifestは `logs/chat-20261211T152650-376423.json`。
実装はllm-jp版のHTTP/session/UI設計を参考にしたが、Qwen4公式token境界で実装し、
他repoのコード・作業treeには実行時依存しない。LogKVコアは変更していない。
