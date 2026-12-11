# 全10 QSAの補正比較: 最終層のみ / 全層（2026-12-11）

**準備中**: ユーザーの指示でA/B双方の訓練を準備する。CPU検証233件が通過。
実重みで最長会話のVRAM・時間を測り、本runの学習量と所要時間を確定する。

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
両条件ともGPU 0×1、expert cache 2 GiBで1 step＋検証・保存を行う予定。
開始前に全GPUの空きとRAID空き約1.1 TiBを確認した。
本runの規模は資源検査後に確定する。

実験のログ・手順・見積もりは `logs/recovery-10qsa-ab-20261211/` に保存する。
