# 層グループ単位の教師特徴抽出

`cache_teacher_states.py --layers ...` は、複数QSAを1回の教師処理で採取し、
完全なブロック出力を次回の再開用に保存する。旧 `--layer` の形式と挙動も残す。
固定された元教師を使い、以前の蒸留済みLogKV層は挿入しない。

## CLIと保存形式

- `--layers 15` または `--layers 15 19 23 27 31 35 39`: 抽出対象の0始まりQSA番号。
- `--layer-group-size 4`: 一度にGPUへ載せる全ブロック数。既定4。
  会話の途中状態をGPUに保持してグループを通し、境界だけCPU/ディスクへ戻す。
- `--resume-boundary PATH`: 前回の完成済みブロック境界。必ず新しい `--output` を指定。
  教師revision・入力hash・tokenize条件・dtype・実装hash等が一致しない再開は拒否する。

`OUTPUT/layer-0015/` 等は従来と同じAttention cache v1。
訓練・全モデル検証の `--data` にはこの**子ディレクトリ**を指定する。
`hidden_states/target/cos/sin`、source行・token hash・split・reasoning・turn数等を保持する。

`OUTPUT/boundaries/after-0015/` 等には、MoEと残差注入後の4-stream全状態とinput IDsを保存。
最終対象QSAでも全ブロックを実行するため、旧方式の最終Attentionだけの抽出より仕事は増えるが、
次回はこの後の層から再開できる。1万件では状態本体約261 GiB。

全件の状態保存・有限値/shape/token検査・hash取得が終わってから、完成manifestを持つ境界を
公開する。`latest-boundary.json` が最後に公開した境界を示す。
この起動内で作った古い境界だけを、新しい境界の公開後に削除する。
別の起動から指定された再開元は削除しない。グループ途中で停止・失敗した場合は
`.pending` と不完全な特徴を残し、最後に公開済みの境界から新しい出力先へ再開する。
同じ出力先への再実行・上書き・途中層への巻き戻しは拒否する。
初回グループ完了前には再開用境界はない。
実行中は古い境界が整理されるので、境界からの再開は元の抽出プロセスの終了・停止後に行う。

これは全会話を丸ごと各層へ通す**オフライン抽出**の再開であり、生成用のKV/recurrent cacheの
保存ではない。新しい層は新しいcacheを使って各会話の全tokenを処理する。

## 今回のlayer 15

ユーザーは「まずlayer 15まで抽出」を選択。1万件の同じコーパス、最大4096 token、
GPU 0×1、BF16、8ブロック常駐で抽出し、layer 15の全ブロック出力を残す。
既定の4ブロックに加えて8ブロックでも64会話を検証し、VRAMに余裕がある設定を選んだ。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa15-grouped-10k-4096-20261208 \
  --layers 15 --layer-group-size 8 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05
```

上記はcoordinatorから起動するコマンド。同じ出力先に二重起動しない。
進捗・終了判定は `/mnt/raid0/qwen4-logkv/logs/extract-qsa15-10k-20261208/job-status.json`。
`phase=completed` は、抽出に加え全特徴と最終ブロック境界の監査も完了した状態を表す。
`extraction.log` と出力先の `progress.json` にグループ番号・件数・経過秒を記録する。
訓練の自動起動はしない。

次回layer 19の再開例（今回の抽出完了後。未起動）:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa19-grouped-10k-4096-NEW \
  --layers 19 --layer-group-size 4 --device cuda:0 --precision bf16 \
  --max-length 4096 --max-samples 10000 --validation-fraction 0.05 \
  --resume-boundary /mnt/raid0/qwen4-logkv/datasets/qsa15-grouped-10k-4096-20261208/boundaries/after-0015
```

複数層を先に採取する場合は `--layers 19 23 ...` とする。
今回の1万件抽出はlayer 15のみで、それ以降の実行は含めない。

## 検証

CPU回帰: **217 passed**、既知のnative searchsorted警告1件。
結果は `pytest.log`、追加の境界検査結果は `pytest-boundary-extra.log` に保存。
新規12ケースで、複数層採取の旧方式との完全一致、訓練cache互換、別group sizeでの境界再開、
再開元保存、破損状態/manifest・incomplete・source/dtype違い・巻き戻し拒否、
shape・非有限値・token不一致の拒否、途中失敗後の最後の完成境界からの再開を確認。
実モデルの検証と所要時間見積もりは同じログディレクトリに保存する。

元コーパスの長さ分位点から64会話・109,928 tokens（68〜4095 token）を選択した。
4層常駐でlayer 3/7/11/15を同時採取し、layer 3/7/11は既存cacheと64件ずつ全tensorが
bitwise一致。全256特徴ファイルとlayer 15の全64ブロック状態をhash/shape/finite/BF16等で検査。
8層常駐でもlayer 15の全64特徴と全64ブロック状態が4層設定とbitwise一致した。

8層設定の抽出は約120.5秒、最大allocated VRAM約15.49 GiB。
4層設定は約152.5秒だが、こちらは3/7/11の特徴も保存するため、純粋なgroup sizeの速度比較ではない。
本番と同じ8層・layer 15のみの設定を、全17,123,000 tokensに比例換算すると18,768秒（5.21時間）。
監査25分・I/O変動1時間を加えた準備時の見積もりは23,868秒（6.63時間）、目安6〜7時間。
小標本とOS cacheからの見積もりであり、実際の終了時刻を保証するものではない。
8層smokeの前半はCPUでの4層smoke監査と重なっている。

`smoke-verification.json`、`smoke-group8-verification.json`、`estimate.json` に根拠を保存。
本実行はfeature 10,000件に加えて最終境界10,000件も監査する。
8時間未満の見込み・通常範囲のGPU 1台として、今回の抽出指示に基づき起動する。

## 本実行の開始

2026-12-08 22:43 JST、実装commit `098992f` でバックグラウンド起動した。
起動条件・ソースhash・入力manifest等は `launch.json`、今回の指示と範囲は
`authorization.json` に記録。開始確認時の状態は `phase=extracting`。
これは開始記録であり、全件の完了・品質確認は `job-status.json` と `verification.json` を正とする。

## 完了確認とlayer 15の蒸留（2026-12-09）

続いて実行したlayer 15の訓練も完了し、[単層・4層同時置換の検証](stage4-validation-20261209.md)を記録した。

2026-12-09 04:14 JSTに全件監査まで正常終了（exit code 0）。
抽出本体は18,255秒（約5時間4分）、監査等を含む全体は19,826秒（約5時間30分）。
準備時の6〜7時間の見積もりより短く完了した。最大allocated VRAMは約15.49 GiB。
改修前のlayer 15は実行していないため、旧方式との同条件での速度比較ではない。

- 特徴10,000件と最終ブロック状態10,000件のhash・shape・有限値・BF16等を監査済み。
- train 9,498 / validation 502、17,123,000 tokens、最小68・最大4095 token。
- 特徴144,679,174,000 bytes、再開用状態280,698,947,152 bytes。
- 特徴manifest SHA-256: `c9faaa86a2f97765c584f57bdb9092f38a8a43e687fecd94f5b0266548ec56b5`。
- 境界manifest SHA-256: `c4c9a3f6959cc94f83e75814e754da34ce31c073bf5aa8e9dd6d3656dd0a9cec`。

蒸留コマンド提示前に、監査結果とのmanifest hash一致、全20,000ファイルの存在・サイズ、
現在の入力・model config/weight index・ソース・uv.lockのhash、不完全マーカーがないこと、
過去のlayer 3 cacheと同じtoken・split・来歴であることを再確認した。
結果はログディレクトリの `pretrain-check-20261209.json`。
全tensorの再読み込み監査は繰り返していない。訓練開始時にも全特徴のhashを照合する。

以下はユーザーが起動する新規訓練。対象層はmanifestから自動選択される。
前回と同じFP32・学習率1e-5・relative MSE・chunk=4、1 epoch、時間制限なし。
今回のキャッシュは固定された元教師の状態であり、前の層のcheckpointは再開元に指定しない。

```bash
cd /home/myxy/qwen4-logkv
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/run_distillation.py \
  --run-name distill-qsa15-10k-20261209 \
  --data /mnt/raid0/qwen4-logkv/datasets/qsa15-grouped-10k-4096-20261208/layer-0015 \
  --device cuda:0 --precision fp32 --num-epochs 1 \
  --learning-rate 1e-5 --eval-every 500 --save-every 100 --max-checkpoints 2

just save-and-exit distill-qsa15-10k-20261209
just tensorboard
```

途中からの再開は訓練コマンドに `--resume latest` を追加する。
コマンド提示時点でrun名は未使用、GPUは全台空きで、こちらから訓練は起動していない。
今後の教師抽出は保存済み `boundaries/after-0015` を指定すればlayer 16から続行できる。
