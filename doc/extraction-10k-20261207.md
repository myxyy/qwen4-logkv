# QSA layer 3・1万件の特徴抽出（2026-12-07）

ユーザーの「1万件で特徴抽出」の指示に基づく実行。
RTX 3090 GPU 0×1、BF16、最初のQSA（0始まりlayer 3）、最大4096 token。
特徴抽出のみを行い、optimizerによる学習は起動しない。

## 入力

既存RAID上の公開SFT原文を読み、Qwen4の公式tokenizer/templateで新規作成する。
旧llm-jpのtoken IDsや訓練cacheは再利用しない。
元データ: `llm-jp/llm-jp-4.1-thinking-sft-data`、固定revision
`cb4210190af6a0000fd91cb5bb8361ad6d6ade01`。

- `llmjp_magpie_sft_v1.0`、`logical_math_coding_wizard8x22b`、`llmjp_extraction_wiki_ja_v0.3`
- 各 `reasoning_low` / `reasoning_medium` / `reasoning_high` の全shardから候補を無作為抽出。
- 9区分に均等配分（最初のみ1112件、残り1111件）。seed=20261207。
- 区分ごとに最大20,000候補を無作為抽出し、無作為順でフィルタ後、必要数を採用。
- 完全な全会話・各ターンのanalysisを保持。Qwen換算64〜4096 token、切り詰めなし。
- tool、非テキスト、未知channel、不完全・非交互の会話は除外。
- 同じ先頭user本文は全区分を通して重複除外。train/validationもそのhashで固定分割。
- Qwen公式の対応値はlow/high/xhigh/offでmediumはないため、入力effortは
  low→low、medium/high→high。元のsplit/effortはprovenanceに保持する。
  元のLLM-jp model identity、日付、
  Harmony channel設定はQwenプロンプトへ注入せず、provenanceに保存する。
  テキストのsystem指示は保持する。
- 1万件には約5%のvalidationを含む。ターン数・token数・実際の配分はmanifestで確認する。

## コマンド

```bash
./scripts/uv.sh run --locked python scripts/prepare_sft_conversations.py \
  --source /mnt/raid0/llm-jp-logkv/datasets/llm-jp-4.1-thinking-sft-data/cb4210190af6a0000fd91cb5bb8361ad6d6ade01 \
  --output /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2 \
  --samples 10000 --max-length 4096 --seed 20261207

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  ./scripts/uv.sh run --locked python scripts/cache_teacher_states.py \
  --input /mnt/raid0/qwen4-logkv/datasets/sft-conversations-10k-20261207-v2/conversations.jsonl \
  --output /mnt/raid0/qwen4-logkv/datasets/qsa3-sft-10k-4096-20261207 \
  --layer 3 --device cuda:0 --precision bf16 --max-length 4096 --validation-fraction 0.05
```

上記の出力先は既存であれば上書きしない。抽出途中の再開は未対応。
実行ログとjob状態は `/mnt/raid0/qwen4-logkv/logs/extract-qsa3-10k-20261207/`。
特徴cacheの `progress.json` にembedding／処理層と件数を50例ごとに記録する。
正常終了時に `manifest.json` を確定し、`incomplete.json` を除去する。
完了監査は全10,000例のファイルSHA・shape・有限値・件数・分割を検査して結果を保存する。

## 検証

準備処理の会話・analysis保持、effort不整合拒否、元行番号、seed再現性、9区分選定を検証。
既存のAttention・保存再開テストを含めCPU **200 passed**。
初期見積もりは約4〜6時間だが、実際の系列長とI/Oで変わる。
計測根拠: `logs/extraction-estimate-20261207/estimate.json`。
最終的な件数・容量・実行時間はjob状態と各manifestを正とする。
初回選定はQwenの非対応effort `medium` を検出して中断。特徴抽出はまだ起動しておらず、
不完全な選定ディレクトリと `prepare.log` を保存したうえで、対応を修正してv2へ再選定する。
