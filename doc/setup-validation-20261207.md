# 初期セットアップと検証（2026-12-07）

## 範囲

新規Gitリポジトリ `/home/myxy/qwen4-logkv` と独立したuv環境を整備した。
大容量成果物は `/mnt/raid0/qwen4-logkv`。既存llm-jpとRecursiveCompressorは変更しない。
Qwen4のLogKVアダプター、訓練、実重み推論はこのセットアップの対象外。

## 固定した出典

- モデル: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)
- revision: `849378c8db0d4537b7c6731738147378729d8920`（Hub APIで解決）。
- ライセンス: モデルカードはApache-2.0。取得したLICENSEも成果物に保存する。
- 元LogKV: RecursiveCompressor `02abb4f803ca85db5a01a17acc3394e8b44f8bb2`。
  llm-jp-logkv `c9923e78eb1914b63802ffca7487ed8e9df722b6` の取り込み済みコピーと
  UPSTREAM.jsonのhashが一致することを確認し、コア・LICENSEは無改変で移植した。
  2つのテストファイルはimport名だけ変更。独立FP64参照実装も含む。
- Python 3.12、PyTorch 2.11.0/CUDA 12.8、Transformers 5.26.0。
  PyTorchは既存LogKVで使用した版を維持し、Qwen4対応のTransformersを新環境に選択した。
  依存全体の版と配布物hashは `uv.lock` に固定する。

## 保存先とコマンド

`scripts/uv.sh` はrepoルートの `.env` を先に読み、uv環境・キャッシュ・一時ファイルを
RAIDへ向ける。Python側も同じ設定をHF/torch import前に読む。
CLIは絶対パス、ソースとデータの分離、DATA_DIR内への保存、固定model SHAを検証する。
`.env`、`.venv`、モデル重み等はGit管理外。

```bash
cd /home/myxy/qwen4-logkv
./scripts/uv.sh sync --locked
./scripts/uv.sh run --locked qwen4-logkv prepare-storage
./scripts/uv.sh run --locked qwen4-logkv doctor

# 固定revisionの設定・公式tokenizer・互換tokenizer・索引のみ取得する。
# safetensors重みは取得せず、取得ファイルのhash manifestを毎回新規作成する。
./scripts/uv.sh run --locked qwen4-logkv download-metadata

# 取得した公式Python tokenizerを固定revisionのローカルファイルから読み込む。
# trust_remote_code=Trueを使うが、検証時はHub通信を止める。
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/uv.sh run --locked python scripts/validate_metadata.py

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/uv.sh run --locked pytest -q
```

同等の `just setup` / `just doctor` / `just metadata` / `just validate-metadata` / `just test`
も定義した。モデル保存先は
`/mnt/raid0/qwen4-logkv/models/Qwen--Qwen4-35B-A3B/849378c8db0d4537b7c6731738147378729d8920/`。

## モデルについてmetadataから分かったこと

- 40層、30 Gated DeltaNet＋10 QSA、4残差stream、256 experts中8 routed＋shared expert。
- `generation_config.json` のEOSは `[248046, 248044]`。
  text configの単一EOS値だけで会話終了条件を決めず、公式の会話符号化も確認する。
- [公式tokenizer説明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)
  は、本文中の制御token風文字列と実際の制御tokenを区別する。
  Jinja互換版と文字列が一致してもtoken IDsが同一とは限らない。
- 重み索引の `total_size` は113,646,523,896 bytes（約113.65 GB／105.84 GiB）、33 shards。
  これは索引上の重みサイズで、推論VRAMの実測値ではない。
  元モデル重みをすべて1台へ載せる既存教師配置はそのまま使えない。

## 検証結果

- CPU回帰テスト: **177 passed**。LogKV参照・streaming・勾配と、環境設定・出典・
  保存先の検証。Qwen4変換のテストではない。
- `doctor`: Qwen4 config登録、RAID上の独立Python環境と保存先、metadata取得を確認。
- `pip check`: 依存の整合性を確認。
- 固定revisionからmetadata/tokenizer等21ファイルを取得し、SHA-256をmanifestとMODEL.jsonへ記録。
  `.safetensors` shardの取得はない。
- Hubオフライン・GPU非表示で公式AutoConfig/Qwen4Tokenizerをロード。
  日本語往復、user本文内の `<think>` が制御tokenにならないこと、
  `preserve_thinking` の有無で過去の思考が適切に保持／除外されることを確認。
- 初回tokenizerロードは `xgrammar` 不足で停止した。公式コードのメソッド内importを
  Transformersの動的依存検査が検出するため、`xgrammar==0.2.9` を追加し再実行は成功。
  公式tokenizerのコードは改変していない。

セットアップログは `/mnt/raid0/qwen4-logkv/logs/setup-20261207/`。
`uv-sync.log`、`uv-sync-xgrammar.log`、`pytest.log`、`doctor.json`、
`metadata-validation.json`、初回エラーと再試行stderrを保存した。
metadata取得時のmanifestはモデルディレクトリ内の
`metadata-manifest-20261207T061931Z-ac84a50f.json`。

## 次の作業

同日追記: 小規模Qwen4での教師特徴一致、QSA単層のLogKV変換・蒸留、保存再開を実装・検証した。
CPU回帰は196件、RTX 3090での4096 tokenのAttention寸法smokeも通過。
詳細と現状の制限は [段階1の蒸留](stage1-distillation-20261207.md) を参照。
実重みのAttention単層でも4096 token・3 stepの学習を確認した（入力はランダム）。
FP32の一括／分割比較は通過し、BF16では少数の許容差超過を記録した。
全重みは取得中で、次は取得・検証完了後に実会話での特徴抽出と短い蒸留、元モデルbaselineを確認する。
WSPや蒸留方式の候補は [引き継ぎ書](handoff-20261207.md) を参照。
初期環境とLogKV参照テストの成功を、Qwen4変換の成功・長期品質保持と扱わない。
