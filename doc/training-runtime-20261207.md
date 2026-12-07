# 訓練の保存終了・再開とTensorBoard（2026-12-07）

## 現在の実装範囲

`src/qwen4_logkv/training_runtime.py` はモデルに依存しない訓練共通部品。
Qwen4の [段階1 Attention蒸留](stage1-distillation-20261207.md) へ接続済み。
既存llm-jpの訓練プロセスを操作するものではない。
単一writerでのCPU学習を検証し、分散・FSDPの状態収集は今後訓練本体に実装する。

## 操作

```bash
cd /home/myxy/qwen4-logkv
just save-and-exit
# 実行中runが複数なら指定必須
just save-and-exit RUN_NAME
just tensorboard          # 0.0.0.0:6006で待ち受け
just tensorboard 6007
just tensorboard 6006 127.0.0.1  # 待ち受けアドレスを変更
```

既定hostは `0.0.0.0`。外部マシンから `http://<訓練マシンのIPアドレス>:6006` で閲覧する。
直接CLIを使う場合も `qwen4-logkv tensorboard --host 0.0.0.0 --port 6006` と指定できる。

停止要求は `EXPERIMENT_DIR/RUN_NAME/control.cmd` へ原子的に書く。
flockで実行中runを確認し、1つだけなら自動選択、0個／複数ならエラー。
要求には起動sessionのIDを付けるため、前回起動の古い要求で再開直後に停止しない。
`control.cmd` は内部JSON形式なので直接 `echo save_and_exit` する代わりにjustコマンドを使う。
停止要求送信だけでは保存完了ではない。
訓練側の保存成功は `experiments/RUN_NAME/sessions/SESSION/saved-and-exiting.json` で確認できる。

訓練側はoptimizer step・scheduler更新・データ位置更新を完了した境界で要求を確認する。
保存後はTensorBoardをflushし、ループを抜けて終了する。停止要求時の終了後評価は行わない。
同じstepの定期保存と重複しないよう、停止要求を先に確認する。

## Checkpointと再開

- `CHECKPOINT_DIR/RUN_NAME/step-NNNNNNNNN/` に `state.pt` と `complete.json` を保存。
- `state.pt` はmodel、optimizer、scheduler、data_stateを必須とする。
  global_stepとPython/NumPy/Torch CPU・初期化済みCUDA RNGは共通部品が追加する。
  sampler、AMP scaler、独自Generator、再帰state等があれば呼び出し側が追加して復元する。
- 一時ディレクトリへの保存完了後にrenameで確定。失敗した保存はlatestの対象外。
  保存に失敗した場合、停止要求と以前のcheckpointは残す。
- 完了したcheckpointの最新2個を保持。`max_checkpoints` で変更可能。
  不完全・形式不明のディレクトリは自動削除しない。
- 再開は `TrainingRun(..., resume="latest")`。SHA-256とtraining signatureを検査し、
  latestが壊れていれば勝手に古いstepへ戻らずエラーにする。
- `signature` にはモデルrevision、変換構造、データmanifest hash、optimizer設定、
  world size・並列方式など、互換性に関わる設定を呼び出し側が含める。
- 新規指定で既存runを上書きすること、同じrunの二重起動、step巻き戻しは拒否。

## TensorBoardの記録仕様

TensorBoard 2.22.0をlockfileに固定。`LOG_DIR/RUN_NAME/tensorboard/` へ保存する。
`TrainingRun.log(global_step, metrics)` に訓練本体が算出した値を渡す。
存在しない指標を0で代用しない。次のタグをQwen4訓練統合時の主要指標とする。

| タグ | 内容 |
|---|---|
| `loss/total`, `loss/kl`, `loss/ce` | 総損失・出力KL・NTP CE。構成損失は重み付け前の値 |
| `loss/hidden_mse`, `loss/attention_mse`, `loss/router_kl` | 有効な補助損失のみ記録 |
| `layers/NN/hidden_mse`, `layers/NN/router_overlap` | 診断用の層別誤差・選択expert重なり |
| `optim/learning_rate`, `optim/grad_norm` | 学習率・clip前の勾配ノルム |
| `progress/epoch`, `progress/tokens` | 通算epochと非padding処理token数 |
| `performance/tokens_per_second`, `performance/step_seconds` | 処理速度とoptimizer step所要時間 |
| `memory/gpu_N/allocated_gib`, `memory/gpu_N/reserved_gib` | GPU別VRAM使用量 |
| `validation/kl`, `validation/ce` | 同じ固定validation集合での評価 |

分散時はrank 0だけが記録し、lossは有効token数による加重集約を行う。
無効化している損失や未実装の診断指標は記録しない。
段階1ではAttention MSE・相対MSE、最適化・進捗・速度・VRAM、validation MSEを記録する。
KL・CE・router診断は全体調整段階の候補であり、現状の訓練CLIでは未計算。

再開時の横軸は通算optimizer step。checkpointがstep NならN+1から続け、
`purge_step=N+1` でcheckpoint後に残った未保存イベントだけを表示から除外する。
イベントファイルそのものは削除しない。10秒間隔と保存・終了時にflushする。
[PyTorch SummaryWriter仕様](https://docs.pytorch.org/docs/2.11/tensorboard.html)

## 訓練本体への組み込み例

以下は実装者向けの接続例であり、Qwen4の実行コマンドではない。
初期化とstateのロードを終えてからRNGを戻す。

```python
with TrainingRun(settings, args.run_name, signature=signature,
                 resume=args.resume, max_checkpoints=args.max_checkpoints) as run:
    if run.state is not None:
        model.load_state_dict(run.state['model'])
        optimizer.load_state_dict(run.state['optimizer'])
        scheduler.load_state_dict(run.state['scheduler'])
        data_iterator.load_state_dict(run.state['data_state'])
        restore_rng(run.state['rng'])
    step = run.step
    for batch in data_iterator:
        # accumulationとoptimizer/schedulerの更新を完了する。
        step += 1
        run.log(step, metrics)
        if run.checkpoint_and_exit_if_requested(step, collect_training_state):
            break
        if step % args.save_every == 0:
            run.save(step, collect_training_state())
```

分散版ではstop判定を全rankへ伝播し、各rankのoptimizer shard・RNG・データ位置を
同期して収集する。現在の共通部品単体を分散対応とみなさない。
通常終了時の最終保存も訓練側で実行する（同じstepの重複保存は拒否）。

## 検証

CPUのLinear＋Dropout＋AdamW＋schedulerを使い、実際の `just save-and-exit` を呼んで停止。
model/optimizer/scheduler/data cursor/RNGを復元した6step目のパラメータが、
中断なしの6step学習と完全一致することを検査する。
TensorBoard EventAccumulatorでstep 1〜6が重複なく読めること、未保存stepのpurge、
複数run・二重起動・古い要求・署名変更・破損checkpoint・保存失敗・保持数を検査する。
Qwen4実重み・GPU・分散訓練の検証は含まない。

2026-12-07の実行結果: 全CPUテスト **189 passed**（追加した共通機能の12テストを含む）。
`just tensorboard PORT` を実際に起動し、HTTP応答とRAIDのlogdirを確認して停止した。
`uv pip check` も成功。ログは
`/mnt/raid0/qwen4-logkv/logs/training-runtime-validation-20261207/`。
