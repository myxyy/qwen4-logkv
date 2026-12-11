# Scope

- Work in `/home/myxy/qwen4-logkv`. This is an independent Qwen4-to-LogKV research repo.
- Read README.md, MODEL.json, UPSTREAM.json, doc/setup-validation-20261207.md,
  and doc/handoff-20261207.md before architectural work. The handoff is a historical
  research snapshot; current setup status is in README and the validation report.
- `/home/myxy/llm-jp-logkv` and `/home/myxy/RecursiveCompressor` are read-only references
  unless the user's task includes changes there. Never depend on their working trees at runtime.
- Isolated QSA-to-LogKV projection conversion and stage-1 local attention distillation
  are implemented; see doc/stage1-distillation-20261207.md. Selected-QSA full-model
  evaluation uses full_inference.py and scripts/validate_full_model.py; frozen experts
  are CPU-backed with a bounded GPU cache. Joint recovery of selected QSAs is implemented
  in recovery.py/train_recovery.py (FP32, frozen-expert input VJP, native student routing);
  see doc/recovery-5qsa-20261209.md. Local distillation of all 10 QSAs and matched
  short full-model evaluation are complete; see doc/stage10-validation-20261211.md.
  Combined quality remains degraded (arithmetic/order errors and language mixing);
  long-context stability remains unverified.
  The 64-step ten-QSA recovery A/B comparison completed; see doc/recovery-10qsa-ab-20261211.md.
  Last-only recovery reduced heldout KL by 0.61%, all-layer recovery by 9.28%.
  All-layer recovery worsened the fixed 3929-token prefix KL by 5.92%, despite improving
  the separate long heldout bucket. Short arithmetic/order errors and language mixing remain.
  Neither average KL reduction nor short EOS completion establishes recovered dialogue quality.
  Keep short smoke quality separate from long-context validation.
  The evaluator infers the target layer from the feature manifest; --previous-checkpoint
  adds earlier-only and combined trained-QSA comparisons with isolated cache states.
  Retain 30 Gated DeltaNet layers and compare one QSA replacement first.
  Preserve the four residual streams, norms, gates, MoE, position encoding and official tokenizer
  before investigating additional changes. Architecture proposals are not validated findings.

# Storage and reproducibility

- Use `./scripts/uv.sh sync --locked` and `./scripts/uv.sh run --locked ...`.
  The wrapper exports local .env before uv chooses its cache and environment.
- Keep model weights, tokenizer assets, datasets, activations, checkpoints, logs, temporary
  files and package environments/caches under `/mnt/raid0/qwen4-logkv` via .env.
- Load settings before torch/HF imports. Local .env overrides inherited settings.
  Never print secrets or commit .env. Update .env.example for new keys.
- Pin model and dependency revisions. Record source commits, file hashes, settings and
  validation. Preserve earlier runs and artifacts; use new run names for changed conditions.
- Keep core provenance and MIT license; record semantic changes separately in UPSTREAM.json.
- Commit coherent increments. Keep commands, README and experiment documentation synchronized.

# Verification and experiments

- CPU checks: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' ./scripts/uv.sh run --locked pytest -q`.
- Keep independent FP64 reference, streaming, prefill and gradient tests. BF16 comparisons need
  explicit tolerances; numerical equivalence, language quality and throughput are separate claims.
- Router weight freezing does not freeze expert assignments. Compare attention output, actual
  router input, top-k routing and end-to-end quality. Final evaluation must use student routing.
- Do not copy Llama/Harmony token IDs or cached datasets. Preserve Qwen4's official tokenization
  and distinguish baseline official history handling from retained-thinking experiments.
- Query-dependent LogKV pooling after Q-head expansion does not preserve GQA KV sharing.
  Any remaining unbounded QSA cache makes total cache size linear in sequence length.
- No training campaign is implied by setup checks. Normal continuous experiments use at most
  two GPUs; consult the user before experiments expected to last eight hours or longer.
  The old llm-jp six-GPU/eight-hour exception does not apply here. Check live GPU use first.
- Stage-1 training CLI: run-name/resume latest, save_and_exit, latest two checkpoints configurable,
  one total epoch and no wall-time limit by default. Preserve atomic saves and concurrency checks.
- Use training_runtime.TrainingRun for checkpoint/control/TensorBoard integration; see
  doc/training-runtime-20261207.md. User requires `just save-and-exit` and TensorBoard metrics.
  A stop request must produce a resumable save at an optimizer-step boundary, flush events,
  and exit without final evaluation. Distributed state collection/synchronization is still to implement.
  Resume must restore optimizer/scheduler/data/RNG and continue global steps in the same log directory.
- WebUI: scripts/chat_server.py / chat_server.py / chat.html, started with `just chat`.
  Select one model at startup (--model recovered/initial/base, --run-name for recovery A/B).
  WebUI uses FullTextInference(single_mode=...) with only active attention weights; do not load
  inactive comparison banks. Keep the evaluator's default comparison modes separate and working.
  Bind the serving port before model loading to reject duplicate launches without GPU allocation.
  Serialize generation.
  --device accepts ordered GPU lists for one layer-partitioned model. Multiple GPUs default
  to BF16 and auto expert residency; a single device keeps legacy FP32/offload defaults.
  Estimate placement from actual tensor shapes, reserve runtime headroom, and record every
  layer's GPU and resident/offloaded status. PLE tables remain CPU-backed. --expert-placement
  resident must fail before loading weights if all experts cannot fit; never use unlisted GPUs.
  Keep A_log in FP32 and GDN/PLE/LogKV state on the owning layer device. Verify same-dtype
  single/multi-GPU equivalence separately from BF16 versus FP32 quality differences.
  Preserve session-isolated persistent state, append only new input, per-turn output cap,
  reset/expiry/atomic commit, and no fixed input/history token cap. Native-model baseline limits
  remain separate. Validate reasoning-history boundaries using Qwen4's own format.
  Reasoning effort is off/low/high/xhigh and fixed per conversation; model is fixed per server.
  Cache forks must isolate in-place GDN/PLE/native/LogKV updates. Retain partial output only
  after full prefill, close thinking and im_end/newline boundaries, and keep turn replay checks.
  See doc/chat-webui-20261211.md for commands and validation; short smoke is not long-dialogue quality.
