# CosmReg-Gym Stage 3 (`v0.3`) — Hosted RL / SFT Runbook

This directory holds reproducible Prime Intellect **Model Factory Hosted Training** (`prime train`) and **Hosted Eval** (`prime eval run --hosted`) configuration templates verified against `prime-cli v0.24.1+`.

---

## Budget & Model Policy

- **Estimated 48k-Context GPU Budget (`seq_len = 49152`, `max_tokens = 8192`):**
  - **`Qwen/Qwen3.5-9B` (Primary Budget-Dense Target):** **~\$110–\$190** for an 80–120-step 48k-context GRPO run on multi-GPU H100/H200 (including Phase 3.3 base eval and Phase 3.5 OOD checkpoint eval).
  - **`Qwen/Qwen3.6-35B-A3B` (MoE Alternative):** **~\$180–\$320** for an equivalent 80–120-step 48k-context GRPO run.
  - **Explicit Cost Controls to Stay Under \$100:** Cap at **50–70 GRPO steps**, keep **`G = 8`** (`rollouts_per_example = 8`), and run **Pure GRPO without SFT warm-start** whenever the Phase 3.3 base model achieves `Valid-JSON >= 70.0%` on `val`.
- **Primary Budget-Dense Target:** `Qwen/Qwen3.5-9B` (`configs/stage3/rl_grpo_qwen3_5_9b.toml`, `configs/stage3/sft_warmstart_qwen3_5_9b.toml`).
- **MoE Alternative:** `Qwen/Qwen3.6-35B-A3B` (`configs/stage3/rl_grpo_qwen3_6_35b_a3b.toml`).
- **Context & Sampling Caps:** RL GRPO configs use `seq_len = 49152` (48k) and `[orchestrator.sampling] max_tokens = 8192` (SFT warm-start uses `data.seq_len = 32768`) so 20–45 call multi-turn investigations + thinking tokens are never truncated mid-episode.
- **`enable_thinking` Chat-Template Alignment (`Qwen3.5-9B`):** `Qwen/Qwen3.5-9B` defaults `enable_thinking=False` unless explicitly enabled in the inference / tokenizer chat template. Keep `enable_thinking` **matched identically** across SFT warm-start formatting, GRPO rollouts, and Phase 3.5 checkpoint evaluation:
  - When running **Pure GRPO (preferred default)** with thinking enabled (`enable_thinking=True`), `max_tokens = 8192` and `seq_len = 49152` provide headroom for `<think>...</think>` reasoning + tool calls.
  - If running **SFT warm-start → GRPO**, every exported SFT assistant turn includes worked step-by-step reasoning in `content`; ensure the SFT chat template and GRPO rollout template use the same `enable_thinking` setting so assistant-turn formatting does not shift between SFT and RL.
- **Mandatory ID Verification (Phase 3.2):** Before launching any eval or training run, confirm exact Prime-cached Hugging Face model slugs and GPU hourly pricing via:
  ```bash
  prime --plain train models --output json
  ```

---

## Phase 3.1 (Completed Locally, CPU-Only, \$0)

1. Export strictly disjoint `v0.2.4` curriculum datasets into gitignored `data_rl/stage3/`:
   ```bash
   uv run python scripts/export_stage3_datasets.py --out-dir data_rl/stage3
   ```
   - `sft_train_500_openai.jsonl` & `sft_train_500_chatml.jsonl`: **500** strictly causal `+1.0` `train` trajectories (`150 small_rl` + `150 lot_indexed_hard` + `200 messy_compound`, seeds `0..499`) using the flattened `submit_audit` schema with explicit worked `Decimal` arithmetic reasoning on every assistant turn.
   - `rl_train_1000.jsonl`: **1,000** `train` rollout prompts (`250 small_rl` + `350 lot_indexed_hard` + `400 messy_compound`, seeds `0..999`).
   - `rl_val_120.jsonl`: **120** frozen `v0.2.4` `messy_compound` `val` prompts (`seeds 100000..100119`).
   - `rl_ood_test_120.jsonl`: **120** frozen `v0.2.4` `messy_compound` `ood_test` prompts (`seeds 200000..200119`, **30 per OOD holdout family**; first 30 seeds match [`benchmarks/v0.2.2/`](../../benchmarks/v0.2.2/leaderboard.md) and [`benchmarks/v0.2.3/`](../../benchmarks/v0.2.3/leaderboard.md)).
   - `rl_ood_heldout_only_120.jsonl`: **120** frozen `v0.2.4` diagnostic prompts (`seeds 300000..300119`, **30 per OOD holdout family**, 15 violations / 15 compliant decoys per family) where Axis 2 (EU allergens) and Axis 3 (US MoCRA/claims) stay strictly compliant so ONLY the 4 held-out OOD statutes vary.
   - **Clean Small-Model Reference Target (`v0.2.3` flattened schema):** On `seeds 200000..200029`, `claude-haiku-5-5 (medium)` achieves **60.0%** (18/30) overall, **100.0%** Valid-JSON (`0` retries), and **+0.707** mean reward (`+26.67 pp` over `v0.2.2`, exact McNemar `p = 0.0386`). Per-axis attribution shows **Axis 1 (Held-Out OOD Rule) `86.7%` (26/30)** (`96.7%` / 29/30 after crediting 3 paraben ester-vs-acid-eq basis entries; `ood_m020_sunscreen_combo` `7/7` on Axis 1), **Axis 2 (EU Allergens) `73.3%` (22/30)** (driving all 5 misses on `ood_m020_sunscreen_combo` and 2/3 misses on `ood_bp3_spray_label`), and **Axis 3 (US MoCRA / Claims) `96.7%` (29/30)** (see [`benchmarks/v0.2.3/paired_v022_vs_v023.md`](../../benchmarks/v0.2.3/paired_v022_vs_v023.md)).

2. Run the automated zero-leakage, causality & reasoned-SFT audit:
   ```bash
   uv run python scripts/audit_stage3_datasets.py --data-dir data_rl/stage3
   ```
   Asserts **0 overlap** in seeds, SKUs, vendor pools (`TRAIN_VAL_VENDORS` vs. `OOD_TEST_VENDORS`), and the 4 OOD holdout rule families (`EU_ANNEX_V_12A`, `EU_ANNEX_VI_4`, `US_FDA_M020_COMBO`, `EU_ANNEX_III_KOJIC_ACID`), **0 non-OOD Axis 2/3 rule triggers** in `rl_ood_heldout_only_120.jsonl`, **0 `verify_trajectory_causality` violations**, flattened `submit_audit` arguments, and **100% reasoned assistant turns + worked `submit_audit` arithmetic** across all 500 SFT trajectories.

---

## Interchangeable Phase 3.3 & 3.4 Execution Paths (Vendor-Neutral)

Evaluation (`scripts/eval_stage3_checkpoint.py`) and training are cleanly decoupled from any single GPU vendor. Choose either path below using identical frozen splits (`val`, `ood_test`, `ood_heldout_only`, 120 episodes × `rollouts = 4`) and identical hyperparameters (`seq_len = 49152`, `max_tokens = 8192`, `G = 8`).

### Path A — Lean Self-Hosted RunPod (2× H100 LoRA, ~\$35–\$65 Full Run)

1. **Phase 3.3 Base Eval (1× H100, ~\$3–\$6 total):** Serve `Qwen/Qwen3.5-9B` with **`vLLM >= 0.17.0`** using native Qwen3.5 tool-calling and thinking parsers:
   ```bash
   vllm serve Qwen/Qwen3.5-9B \
     --host 127.0.0.1 --port 8000 \
     --max-model-len 49152 \
     --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder \
     --reasoning-parser qwen3
   ```
   - **Step A1 — 10-Episode Smoke Test (Go / No-Go Gate, ~\$0.25):**
     ```bash
     uv run python scripts/eval_stage3_checkpoint.py eval \
       --provider openai \
       --base-url http://127.0.0.1:8000/v1 \
       --model Qwen/Qwen3.5-9B \
       --checkpoint-label base_smoke10 \
       --split val --difficulty messy_compound --count 10 --rollouts 1 \
       --enable-thinking --max-tokens 8192 --max-turns 28 --max-tool-calls 55 \
       --concurrency 4 --out-dir results/stage3/smoke10
     ```
     *(When `--enable-thinking` is set, `eval_stage3_checkpoint.py` automatically defaults to `temperature = 0.6`, `top_p = 0.95` so Qwen3.5 thinking mode never collapses under greedy decoding.)*
   - **Step A2 — Full 120-Episode `avg@4` Base Eval (Resumable, ~\$3–\$6):**
     ```bash
     uv run python scripts/eval_stage3_checkpoint.py eval \
       --provider openai \
       --base-url http://127.0.0.1:8000/v1 \
       --model Qwen/Qwen3.5-9B \
       --checkpoint-label base \
       --splits val ood_test ood_heldout_only \
       --difficulty messy_compound --count 120 --rollouts 4 \
       --enable-thinking --max-tokens 8192 --max-turns 28 --max-tool-calls 55 \
       --concurrency 8 --out-dir results/stage3/base_avg4
     ```
     *(Incremental `.checkpoint.jsonl` writes allow safe `--resume` after preemption with strict fingerprint checks preventing mixed settings.)*

2. **Phase 3.4a / 3.4b Training (2× H100 LoRA GRPO, ~\$30–\$60):**
   - **5-Step Dry Run First (`max_steps = 5`, `seq_len = 49152`, `max_tokens = 8192`, `G = 8`):** Measure exact wall-clock sec/step, peak VRAM headroom, and \$/step against `configs/stage3/rl_grpo_qwen3_5_9b_dryrun5.toml` settings before scaling.
   - **Full LoRA GRPO (50–60 steps on `train` split only):** Scale only once dry-run throughput and reward variance look healthy; evaluate saved checkpoints against the identical vLLM command above and compare via `scripts/compare_checkpoints.py --include-valid-json`.

### Path B — Prime Intellect Hosted (~\$110–\$190 Full Run)

1. **Authenticate & Push `cosmreg-gym` `0.2.4` *(Approval Gate #1)*:**
   ```bash
   # Authenticate (use your shell or store PRIME_API_KEY outside the repo, NEVER commit)
   prime --plain whoami
   prime --plain train models --output json

   # Push standalone verifiers.v1 package (`cosmreg @ v0.2.4`) to Prime Environments Hub
   prime env push --path environments/cosmreg_gym --visibility PUBLIC --runtime v1

   # Replace <OWNER> in configs/stage3/*.toml with your Prime Hub handle, then validate:
   prime --plain train validate configs/stage3/rl_grpo_qwen3_5_9b_dryrun5.toml
   prime --plain train validate configs/stage3/rl_grpo_qwen3_5_9b.toml
   prime --plain train validate configs/stage3/sft_warmstart_qwen3_5_9b.toml
   ```
2. **Hosted Base Eval (`avg@4` across `val`, `ood_test`, `ood_heldout_only`):**
   ```bash
   prime eval run configs/stage3/eval_hosted_val_ood.toml --hosted --follow
   ```
   Or run the vendor-neutral runner directly against Prime Inference (`https://api.pinference.ai/api/v1`, `--api-key-env PRIME_API_KEY`).
3. **5-Step Hosted GRPO Dry Run → Full Run:**
   ```bash
   # Phase 3.4a: 5-step dry run to measure exact $/step & VRAM before committing to 50-100 steps
   prime train configs/stage3/rl_grpo_qwen3_5_9b_dryrun5.toml

   # Phase 3.4b (only after dry-run telemetry & spend approval):
   prime train configs/stage3/rl_grpo_qwen3_5_9b.toml
   ```

---

## Go / No-Go Gate After Phase 3.3 Smoke Test (10 Episodes)

Evaluate the 10-episode `val` smoke test (`scripts/eval_stage3_checkpoint.py eval --count 10`) before spending on the full `120 × 4` sweep or Phase 3.4 training:

| Smoke-Test `Valid-JSON Rate` on `val` | Phase 3.4 Decision | Rationale |
|---|---|---|
| **`>= 70.0%`** | **GO — Pure GRPO (skip SFT)** *(optional SFT+GRPO ablation only if budget remains)* | Base model already emits valid `submit_audit` JSON reliably; Pure GRPO isolates RLVR compliance gains without SFT distribution-narrowing risk and saves SFT GPU cost (enabling 50–60 steps on RunPod for ~\$35–\$65, or 50–70 steps on Prime under \$100). |
| **`< 70.0%`** | **SFT Warm-Start First** (`data_rl/stage3/sft_train_500_openai.jsonl`) → **GRPO** | Prevents sparse/negative reward collapse from JSON schema errors during early GRPO rollouts while preserving explicit worked arithmetic. |

`scripts/eval_stage3_checkpoint.py eval` automatically evaluates this threshold on `val` and on `<= 15`-episode smoke tests and prints the branch decision.

---

## Phase 3.4 — Optional SFT Warm-Start & Monitoring *(Approval Gate #3 — GPU Spend Gate)*

1. **(Only if SFT warm-start is required by the Go / No-Go Gate):** Upload `sft_train_500_openai.jsonl` to the named volume and launch Hosted SFT (uses Volumes, NOT retired Shared LoRA):
   ```bash
   prime volumes create cosmreg-stage3 --size 100Gi
   prime volumes put cosmreg-stage3 data_rl/stage3/sft_train_500_openai.jsonl datasets/cosmreg_sft_500/train.jsonl
   prime train configs/stage3/sft_warmstart_qwen3_5_9b.toml
   ```
2. **Monitor Hosted Training Cost & Reward Curve:**
   ```bash
   prime --plain train usage <RUN_ID>
   prime --plain train metrics <RUN_ID>
   prime --plain train checkpoints <RUN_ID>
   ```

---

## Phase 3.5 — Deploy Checkpoint, Evaluate Frozen `ood_test` (120 Paired Episodes) & Publish `v0.3` *(Approval Gate #4)*

```bash
# Deploy best checkpoint as an OpenAI-compatible endpoint
prime --plain train deploy <RUN_ID> --step <BEST_STEP> --wait --output json

# Evaluate deployed checkpoint on frozen ood_test (120 episodes, seeds 200000..200119)
uv run python scripts/eval_stage3_checkpoint.py eval \
  --provider openai \
  --base-url <DEPLOYED_ENDPOINT_URL> \
  --api-key-env PRIME_API_KEY \
  --model <SERVED_MODEL_ALIAS> \
  --checkpoint-label grpo_step100 \
  --split ood_test --difficulty messy_compound --count 120 \
  --out-dir results/stage3/eval_ood

# Paired statistical comparison (Wilson 95% CIs, exact two-sided McNemar p, flip counts, paired bootstrap 95% CI,
# plus seed-type decoy vs. real-violation paired lift and honest Stage 3 diagnostics via --include-stage3-metrics)
uv run python scripts/compare_checkpoints.py \
  --base results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_Qwen_Qwen3.5-9B_base.json \
  --candidate results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_*_grpo_step100.json \
  --include-valid-json \
  --include-stage3-metrics \
  --out-md results/stage3/eval_ood/paired_stats.md \
  --out-json results/stage3/eval_ood/paired_stats.json

# Render apples-to-apples before/after delta table (plus v0.2 aggregation with honest Stage 3 metrics)
uv run python scripts/eval_stage3_checkpoint.py compare \
  --base results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_Qwen_Qwen3.5-9B_base.json \
  --candidates results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_*_grpo_step100.json \
  --out-md results/stage3/eval_ood/stage3_comparison.md

uv run python scripts/aggregate_benchmarks.py \
  --trajectories-dir results/stage3/eval_ood \
  --out-dir results/stage3/eval_ood_agg \
  --format-version v0.2 \
  --include-stage3-metrics
```

---

## Phase B Canonical `val` Gate & Phase C Prep (Self-Hosted `prime-rl@ae84c92` LoRA SFT on RunPod + Merge Verification)

### Verified Phase B Canonical `val` Gate (`Qwen/Qwen3.5-9B` Base)

Verified from the audited 480-rollout Phase B `val` run (`commit cb71c45`, `vllm==0.35.0`, `120` seeds `100000..100119` × `k=4`, `temp=0.6`, `top_p=0.95`, `enable_thinking=True`, `max_tokens=8192`, `max_turns=28`, `max_tool_calls=55`, `max_model_len=49152`):

| Metric | Phase B `val` Base (`Qwen/Qwen3.5-9B`) | Phase C Promotion Gate (SFT vs. Base on `val`) |
|---|---:|---|
| **Real-Violation `pass@1`** *(decision metric)* | **4.7%** | Must exceed base AND (95% paired bootstrap CI excludes `0` OR gain `>= +5.0 pp`) |
| **Real-Violation `pass@4`** (`>=1/4`) | **10.0%** (`9/90`; `81/90` seeds `0/4`) | Diagnostic coverage check |
| **Submission Rate** (`valid_json_rate` alias) | **85.4%** | Must NOT be lower than base (`>= 85.4%`) |
| **Decoy `pass@1` / `pass@4`** | **34.2%** / **63.3%** | Decoy `pass@1` must NOT drop by more than `5.0 pp` (`>= 29.2%`) |
| **Mean Reward** | **-0.418** | Guardrail (vs. do-nothing baseline) |
| **EU Allergen-Disclosure Recall / Precision** | **15.8%** (`24/152` sub \| `24/180` all) / **10.0%** | Key skill diagnostic (`13/34` allergen seeds found >=1 allergen) |
| **Missing-Document / Label-MoCRA / Conc-Cap Recall** | **6.0%** (`5/83`) / **25.6%** (`20.4%` prec) / **61.7%** (`41.6%` prec) | Root-cause failure tracking |

Compare Phase C SFT checkpoints (`step_80`, `step_160`) against the canonical Phase B `val` base JSON using `--include-stage3-metrics`:
```bash
uv run python scripts/compare_checkpoints.py \
  --base results/stage3/base_val_avg4/gate3_val_messy_compound_openai_Qwen_Qwen3.5-9B_base_vllm0.35.0_k4.json \
  --candidate results/stage3/sft_step80_val_avg4/gate3_val_messy_compound_openai_*_sft_step80_vllm0.35.0_k4.json \
  --include-valid-json \
  --include-stage3-metrics \
  --out-md results/stage3/sft_step80_vs_base_val.md
```

### Multi-Turn Thinking & `NullHarness` Parity Notes

- **Normal `tool_calls` transitions (`vllm==0.35.0` vs. `prime-rl@ae84c92` `Qwen35Renderer`):**
  - Audited across **6,162** live Phase B `tool_calls` transitions (`prompt_tokens` never shrank once) and verified locally at exact token-ID granularity against `Qwen35Renderer.bridge_to_next_turn` (`thinking_retention="tool_cycle"`). Earlier-turn thinking is preserved identically across `harness.py` + `vllm==0.35.0`, Qwen3.5 SFT rendering, and `prime-rl` GRPO rollouts.
- **`finish_reason="length"` / tool-less turns (`verifiers.v1` `NullHarness`, `verifiers/v1/harnesses/utils/core.py:824-827`):**
  - In eval (`harness.py`), a `finish_reason="length"` turn without tool calls injects a `role="user"` recovery nudge (advancing `last_query_index` in Qwen3.5's chat template and stripping prior thinking on the next prompt).
  - In RL training (`verifiers.v1` `NullHarness`, `core.py:824-827`), any assistant turn without `tool_calls` terminates the rollout immediately rather than injecting a `role="user"` message — so **no mid-episode thinking wipe occurs in RL**. This tool-less-turn termination difference remains explicitly tracked for Phase D step-1 telemetry (`finish_reason="length"` termination counts).

### Phase C RunPod Self-Hosted LoRA SFT (`prime-rl@ae84c92`) + Merge Verification

- **Qwen3.5 `reasoning_content` SFT Export w/ Explicit Verbatim Allergen Unit Conversions + SHA-256 Gate:**
  ```bash
  uv run python scripts/export_stage3_sft_qwen35.py \
    --out-dir data_rl/stage3/sft_qwen35_reasoning \
    --verify-expected-sha256
  ```
  - Causally joins Master Formula `RCV-*` rows to exact Receiving Ledger `VL-*` lots so 100% of active signed GC-MS allergen certificates are read before `submit_audit`.
  - Writes out explicit per-oil allergen unit conversions (`oil% × raw_val unit (= conv%) = contrib%`) for BOTH violating rows AND below-threshold/compliant decoy roll-ups (`1,311` lines / `3,616` per-oil terms, `0` verbatim provenance failures, `0` empty `<think>` blocks).
  - Regenerates `train.jsonl` (500 rows, `p50=11,772`, `p90=23,502`, `max=25,759 <= 32768`, pinned SHA-256 `3de08cd080e7329f...`) and `validation.jsonl` (50 disjoint `messy_compound` traces, `p50=21,652`, `p90=23,989`, `max=24,746 <= 32768`, pinned SHA-256 `a844127ca0767322...`) directly on the RunPod pod and fails fast on any digest mismatch.
- **RunPod `1× H100 80GB` LoRA SFT Config (`configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora.toml`):**
  - `[deployment] num_train_gpus = 1` (`dp=1`, `batch_size=4`, `grad_accum=4`, `val.data.batch_size=1`).
  - `LoRA rank=32, alpha=64.0, dropout=0.0, lr=1e-4` (cosine decay to `1e-5`, `warmup_steps=16` = 10% warmup) targeting all 248 decoder linear layers: full-attention (`q/k/v/o_proj` × 8 layers), SwiGLU MLP (`gate/up/down_proj` × 32 layers), AND all 5 Qwen3.5 Gated DeltaNet projections (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj` × 24 layers).
  - `seq_len=32768`, `batch_size=4` packed rows/step (`CatDataset` at `dp=1`, `seed=42` packs `~1.69` traces / `~24.9K` tokens per 32K row → `~99,784` tokens/step): `max_steps=160` yields **1.074 true epochs at step 80** (`537` traces, `8.00M` tok) and **2.158 true epochs at step 160** (`1,079` traces, `15.97M` tok), saving checkpoints at steps **80** and **160** and logging exact token-weighted held-out validation loss pre-update at steps **1 (untrained base), 80, and 160**.
  - 80GB H100 VRAM guards: `[model.ac] mode="full"` + explicit `fused_lm_head_token_chunk_size=4096` (~4.1 GB peak chunked FP32 logits for Qwen3.5's 248,320 vocab).
  - 2-step smoke config: `configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml` (`max_steps=2`, `warmup_steps=1`, `ckpt.interval=1`, `val.interval=1`, `eval_on_start=true`) so base aligns exactly with `Validation | Step 1` and `checkpoints/step_1` aligns exactly with `Validation | Step 2`.
- **Pinned Fresh-Pod Runner (`scripts/runpod_phase_c_sft.sh`, `prime-rl@ae84c92`):**
  - Runs pre-install preflight checks (NVIDIA driver `>= 580` / CUDA `>= 13.0` for `torch 2.14.0+cu130`, `nvcc` + `gcc/g++` for `mamba-ssm`, free disk on `/root` and `/workspace`) and starts a max-runtime watchdog (**45 min** in smoke mode) that triggers identical cleanup and stops (not terminates) the pod.
  - Installs `prime-rl` pinned to exact commit `ae84c92` in `/root/prime-rl` (isolated from `/root/cosmreg-gym` and `/root/vllm-env`), verifies `git rev-parse HEAD`, regenerates the dataset with `--verify-expected-sha256`, checks `trainer/mapping.json`, runs `scripts/merge_and_verify_lora.py` (smoke: hard-gated on Step 1 base, Step 2 `step_1`, and hooks-vs-merged; full: trainer-loss informational while hooks-vs-merged stays the hard gate), serves the merged BF16 dir via `vllm==0.35.0`, and stops the pod (`AUTO_STOP_POD=1`, reminding you to terminate manually after retrieving results).
    ```bash
    # 2-step end-to-end smoke gate (cap $3, 45-min watchdog):
    nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | MODE=smoke bash' > /workspace/phase_c_smoke.log 2>&1 &
    tail -f /workspace/phase_c_smoke.log

    # Full 160-step LoRA SFT + step_80 & step_160 merge parity + val k=4 evals (only after smoke passes):
    nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | MODE=full bash' > /workspace/phase_c_full.log 2>&1 &
    tail -f /workspace/phase_c_full.log
    ```



