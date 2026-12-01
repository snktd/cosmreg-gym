# CosmReg-Gym Stage 3 (`v0.3`) — Hosted RL / SFT Runbook

This directory holds reproducible Prime Intellect **Model Factory Hosted Training** (`prime train`) and **Hosted Eval** (`prime eval run --hosted`) configuration templates verified against `prime-cli v0.24.1+`.

---

## Budget & Model Policy

- **Hard Total Budget Ceiling:** **\$75** (working target **\$40–\$65** across Phase 3.3 base eval, optional short SFT, 80–120 GRPO steps, and Phase 3.5 OOD checkpoint eval).
- **Primary Budget-Dense Target:** `Qwen/Qwen3.5-9B` (`configs/stage3/rl_grpo_qwen3_5_9b.toml`, `configs/stage3/sft_warmstart_qwen3_5_9b.toml`).
- **MoE Alternative:** `Qwen/Qwen3.6-35B-A3B` (`configs/stage3/rl_grpo_qwen3_6_35b_a3b.toml`).
- **Mandatory ID Verification (Phase 3.2):** Before launching any eval or training run, confirm exact Prime-cached Hugging Face model slugs and GPU hourly pricing via:
  ```bash
  prime --plain train models --output json
  ```

---

## Phase 3.1 (Completed Locally, CPU-Only, \$0)

1. Export strictly disjoint curriculum datasets into gitignored `data_rl/stage3/`:
   ```bash
   uv run python scripts/export_stage3_datasets.py --out-dir data_rl/stage3
   ```
   - `sft_train_500_openai.jsonl` & `sft_train_500_chatml.jsonl`: **500** strictly causal `+1.0` `train` trajectories (`150 small_rl` + `150 lot_indexed_hard` + `200 messy_compound`, seeds `0..499`).
   - `rl_train_1000.jsonl`: **1,000** `train` rollout prompts (`250 small_rl` + `350 lot_indexed_hard` + `400 messy_compound`, seeds `0..999`).
   - `rl_val_60.jsonl`: **60** `val` prompts (`30 lot_indexed_hard` + `30 messy_compound`, seeds `100000..100059`).
   - `rl_val_30_messy.jsonl`: **30** `messy_compound` `val` prompts (`seeds 100000..100029`).
   - `rl_ood_test_30.jsonl`: **30** frozen `messy_compound` `ood_test` prompts (`seeds 200000..200029`, matching `benchmarks/v0.2/`).

2. Run the automated zero-leakage & SFT causality audit:
   ```bash
   uv run python scripts/audit_stage3_datasets.py --data-dir data_rl/stage3
   ```
   Asserts **0 overlap** in seeds, SKUs, vendor pools (`TRAIN_VAL_VENDORS` vs. `OOD_TEST_VENDORS`), and the 4 OOD holdout rule families (`EU_ANNEX_V_12A`, `EU_ANNEX_VI_4`, `US_FDA_M020_COMBO`, `EU_ANNEX_III_KOJIC_ACID`), plus **0 `verify_trajectory_causality` violations** across all 500 SFT trajectories.

---

## Phase 3.2 — Authenticate & Push `cosmreg-gym` `0.2.0` *(Approval Gate #1)*

```bash
# Authenticate (use your shell or store PRIME_API_KEY outside the repo, NEVER commit)
prime --plain whoami
prime --plain train models --output json

# Push standalone verifiers.v1 package (`cosmreg @ v0.2.0`) to Prime Environments Hub
(cd environments/cosmreg_gym && prime env push)

# Replace <OWNER> in configs/stage3/*.toml with your Prime Hub handle, then validate:
prime --plain train validate configs/stage3/rl_grpo_qwen3_5_9b.toml
prime --plain train validate configs/stage3/sft_warmstart_qwen3_5_9b.toml
```

---

## Phase 3.3 — Base Model Evaluation & Explicit Branch Rule *(Approval Gate #2)*

Evaluate the base model on `val` (`30` `messy_compound`, `seeds 100000..100029`) and frozen `ood_test` (`30` `messy_compound`, `seeds 200000..200029`) using our `v0.2`-compatible evaluator:

```bash
uv run python scripts/eval_stage3_checkpoint.py eval \
  --provider openai \
  --base-url https://api.pinference.ai/api/v1 \
  --api-key-env PRIME_API_KEY \
  --model Qwen/Qwen3.5-9B \
  --checkpoint-label base \
  --split val --difficulty messy_compound --count 30 \
  --out-dir results/stage3/eval_val
```

### Mandatory Phase 3.3 Branch Rule (Evaluated Before Phase 3.4 GPU Spend)

| Base Model `Valid-JSON Rate` on `val` | Recommended Phase 3.4 Path | Rationale |
|---|---|---|
| **`>= 70.0%`** | **Flag Pure GRPO (no SFT)** alongside **SFT + GRPO** as a clean ablation option | Base model already emits valid `submit_audit` JSON reliably; Pure GRPO isolates RLVR compliance gains without SFT distribution-narrowing risk, and saves SFT GPU budget. |
| **`< 70.0%`** | **Short SFT Warm-Start (40 steps on 500 causal trajectories) → GRPO (80–100 steps)** | Prevents sparse/negative reward collapse from JSON schema errors during early GRPO rollouts. |

`scripts/eval_stage3_checkpoint.py eval --split val` automatically evaluates this threshold and prints the branch decision.

---

## Phase 3.4 — Hosted Training via Model Factory Volumes *(Approval Gate #3 — GPU Spend Gate)*

1. **(If SFT warm-start is selected):** Upload `sft_train_500_openai.jsonl` to the named volume and launch Hosted SFT (uses Volumes, NOT retired Shared LoRA):
   ```bash
   prime volumes create cosmreg-stage3 --size 100Gi
   prime volumes put cosmreg-stage3 data_rl/stage3/sft_train_500_openai.jsonl datasets/cosmreg_sft_500/train.jsonl
   prime train configs/stage3/sft_warmstart_qwen3_5_9b.toml
   ```
2. **Launch Hosted GRPO / RLVR (80–100 steps on `train` split only):**
   ```bash
   prime train configs/stage3/rl_grpo_qwen3_5_9b.toml
   # Monitor cost & reward curve:
   prime --plain train usage <RUN_ID>
   prime --plain train metrics <RUN_ID>
   prime --plain train checkpoints <RUN_ID>
   ```

---

## Phase 3.5 — Deploy Checkpoint, Evaluate Frozen `ood_test` & Publish `v0.3` *(Approval Gate #4)*

```bash
# Deploy best checkpoint as an OpenAI-compatible endpoint
prime --plain train deploy <RUN_ID> --step <BEST_STEP> --wait --output json

# Evaluate deployed checkpoint on frozen ood_test (seeds 200000..200029)
uv run python scripts/eval_stage3_checkpoint.py eval \
  --provider openai \
  --base-url <DEPLOYED_ENDPOINT_URL> \
  --api-key-env PRIME_API_KEY \
  --model <SERVED_MODEL_ALIAS> \
  --checkpoint-label grpo_step100 \
  --split ood_test --difficulty messy_compound --count 30 \
  --out-dir results/stage3/eval_ood

# Render apples-to-apples before/after delta table (plus v0.2 aggregation)
uv run python scripts/eval_stage3_checkpoint.py compare \
  --base results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_Qwen_Qwen3.5-9B_base.json \
  --candidates results/stage3/eval_ood/gate3_ood_test_messy_compound_openai_*_grpo_step100.json \
  --out-md results/stage3/eval_ood/stage3_comparison.md

uv run python scripts/aggregate_benchmarks.py \
  --trajectories-dir results/stage3/eval_ood \
  --out-dir results/stage3/eval_ood_agg \
  --format-version v0.2
```
