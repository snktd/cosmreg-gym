# CosmReg-Gym

**CosmReg-Gym** is an open, deterministic regulatory compliance benchmark and procedural RL environment for **EU Regulation (EC) No 1223/2009** and **US FDA / MoCRA / OTC Cosmetics Monographs**. Agents audit messy, lot-indexed Quality Management System (QMS) repositories (BOMs, Certificates of Analysis, IFRA certificates, supplier SDS/spec sheets, artwork proofs, and microbiology/stability reports), execute multi-component concentration rollups and unit conversions (`% w/w`, `ppm`, `mg/kg`, `mg/g`), cite canonical statutory rule IDs, and abstain when lot-specific evidence is genuinely missing. Every episode is graded deterministically in `[-1.0, +1.0]` with zero LLM-as-judge noise.

---

## Three Benchmark & RL Tracks

| Track | Scope | Action Space | Purpose |
|---|---|---|---|
| **1. Static Compliance Eval** | 30 curated single-turn multi-document audits (closed-book & open-book) | Structured JSON audit output | Fast diagnostic for statutory math, blend rollups, and cosmetic-vs-OTC drug claim boundaries |
| **2. Lot-Indexed Multi-Turn QMS Benchmark** | 25 curated multi-turn episodes (15 standard + 10 lot-indexed 60–80 file QMS investigations) + frozen 30-episode **`v0_1_public`** suite | 6 unified QMS/regulatory tools | Evaluates agentic retrieval, lot disambiguation, transitional effective dates, dual-jurisdiction isolation, and evidence abstention |
| **3. Procedural RL Gym** | Infinite seeded episodes across disjoint splits (`train`, `val`, `ood_test`) and 3 curriculum tiers (`small_rl`, `lot_indexed_hard`, `frontier_stress`) | 6 unified tools + native `verifiers.v1` MCP `Toolset` | GRPO/RLVR post-training and causal SFT trajectory export with 4 structurally held-out OOD statutory rule families |

**Unified 6-tool action space:** `list_qms_documents`, `read_document`, `search_qms_text`, `search_supplier_catalog`, `lookup_regulation`, and `submit_audit`.

---

## Frozen Public Leaderboard (`v0_1_public`, November 2026)

Evaluated identically across 30 episodes: **10 Curated Lot-QMS** (60–80 files/episode) + **20 fixed-seed `ood_test`** (`seeds 200000..200019`, `lot_indexed_hard`, 4 held-out OOD rule families), `--max-turns 22`, `--max-tool-calls 45`. Full tables and machine-readable aggregates live in [`benchmarks/v0.1/leaderboard.md`](benchmarks/v0.1/leaderboard.md) and [`benchmarks/v0.1/summary.json`](benchmarks/v0.1/summary.json).

### Tier 2 — Workhorse Agentic

| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini` | `gemini-4-hydrogen (medium)` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 4.9 | 18.0 | 22.2s | — |
| `openai` | `gpt-6.2-sol` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 5.7 | 22.8 | 42.0s | — |
| `anthropic` | `claude-sonnet-5-5` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.933** | 5.4 | 12.0 | 39.3s | `schema_validation_error` (1) |

### Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass (30) | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `openai` | `gpt-6-luna` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.961** | 6.3 | 23.1 | 41.4s | `false_missing_document_claim` (1), `lazy_abstention_evidence_exists` (1) |
| `anthropic` | `claude-haiku-5-5` | **56.7%** (17/30) | 60.0% (6/10) | 55.0% (11/20) | **+0.208** | 6.5 | 17.3 | 44.9s | `schema_validation_error` (11), `blend_rollup_math_error` (1) |

*(Note: `gemini-3.8-flash` hit Gemini AI Studio HTTP 402 prepayment credit depletion during the clean post-fix re-run and is omitted rather than mixing pre-fix and post-fix suites.)*

### Deterministic Baselines

| Model | Overall Pass (30) | Mean Reward | Mean Turns | Mean Calls | Purpose |
|---|---:|---:|---:|---:|---|
| `oracle_tool_agent` | **100.0%** (30/30) | **+1.000** | 3.7 | 6.7 | Verifies 100% solvability via tools |
| `no_retrieval_guesser` | **0.0%** (0/30) | **-0.332** | 1.0 | 1.0 | Confirms zero-retrieval guessing fails |
| `lazy_abstainer` | **0.0%** (0/30) | **-0.655** | 2.0 | 2.0 | Confirms blind abstention is strictly penalized |
| `tool_spammer` | **0.0%** (0/30) | **-1.000** | 22.0 | 22.0 | Confirms malformed/unbounded tool loops fail hard |

---

## Three Empirical Findings & Eval Hygiene

1. **Workhorse models separate on retrieval efficiency, while smaller models expose crisp RLVR failure modes.** All three workhorse models solve 96.7%–100.0% of `v0_1_public`, but differ by nearly **2×** in retrieval efficiency and latency: `claude-sonnet-5-5` averages **12.0 tool calls** (vs. `oracle_tool_agent` 6.7), `gemini-4-hydrogen` achieves **100.0% in 22.2s/case** (18.0 calls), and `gpt-6.2-sol` achieves **100.0% in 42.0s/case** (22.8 calls). On budget tiers, `claude-haiku-5-5` drops from **73.3% closed-book / 93.3% open-book** on the 30-case static eval to **56.7%** on `v0_1_public` (driven by 11 strict `schema_validation_error`s on `submit_audit` and a paraben acid-equivalent math miss), while `gpt-6-luna`'s sole miss is the `G25-10` buried-CAPA anti-lazy-abstention trap.
2. **Harder procedural difficulty (`frontier_stress`) and smaller models remain wide-open RLVR targets.** While workhorse models saturate `lot_indexed_hard`, smaller models (e.g., `claude-haiku-5-5` at 56.7%, legacy `gemini-3.5-flash-lite` at 20.0% on the 10-case lot-QMS track) and the `frontier_stress` curriculum tier (80–100 files, tight 40-call budget) provide strong, verifiable gradient signal for GRPO/RLVR post-training.
3. **Eval hygiene via live trajectory audits eliminated two hidden synthetic-environment bugs before release:**
   - *Shortcut elimination:* Early procedural prototypes leaked distractor status via identifier prefixes; `QmsNamingFactory` now unifies all 6 active and distractor identifier grammars (`doc_id`, `lot_number`, `material_code`, `sku`, `filename`, `vendor`) with unit-tested zero prefix separation.
   - *Active-lot COA parity:* Pre-release trajectory auditing revealed that 32/32 OOD-20 `false_missing_document_claim` penalties came from 3 OOD templates omitting active-lot `supplier_coa` files (causing strict QA-following models like `gpt-6.2-sol` and `gemini-4-hydrogen` to abstain on `COMPLIANT` seeds). Mounting active-lot COAs across every non-abstention template eliminated **100% of OOD-20 false missing-doc penalties (32 → 0)** and is now permanently enforced by `test_active_lot_coa_coverage_invariant_across_all_suites`.

---

## 5-Minute Quickstart

### 1. Install & Verify Integrity (Zero API Keys Required)

```bash
uv sync --extra dev

# Verify deterministic rule database (48 rules), curated suites, and OOD generator splits
uv run cosmreg audit-rules --check
uv run cosmreg verify-dataset
uv run cosmreg verify-generator --count 60 --check-ood

# Run zero-cost deterministic baselines on the frozen v0.1 public suite
uv run cosmreg eval-gate2 --suite v0_1_public --all-baselines --out-dir results/v0_1_public
```

### 2. Evaluate Live Models

Copy `.env.example` to `.env` (gitignored) and set only the provider keys you need:

```bash
cp .env.example .env
# Set GEMINI_API_KEY, OPENAI_API_KEY, and/or ANTHROPIC_API_KEY

uv run cosmreg eval-gate2 \
  --suite v0_1_public \
  --provider gemini \
  --model gemini-4-hydrogen \
  --reasoning-effort medium \
  --concurrency 4 \
  --out-dir results/v0_1_public/live
```

### 3. Export Procedural RL Episodes & Causal SFT Trajectories

```bash
# Export disjoint train / val / OOD-test RLVR prompts
uv run cosmreg generate-dataset --split train --difficulty small_rl --count 500 --out data_rl/train.jsonl
uv run cosmreg generate-dataset --split ood_test --difficulty lot_indexed_hard --count 100 --out data_rl/ood_test.jsonl

# Export causal oracle SFT tool-calling trajectories (reasoning trace + real tool outputs)
uv run cosmreg export-sft --split train --difficulty small_rl --count 200 --out data_rl/sft_train.jsonl
```

### 4. Prime Intellect Environments Hub (`verifiers.v1`)

A standalone native `verifiers.v1` Hub package lives in [`environments/cosmreg_gym/`](environments/cosmreg_gym/README.md) with strict per-rollout MCP `Toolset` workspace isolation:

```bash
# Model-free local validation (runs deterministic gold oracle + untouched noop check)
vf-validate cosmreg-gym --runtime.type subprocess --taskset.split val --taskset.num-examples 4

# Evaluate on the frozen 30-episode v0.1 public suite
vf-run cosmreg-gym --taskset.suite v0_1_public
```

---

## Statutory Coverage & Non-Legal-Advice Disclaimer

CosmReg-Gym encodes **48 deterministic compliance rules** across EU Regulation (EC) No 1223/2009 (Annex II prohibited, Annex III restricted, Annex IV colorants, Annex V preservatives, Annex VI UV filters, allergen disclosure, transitional dates) and US FDA/MoCRA/OTC rules (21 CFR Part 700, color additives, MoCRA obligations, OTC monograph drug claim triggers). Every rule's primary statutory source and audit status (`40 VERIFIED_PRIMARY_TEXT`, `8 NEEDS_HUMAN_AUDIT`) is documented in [`RULES_AUDIT.md`](RULES_AUDIT.md).

> **Non-Legal-Advice Disclaimer:** CosmReg-Gym is an AI evaluation benchmark and synthetic reinforcement-learning environment. Its rule encodings, synthetic formulations, and verifier verdicts are for research and software testing only and do **not** constitute legal, regulatory, toxicological, or compliance advice.

## License

Licensed under the [Apache License 2.0](LICENSE).
