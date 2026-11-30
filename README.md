# CosmReg-Gym

**CosmReg-Gym** is a deterministic benchmark and reinforcement-learning environment for evaluating AI agents on EU and US skincare compliance (**EU Regulation (EC) No 1223/2009** and **US FDA cosmetics / OTC drug rules**). Agents investigate simulated company document folders (recipes, supplier lab certificates, label drafts, change notices, and QA emails), calculate final ingredient percentages, check statutory limits, and submit a structured audit report. Every run is graded deterministically in `[-1.0, +1.0]` by an exact Python rule engine—no LLM-as-a-judge.

---

## How an Episode Works

1. **Read the request:** The agent receives a product launch request (product name, target market such as EU or US, product type, and launch date).
2. **Search company files:** The agent uses 6 tools to browse and search a simulated document repository of 15–100 files—including recipes (bills of materials), supplier lab certificates (COAs), fragrance allergen sheets, product labels, and distractor files from unrelated products or older batches.
3. **Trace batches and do the math:** Lab certificates are indexed by raw-material batch lot numbers rather than finished product names. The agent must match batch IDs from the recipe, expand multi-component supplier blends, convert units (`% w/w`, `ppm`, `kg`, `g`, `% v/v` with specific gravity), and check applicable EU/US rules.
4. **Submit a verdict:** The agent calls `submit_audit` with `COMPLIANT`, `NON_COMPLIANT` (with exact statutory rule IDs and calculated concentrations), or `INSUFFICIENT_EVIDENCE` if a required batch certificate is genuinely missing.

**Unified 6-tool interface:** `list_qms_documents`, `read_document`, `search_qms_text`, `search_supplier_catalog`, `lookup_regulation`, and `submit_audit`.

---

## Benchmark & Training Tracks

| Track | What's Included | Purpose |
|---|---|---|
| **1. Static Compliance Eval** | 30 single-turn audits (all documents provided upfront) | Fast check of concentration math, blend rollups, and cosmetic-vs-drug claim rules |
| **2. Multi-Turn Document Benchmark** | 25 hand-written multi-turn audits (15 standard + 10 hard 60–80 file lot-indexed cases) plus the frozen 30-case **`v0_1_public`** suite | Tests file search, batch matching, regulatory effective dates, dual-market rules, and knowing when evidence is missing |
| **3. Procedural RL Environment** | Infinite seeded episodes across disjoint `train`, `val`, and unseen-rule `ood_test` splits (`small_rl`, `lot_indexed_hard`, `frontier_stress`) + native Prime Intellect `verifiers.v1` package | Reinforcement learning (GRPO/RLVR) and supervised tool-use fine-tuning (SFT) with 4 held-out law families reserved strictly for testing |

---

## Frozen Public Leaderboard (`v0_1_public`, November 2026)

All models are evaluated identically on the frozen 30-episode **`v0_1_public`** suite: **10 hand-written 60–80 file audits** (`Curated Lot-QMS`) + **20 fixed-seed unseen-rule procedural audits** (`OOD-20`, seeds `200000..200019`), with `--max-turns 22` and `--max-tool-calls 45`. Full tables, JSON aggregates, secret-redacted per-episode trajectories, and the deterministic aggregation script are in [`benchmarks/v0.1/leaderboard.md`](benchmarks/v0.1/leaderboard.md), [`benchmarks/v0.1/summary.json`](benchmarks/v0.1/summary.json), [`benchmarks/v0.1/trajectories/`](benchmarks/v0.1/trajectories/), and [`scripts/aggregate_benchmarks.py`](scripts/aggregate_benchmarks.py).

### Workhorse Models

| Provider | Model | Overall Pass (30) | Curated (10) | Unseen Rules (20) | Mean Reward | Mean Turns | Mean Tool Calls | Latency (s/case) | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini` | `gemini-4-hydrogen (medium)` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 4.9 | 18.0 | 22.2s | — |
| `openai` | `gpt-6.2-sol` | **100.0%** (30/30) | 100.0% (10/10) | 100.0% (20/20) | **+1.000** | 5.7 | 22.8 | 42.0s | — |
| `anthropic` | `claude-sonnet-5-5` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.933** | 5.4 | 12.0 | 39.3s | `schema_validation_error` (1) |

### Budget Models (RL Training Targets)

| Provider | Model | Overall Pass (30) | Curated (10) | Unseen Rules (20) | Mean Reward | Mean Turns | Mean Tool Calls | Latency (s/case) | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `openai` | `gpt-6-luna` | **96.7%** (29/30) | 90.0% (9/10) | 100.0% (20/20) | **+0.961** | 6.3 | 23.1 | 41.4s | `false_missing_document_claim` (1), `lazy_abstention_evidence_exists` (1) |
| `anthropic` | `claude-haiku-5-5` | **56.7%** (17/30) | 60.0% (6/10) | 55.0% (11/20) | **+0.208** | 6.5 | 17.3 | 44.9s | `schema_validation_error` (11), `blend_rollup_math_error` (1) |

*(Note: `gemini-3.8-flash` hit Gemini AI Studio HTTP 402 prepayment credit depletion during the clean post-fix re-run and is omitted rather than mixing pre-fix and post-fix suites.)*

### Sanity-Check Baselines

| Bot | Overall Pass (30) | Mean Reward | Mean Turns | Mean Tool Calls | What It Verifies |
|---|---:|---:|---:|---:|---|
| `oracle_tool_agent` | **100.0%** (30/30) | **+1.000** | 3.7 | 6.7 | Every case is 100% solvable using the tools |
| `no_retrieval_guesser` | **0.0%** (0/30) | **-0.332** | 1.0 | 1.0 | Guessing without reading files fails |
| `lazy_abstainer` | **0.0%** (0/30) | **-0.655** | 2.0 | 2.0 | Blindly claiming "missing documents" is penalized |
| `tool_spammer` | **0.0%** (0/30) | **-1.000** | 22.0 | 22.0 | Malformed or looping tool calls hit minimum reward |

---

## Key Findings & Benchmark Hygiene

1. **Tool efficiency separates strong models, while smaller models show clear RL training headroom.** Workhorse models pass 96.7%–100.0% of `v0_1_public`, but differ by nearly **2×** in tool calls and speed: `claude-sonnet-5-5` uses **12.0 calls/case** (closest to the oracle's 6.7), `gemini-4-hydrogen` reaches **100.0% in 22.2s/case** (18.0 calls), and `gpt-6.2-sol` reaches **100.0% in 42.0s/case** (22.8 calls). Smaller models leave substantial room for RL: `claude-haiku-5-5` drops from **73.3% closed-book / 93.3% open-book** on single-turn audits to **56.7%** on multi-turn `v0_1_public` (11 strict JSON schema errors on `submit_audit` plus a paraben rollup math error), and `gpt-6-luna`'s only miss is giving up early when a fragrance certificate is buried inside a change-control packet (`G25-10`).
2. **Harder difficulty tiers keep headroom open.** Beyond `lot_indexed_hard`, the `frontier_stress` preset scales repositories to 80–100 files under a tighter 40-call budget, providing verifiable reward signal for training smaller models via GRPO/RLVR.
3. **Live trajectory audits caught and fixed two synthetic-environment bugs before v0.1 release:**
   - *Uniform file naming:* Early generated episodes used distinct prefixes for distractor files; `QmsNamingFactory` now shares identical naming patterns across active and distractor document IDs, batch lots, material codes, SKUs, filenames, and vendors (enforced by unit tests).
   - *Complete batch lab certificates:* Pre-release log inspection showed that 32/32 false missing-document penalties on `OOD-20` came from 3 templates omitting supplier lab certificates for active ingredients—causing strict rule-following models (`gpt-6.2-sol`, `gemini-4-hydrogen`) to abstain on compliant products. Mounting matching lab certificates across every non-abstention template reduced those artifacts from **32 → 0** and is now permanently enforced by `test_active_lot_coa_coverage_invariant_across_all_suites`.

---

## 5-Minute Quickstart

### 1. Install & Run Local Checks (No API Keys Needed)

```bash
uv sync --extra dev

# Verify the 48 statutory rules, curated suites, and procedural generator
uv run cosmreg audit-rules --check
uv run cosmreg verify-dataset
uv run cosmreg verify-generator --count 60 --check-ood

# Run the 4 deterministic sanity-check bots on the frozen 30-case suite
uv run cosmreg eval-gate2 --suite v0_1_public --all-baselines --out-dir results/v0_1_public
```

### 2. Evaluate Live Models

Copy `.env.example` to `.env` (gitignored) and add only the API keys you want to test:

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

### 3. Export RL & Fine-Tuning Datasets

```bash
# Export disjoint train and unseen-rule test prompts for RL training
uv run cosmreg generate-dataset --split train --difficulty small_rl --count 500 --out data_rl/train.jsonl
uv run cosmreg generate-dataset --split ood_test --difficulty lot_indexed_hard --count 100 --out data_rl/ood_test.jsonl

# Export step-by-step tool-calling trajectories for supervised fine-tuning (SFT)
uv run cosmreg export-sft --split train --difficulty small_rl --count 200 --out data_rl/sft_train.jsonl
```

### 4. Prime Intellect Environments Hub (`verifiers.v1`)

A standalone `verifiers.v1` package with per-rollout workspace isolation lives in [`environments/cosmreg_gym/`](environments/cosmreg_gym/README.md):

```bash
# Validate locally without an LLM or Prime API key (runs gold oracle + untouched noop check)
vf-validate cosmreg-gym --runtime.type subprocess --taskset.split val --taskset.num-examples 4

# Evaluate on the frozen 30-case public suite
vf-run cosmreg-gym --taskset.suite v0_1_public
```

---

## Statutory Rules & Non-Legal-Advice Disclaimer

CosmReg-Gym encodes **48 deterministic compliance rules** across EU Regulation (EC) No 1223/2009 (banned/restricted substances, preservatives, UV filters, **45 of 81** Reg (EU) 2023/1545 fragrance allergen entries with `2026-08-01` / `2028-08-01` transition dates, and transition deadlines) and US FDA cosmetics/OTC rules (21 CFR Part 700, heavy-metal limits, MoCRA labeling/reporting, OTC sunscreen and acne active rules). Every rule's source citation and verification status (`45 VERIFIED_PRIMARY_TEXT`, `3 NEEDS_HUMAN_AUDIT`) is listed in [`RULES_AUDIT.md`](RULES_AUDIT.md). The 3 rules outside the core primary-verified set—kept flagged `NEEDS_HUMAN_AUDIT` for ongoing legal review—are `EU_ANNEX_III_98` (Salicylic Acid consolidated product-type caps subject to post-2024 SCCS/Omnibus amendments), `EU_ANNEX_II_1339` (Hydroquinone, which uses a benchmark 10 ppm operational trace impurity cutoff where Reg (EU) 2024/996 states "unavoidable trace level"), and `US_FDA_LEAD_GUIDANCE` (non-binding 2016 FDA 10 ppm guidance and stricter state-level overlays).

> **Non-Legal-Advice Disclaimer:** CosmReg-Gym is an AI evaluation benchmark and synthetic reinforcement-learning environment. Its rule encodings, synthetic formulations, and verifier outputs are for research and software testing only and do **not** constitute legal, regulatory, toxicological, or compliance advice.

## License

Licensed under the [Apache License 2.0](LICENSE).
