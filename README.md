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
| **3. Procedural RL Environment** | Infinite seeded episodes across disjoint `train`, `val`, and unseen-rule `ood_test` splits (`small_rl`, `lot_indexed_hard`, `frontier_stress`, `messy_compound`) + native Prime Intellect `verifiers.v1` package | Reinforcement learning (GRPO/RLVR) and supervised tool-use fine-tuning (SFT) with 4 held-out law families reserved strictly for testing |

---

## CosmReg-Gym v0.2.2 Matched Leaderboard (`messy_compound`, `raw_statute`, December 2026)

All three live models are evaluated under identical matched settings on **30 unseen-rule `messy_compound` episodes** (`ood_test`, seeds `200000..200029`, `--regulation-mode raw_statute`, `--reasoning-effort medium`, `--max-tokens 16384`, `--max-schema-retries 1`, `--max-turns 28`, `--max-tool-calls 55`). Full tables, JSON aggregates, and secret-redacted per-episode trajectories live in [`benchmarks/v0.2.2/leaderboard.md`](benchmarks/v0.2.2/leaderboard.md), [`benchmarks/v0.2.2/summary.json`](benchmarks/v0.2.2/summary.json), and [`benchmarks/v0.2.2/trajectories/`](benchmarks/v0.2.2/trajectories/).

| Tier | Provider | Model | Overall Pass (30) | Valid-JSON | Audit Pass \| Valid | Retries | Compliance Failure | Mean Reward | Mean Calls | Invalid / Text-Only / Truncated | Latency (s/case) | Top Failure Tags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tier 2 (Frontier) | `openai` | `gpt-6.2-sol (medium)` | **100.0%** (30/30) | 100.0% | **100.0%** | 0 | 0.0% | **+1.000** | 45.3 | `0 / 0 / 0` | 44.8s | — |
| Tier 2 (Frontier) | `gemini` | `gemini-4-hydrogen (medium)` | **96.7%** (29/30) | 96.7% | **100.0%** | 0 | 0.0% | **+0.933** | 40.0 | `0 / 0 / 0` | 49.8s | `max_tool_calls_exceeded` (1) |
| Tier 3 (Budget / RLVR) | `anthropic` | `claude-haiku-5-5 (medium)` | **33.3%** (10/30) | 63.3% | **52.6%** | 14 | **30.0%** | **+0.026** | 40.0 | `0 / 0 / 0` | 61.5s | `schema_validation_error` (11), `blend_rollup_math_error` (4), `missed_allergen_disclosure` (3), `cosmetic_vs_drug_claim_miss` (3) |
| Baseline | `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 7.0 | `0 / 0 / 0` | 0.0s | — |
| Baseline | `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.207** | 1.0 | `0 / 0 / 0` | 0.0s | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21) |
| Baseline | `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.638** | 2.0 | `0 / 0 / 0` | 0.0s | `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| Baseline | `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | `840 / 0 / 0` | 0.0s | `malformed_tool_call` (30), `max_turns_exceeded` (30) |

### What v0.2.2 Hardens (Verified by 960-Episode Adversarial CI)

- **Strict EU 2023/1545 Column (i) grouping names & exact verbatim FDA `OTC000006`/`OTC000039` M020 text:** Species-only botanical INCI names no longer falsely satisfy mandatory Annex III grouping declarations; compliant EU labels print exact Column (i) grouping names, `§ M020.10`/`§ M020.20` match FDA's published `OTCMonograph_M020` text verbatim, and non-statutory operational thresholds (such as Hydroquinone `10 ppm` in `EU_ANNEX_II_1339`) are rendered separately from statutory text.
- **Zero single-number & zero single-document shortcuts (`tests/test_adversarial_eval_integrity.py`, 960 episodes):** Continuous target-first factorization eliminates BOTH raw-BOM and COA assay/potency shortcuts (`<= 0.62` 1D stump on EVERY printed feature—`bom_pct`, `coa_assay_pct`, `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`—and `<= 0.65` on Formula-Sheet-only and COA/Catalog-only 5-fold CV classifiers, including category-conditioned face vs. body slices).
- **Dense near-boundary math & realistic chemistry:** Replaces dry-powder Karl Fischer moisture with commercial aqueous/glycol solutions and Retinyl Palmitate `1.00–1.70 MIU/g` concentrates (`1 IU = 0.3 µg RE`), places ~47% of Axis 1 episodes in tight near-boundary bands (`[0.970, 0.992]×` compliant, `[1.008, 1.030]×` violating) alongside near-threshold Axis 2 multi-oil allergen roll-ups (`0.00090%–0.00097%` vs. `0.00103%–0.00112%`), and decouples Axis 2-only and Axis 3-only violations across `2025-01..2027-07` transition dates and both `market_action` values.
- **Cross-provider harness parity & Stage 3 readiness:** Uniform `16,384` default output token budget (`--max-tokens`), matched `--reasoning-effort medium` across Anthropic/Gemini/OpenAI, per-turn `stop_reason`/`finish_reason` logging (`0` invalid tools, `0` text-only turns, `0` truncations across all 90 live `v0.2.2` episodes), `48k`/`8k` Stage 3 RL configs, and worked-arithmetic SFT warm-start traces.

---

## Superseded v0.2.0 Historical Archive (`benchmarks/v0.2/`)

> [!WARNING]
> **Superseded (`v0.2.0` Historical / Invalidated Answer Key):** Retained in [`benchmarks/v0.2/`](benchmarks/v0.2/) for git reproducibility only. External auditing found that **25/30** frozen `v0.2.0` EU labels printed species-only botanical names without mandated Reg (EU) 2023/1545 Annex III Column (i) grouping names (under strict Column (i) grading via [`scripts/rescore_v02_offline.py`](scripts/rescore_v02_offline.py), frozen `v0.2.0` scores drop to `gpt-6.2-sol` **7/30**, `gemini-4-hydrogen` **5/30**, and `oracle_tool_agent` **5/30**), and the `v0.2.0` generator had a raw-BOM threshold shortcut. Use **`benchmarks/v0.2.2/`** above for all current comparisons.

---

## Frozen v0.1.1 Public Leaderboard (`v0_1_public`, November 2026)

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

1. **Frontier solvability verified without shortcuts, alongside substantial small-model / RLVR headroom (`v0.2.2`).**
   - *Tier 2 frontier models:* Under matched `--reasoning-effort medium` and `--max-tokens 16384`, `gpt-6.2-sol (medium)` achieves **100.0% (30/30)** (`45.3` tool calls) and `gemini-4-hydrogen (medium)` achieves **96.7% (29/30)** (`100.0%` Audit Pass Given Valid JSON, `40.0` tool calls, single `max_tool_calls_exceeded` miss on `G3-OD-200022`). Accuracy is saturated at Tier 2 frontier level—confirming every hardened `v0.2.2` episode is cleanly solvable—while tool-call efficiency remains **~6× above the oracle (`7.0` calls)**.
   - *Small-model / RLVR training headroom:* `claude-haiku-5-5 (medium)` drops to **33.3% (10/30)** overall and **52.6%** Audit Pass Given Valid JSON (`+0.026` mean reward, `30.0%` pure compliance failures, `0` output truncations, `0` invalid tool calls)—falling to `12.5%` (`1/8`) on nested paraben stoichiometry (`ood_paraben_acid_eq`) and `14.3%` (`1/7`) on FDA M020 sunscreen combinations (`ood_m020_sunscreen_combo`). All 11 schema errors were model-side wrapping mistakes (`8` double-wrapped `{"audit": {"audit": ...}}`, `3` stringified JSON). This establishes a concrete, shortcut-free target for Stage 3 open-weight GRPO training.
2. **Adversarial trajectory & dataset audits caught and fixed environment shortcuts permanently:**
   - *Uniform file naming & metadata symmetry:* `QmsNamingFactory` shares identical naming patterns across active and distractor document IDs, batch lots, warehouse receiving ledgers, bilingual COA/GC-MS packets, lot-opaque filenames, SKUs, and vendors (enforced by unit tests).
   - *Full-chain zero-shortcut & document isolation:* Every printed numeric feature (`bom_pct`, `coa_assay_pct`, `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`) scores `<= 0.62` on 1D stumps and Formula-only / COA-only 5-fold CV classifiers score `<= 0.65` across 960 generated episodes.
   - *Complete multi-hop batch lab certificates:* Every non-abstention template mounts matching active-lot COAs/GC-MS certs traceable through `Master Formula (RCV-*) → Receiving Ledger (VL-*) → Active Packet`, permanently enforced by `test_active_lot_coa_coverage_invariant_across_all_suites`.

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
