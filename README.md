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

## Superseded v0.2.0 Historical Leaderboard (`messy_compound`, `raw_statute`, November 2026)

> [!WARNING]
> **Superseded (`v0.2.0` Historical / Invalidated Answer Key):** Retained in [`benchmarks/v0.2/`](benchmarks/v0.2/) for git reproducibility only. External auditing found that **25/30** frozen `v0.2.0` EU labels printed species-only botanical names without mandated Reg (EU) 2023/1545 Annex III Column (i) grouping names (under strict Column (i) grading via [`scripts/rescore_v02_offline.py`](scripts/rescore_v02_offline.py), frozen `v0.2.0` scores drop to `gpt-6.2-sol` **7/30**, `gemini-4-hydrogen` **5/30**, and `oracle_tool_agent` **5/30**), and the `v0.2.0` generator had a raw-BOM threshold shortcut. Both defects—plus the `v0.2.1` COA assay range shortcut—are eliminated in **`v0.2.2`** below.

CosmReg-Gym **v0.2.0** introduced three structural upgrades over v0.1:
1. **Default `raw_statute` regulatory retrieval:** `lookup_regulation` returns verbatim EU Annex / US CFR legal text (no pre-digested RE/paraben conversion tables or algebraic spoilers), with `--regulation-mode open_book_summary` preserved for v0.1 backward compatibility.
2. **Split format vs. compliance diagnostics (`max_schema_retries=1`):** One Pydantic validation retry (`-0.10` penalty) separates **Valid-JSON Rate** from **Audit Pass Rate (Given Valid JSON)** and **Compliance Failure Rate**.
3. **Multi-axis `messy_compound` preset (75–105 QMS files, 2–3 simultaneous compliance axes):** True 2-hop warehouse indirection (`Master Formula RCV-*/PO-* → Receiving Ledger → Vendor Lot VL-* → Multi-Lot COA/GC-MS Packet`), bilingual EN/FR/DE supplier packets with mixed units (`% w/w`, `ppm`, `mg/kg`, `g/kg`, `mg/100g`), signed-older vs. unsigned-newer `DRAFT` conflicts, and **45 of 81** Reg (EU) 2023/1545 fragrance allergens with `2026-08-01` / `2028-08-01` transition dates.

All closed-model scores below are from the **superseded `v0.2.0` run** on **30 unseen-rule `messy_compound` episodes** (`ood_test`, seeds `200000..200029`, `--regulation-mode raw_statute`, `--max-schema-retries 1`, `--max-turns 28`, `--max-tool-calls 55`). Full historical `v0.2.0` JSON aggregates and secret-redacted per-episode trajectories live in [`benchmarks/v0.2/leaderboard.md`](benchmarks/v0.2/leaderboard.md), [`benchmarks/v0.2/summary.json`](benchmarks/v0.2/summary.json), and [`benchmarks/v0.2/trajectories/`](benchmarks/v0.2/trajectories/).

| Tier | Provider | Model | Overall Pass (30) | Valid-JSON | Audit Pass \| Valid | Retries | Compliance Failure | Mean Reward | Mean Calls | Latency (s/case) | Top Failure Tags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Workhorse | `gemini` | `gemini-4-hydrogen (medium)` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 40.0 | 50.8s | — |
| Workhorse | `openai` | `gpt-6.2-sol` | **90.0%** (27/30) | 96.7% | 93.1% | 0 | 6.7% | **+0.883** | 46.3 | 66.8s | `false_positive_flag` (2), `market_verdict_mismatch` (2), `max_tool_calls_exceeded` (1) |
| Budget (RLVR) | `anthropic` | `claude-haiku-5-5` | **40.0%** (12/30) | 80.0% | **50.0%** | 13 | **40.0%** | **+0.252** | 36.3 | 60.5s | `malformed_tool_call` (12), `schema_validation_error` (6), `blend_rollup_math_error` (4) |
| Baseline | `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 7.0 | 0.0s | — |
| Baseline | `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.260** | 1.0 | 0.0s | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (23) |
| Baseline | `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.680** | 2.0 | 0.0s | `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| Baseline | `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | 0.0s | `malformed_tool_call` (30), `max_turns_exceeded` (30) |

*(Historical note: On the first 10 episodes `seeds 200000..200009` of the superseded `v0.2.0` suite, `anthropic/claude-sonnet-5-5` scored **70.0%** (`7/10`, `100.0%` Valid-JSON, `0` retries, `+0.925` mean reward, `25.6` calls) before API credits ran out on the remaining 20 episodes; it is omitted from the 30-episode table above.)*

### v0.2.2 Hardening Release (For Stage 3 Open-Weight RL)

**v0.2.2** hardens the statutory rules, `messy_compound` generator, cross-provider harness, and Stage 3 RL configs/SFT traces while keeping [`benchmarks/v0.2/`](benchmarks/v0.2/) frozen as the superseded `v0.2.0` archive (no new closed-model `v0.2.2` scores are claimed yet):
- **Strict EU 2023/1545 Column (i) grouping names & exact verbatim FDA `OTC000006`/`OTC000039` M020 text:** Species-only botanical INCI names no longer falsely satisfy mandatory Annex III grouping declarations; compliant EU labels print exact Column (i) grouping names, and `§ M020.10`/`§ M020.20` match FDA's published `OTCMonograph_M020` text verbatim.
- **Zero single-number & zero single-document shortcuts (`tests/test_adversarial_eval_integrity.py`, 960 episodes):** Continuous target-first factorization eliminates BOTH raw-BOM and COA assay/potency shortcuts (`<= 0.62` 1D stump on EVERY printed feature—`bom_pct`, `coa_assay_pct`, `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`—and `<= 0.65` on Formula-Sheet-only and COA/Catalog-only 5-fold CV classifiers, including category-conditioned face vs. body slices).
- **Dense near-boundary math & realistic chemistry:** Replaces dry-powder Karl Fischer moisture with commercial aqueous/glycol solutions and Retinyl Palmitate `1.00–1.70 MIU/g` concentrates (`1 IU = 0.3 µg RE`), places ~48% of Axis 1 episodes in the tight near-boundary bands (`[0.970, 0.992]×` compliant, `[1.008, 1.030]×` violating) alongside near-threshold Axis 2 multi-oil allergen roll-ups (`0.00090%–0.00097%` vs. `0.00103%–0.00112%`), and decouples Axis 2-only and Axis 3-only violations across `2025-01..2027-07` transition dates and both `market_action` values.
- **Cross-provider harness parity & Stage 3 readiness:** Uniform `16,384` default output token budget (`--max-tokens`), per-turn `stop_reason`/`finish_reason` logging, explicit separation of `text_only_turns` and `output_truncated_turns` (`FailureTag.OUTPUT_TRUNCATED`) from `invalid_tool_calls`, `48k`/`8k` Stage 3 RL configs, and worked-arithmetic SFT warm-start traces.
- **Deterministic `v0.2.2` baselines (`ood_test`, 30 `messy_compound` episodes):** `oracle_tool_agent` **100.0% (30/30)** (`+1.000`, `4.0` turns, `7.0` calls); `no_retrieval_guesser`, `lazy_abstainer`, and `tool_spammer` all **0.0% (0/30)**.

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

1. **Full-chain shortcut elimination & near-boundary hardening (`v0.2.2`).** On v0.1 (`v0_1_public`), workhorse models hit `96.7%–100.0%` and `claude-haiku-5-5` failed mostly on one-shot JSON formatting (`56.7%`). Our subsequent `v0.2.0` `messy_compound` pilot (`benchmarks/v0.2/`) is **superseded** due to an EU 2023/1545 botanical label key bug and residual BOM/COA single-number shortcuts; **v0.2.2** fixes those root causes with symmetric full-width factorization, near-boundary concentration density, and a permanent 960-episode adversarial CI gate. Matched 3-model compliance headroom (`claude-haiku-5-5`, `gemini-4-hydrogen`, `gpt-6.2-sol` at matched `--reasoning-effort medium` and `--max-tokens 16384`) will be reported once `benchmarks/v0.2.2/` is populated.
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
