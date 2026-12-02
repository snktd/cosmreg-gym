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

## CosmReg-Gym v0.2.2–v0.2.4 Leaderboard (`messy_compound`, `raw_statute`, December 2026)

> [!NOTE]
> **Intended Scope:** Tier 2 frontier models have solved the benchmark (`gpt-6.2-sol (medium)` **30/30**, `gemini-4-hydrogen (medium)` **29/30** on `v0.2.2`). **CosmReg-Gym is a small-model RLVR training gym, not a frontier ranking benchmark.** Its primary target is training and evaluating compact/open-weight models (e.g., `Qwen3.5-9B`, `Qwen3.6-35B-A3B`, and budget-tier models like `claude-haiku-5-5`) on multi-hop QMS evidence retrieval, near-boundary concentration arithmetic, and statutory compliance reasoning, with **120-episode paired `val`, `ood_test`, and `ood_heldout_only` splits** (`rollouts_per_example = 4`) ready for Stage 3.

### v0.2.4 Clean-Tree Small-Model Target (`benchmarks/v0.2.4/`, `git_commit=be94de9`, `git_dirty=False`)

With explicit reporting-basis annotations (`% w/w as ester`, `% w/w RE`, `% w/w acid eq`), unmistakable `PRODUCT_LEVEL` label-warning guidance, and the flattened `submit_audit` schema, the `v0.2.4` prompt update mechanically eliminated all **4 convention errors** observed on `v0.2.3` (`3` paraben ester-vs-acid-equivalent basis mismatches and `1` `PRODUCT_LEVEL` key mismatch → **0/30**, alongside **0** schema errors / `100.0%` Valid-JSON / `0` retries). Single-run overall pass-rate movement across the 30 matched `ood_test` episodes (`seeds 200000..200029`, `18/30 → 19/30`, `11/30` paired flips, exact two-sided McNemar `p = 1.0`) sits inside the ~1/3 per-episode sampling noise band rather than representing a statistically significant lift. Rescored diagnostic labels break down `claude-haiku-5-5 (medium)`'s **11 failures** into: **5** with allergen math errors (`allergen_rollup_math_error`), **6** with missed disclosures (`missed_allergen_disclosure`, overlapping on `G3-OD-200001` with math error and `G3-OD-200019` with `target_format_error`), and **1** abstention (`G3-OD-200023`).

| Tier | Provider | Model | Overall Pass (30) | Valid-JSON | Axis 1 (OOD Rule) | Axis 2 (EU Allergens) | Axis 3 (US MoCRA) | Mean Reward | Mean Calls | Invalid / Text-Only / Truncated | Latency (s/case) | Top Failure Tags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tier 3 (Budget / RLVR) | `anthropic` | `claude-haiku-5-5 (medium)` | **63.3%** (19/30) | **100.0%** | **96.7%** (29/30) | **66.7%** (20/30) | **100.0%** (30/30) | **+0.568** | 38.8 | `0 / 0 / 0` | 64.6s | `market_verdict_mismatch` (8), `missed_allergen_disclosure` (6), `allergen_rollup_math_error` (5) |
| Baseline | `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% (30/30) | 100.0% (30/30) | 100.0% (30/30) | **+1.000** | 7.0 | `0 / 0 / 0` | 0.0s | — |
| Baseline | `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% (0/30) | 70.0% (21/30) | 30.0% (9/30) | **-0.207** | 1.0 | `0 / 0 / 0` | 0.0s | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21) |
| Baseline | `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% (0/30) | 70.0% (21/30) | 30.0% (9/30) | **-0.638** | 2.0 | `0 / 0 / 0` | 0.0s | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (30) |
| Baseline | `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | 0.0% (0/30) | 0.0% (0/30) | 0.0% (0/30) | **-1.000** | 28.0 | `840 / 0 / 0` | 0.0s | `malformed_tool_call` (30), `max_turns_exceeded` (30) |

- **Per-family × statutory axis breakdown (`claude-haiku-5-5`, `v0.2.4`):**
  - `ood_bp3_spray_label` (`n=8`): Overall **62.5%** (5/8) — Axis 1 **100.0%** (8/8), Axis 2 **62.5%** (5/8), Axis 3 **100.0%** (8/8)
  - `ood_kojic_acid_transition` (`n=7`): Overall **71.4%** (5/7) — Axis 1 **85.7%** (6/7), Axis 2 **85.7%** (6/7), Axis 3 **100.0%** (7/7)
  - `ood_m020_sunscreen_combo` (`n=7`): Overall **71.4%** (5/7) — Axis 1 **100.0%** (7/7), Axis 2 **71.4%** (5/7), Axis 3 **100.0%** (7/7)
  - `ood_paraben_acid_eq` (`n=8`): Overall **50.0%** (4/8) — Axis 1 **100.0%** (8/8), Axis 2 **50.0%** (4/8), Axis 3 **100.0%** (8/8)
- **Replicate #2 & `avg@2` variance check (`v0.2.4` frozen prompt, `git_commit=75f2152`, `git_dirty=False`):** Running `claude-haiku-5-5 (medium)` a second time on the exact same frozen `v0.2.4` prompt and 30 `ood_test` seeds scored **76.7%** (23/30, mean reward `+0.749`, Axis 1 `29/30`, Axis 2 `24/30`, Axis 3 `30/30`, `0` retries / `0` convention errors; `missed_allergen_disclosure` 4, `allergen_rollup_math_error` 3, `missed_disallowed_combination` 1). Combining both replicates (`60` rollouts) yields **`avg@2 = 70.0%`** (42/60, bootstrap 95% CI `[56.7%, 81.7%]`, mean reward `+0.659`, Axis 1 **96.7%** `58/60`, Axis 2 **73.3%** `44/60`, Axis 3 **100.0%** `60/60`, **0/60** convention errors), with **`10/30` episodes flipping on identical code** (`pass@2 = 86.7%`, `pass^2 = 53.3%`, all `4` persistent `both_fail` episodes are EU 2023/1545 Column (i) botanical grouping-name misses)—empirically motivating Stage 3's `120 × 4` (`avg@4`) evaluation design. See [`benchmarks/v0.2.4/paired_v023_vs_v024_avg2.md`](benchmarks/v0.2.4/paired_v023_vs_v024_avg2.md) and [`benchmarks/v0.2.4/replicates/`](benchmarks/v0.2.4/replicates/).
- **Clean provenance & artifacts:** Evaluated on clean commits (`be94de9` Rep #1, `75f2152` Rep #2, both `git_dirty=False`, identical frozen prompt/generator/scoring). `gpt-6.2-sol (medium)` and `gemini-4-hydrogen (medium)` were not re-run since both already scored `100.0%` Audit Pass \| Valid JSON on `v0.2.2`. Full artifacts: [`benchmarks/v0.2.4/leaderboard.md`](benchmarks/v0.2.4/leaderboard.md), [`benchmarks/v0.2.4/summary.json`](benchmarks/v0.2.4/summary.json), [`benchmarks/v0.2.4/axis_attribution.md`](benchmarks/v0.2.4/axis_attribution.md), [`benchmarks/v0.2.4/paired_v023_vs_v024.md`](benchmarks/v0.2.4/paired_v023_vs_v024.md), [`benchmarks/v0.2.4/paired_v023_vs_v024_avg2.md`](benchmarks/v0.2.4/paired_v023_vs_v024_avg2.md), [`benchmarks/v0.2.4/trajectories/`](benchmarks/v0.2.4/trajectories/), and [`benchmarks/v0.2.4/replicates/`](benchmarks/v0.2.4/replicates/).
- **Prior `v0.2.3` flattened-schema ablation (`benchmarks/v0.2.3/`):** Flattening `submit_audit` raised `claude-haiku-5-5` Valid-JSON from `63.3% → 100.0%` (`0` retries) and overall pass rate from `33.3% → 60.0%` (`+26.67 pp`, exact McNemar `p = 0.0386`, `+0.707` mean reward; Axis 1 `86.7%`, Axis 2 `73.3%`, Axis 3 `96.7%` — see [`benchmarks/v0.2.3/leaderboard.md`](benchmarks/v0.2.3/leaderboard.md) and [`benchmarks/v0.2.3/paired_v022_vs_v023.md`](benchmarks/v0.2.3/paired_v022_vs_v023.md)).

### v0.2.2 Matched Frontier Solvability Baseline (`benchmarks/v0.2.2/`)

All three live models below were evaluated under identical matched settings on **30 unseen-rule `messy_compound` episodes** (`ood_test`, seeds `200000..200029`, `--regulation-mode raw_statute`, `--reasoning-effort medium`, `--max-tokens 16384`, `--max-schema-retries 1`, `--max-turns 28`, `--max-tool-calls 55`). Full tables, JSON aggregates, and secret-redacted per-episode trajectories live in [`benchmarks/v0.2.2/leaderboard.md`](benchmarks/v0.2.2/leaderboard.md), [`benchmarks/v0.2.2/summary.json`](benchmarks/v0.2.2/summary.json), and [`benchmarks/v0.2.2/trajectories/`](benchmarks/v0.2.2/trajectories/).

| Tier | Provider | Model | Overall Pass (30) | Valid-JSON | Audit Pass \| Valid | Retries | Compliance Failure | Mean Reward | Mean Calls | Invalid / Text-Only / Truncated | Latency (s/case) | Top Failure Tags |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tier 2 (Frontier) | `openai` | `gpt-6.2-sol (medium)` | **100.0%** (30/30) | 100.0% | **100.0%** | 0 | 0.0% | **+1.000** | 45.3 | `0 / 0 / 0` | 44.8s | — |
| Tier 2 (Frontier) | `gemini` | `gemini-4-hydrogen (medium)` | **96.7%** (29/30) | 96.7% | **100.0%** | 0 | 0.0% | **+0.933** | 40.0 | `0 / 0 / 0` | 49.8s | `max_tool_calls_exceeded` (1) |
| Tier 3 (Budget / RLVR) | `anthropic` | `claude-haiku-5-5 (medium)` | **33.3%** (10/30) | 63.3% | **52.6%** | 14 | **30.0%** | **+0.026** | 40.0 | `0 / 0 / 0` | 61.5s | `schema_validation_error` (11), `blend_rollup_math_error` (4), `missed_allergen_disclosure` (3), `cosmetic_vs_drug_claim_miss` (3) |
| Baseline | `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 7.0 | `0 / 0 / 0` | 0.0s | — |
| Baseline | `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.207** | 1.0 | `0 / 0 / 0` | 0.0s | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21) |
| Baseline | `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.638** | 2.0 | `0 / 0 / 0` | 0.0s | `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| Baseline | `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | `840 / 0 / 0` | 0.0s | `malformed_tool_call` (30), `max_turns_exceeded` (30) |

### What v0.2.2–v0.2.4 Harden (Verified by 960-Episode Adversarial CI)

- **Explicit reporting basis, `PRODUCT_LEVEL` clarity, diagnostic failure tags, & `ood_heldout_only` split (`v0.2.4`):** Every target in `Targets to Resolve` states its exact reporting basis (e.g., `PROPYLPARABEN (% w/w as ester)`, `RETINOL EQUIVALENTS (% w/w RE)`, `BENZOIC ACID EQUIVALENTS (% w/w acid eq)`), product-level label warnings explicitly mandate `PRODUCT_LEVEL`, diagnostic verifier tags separate ester/salt-vs-acid-equivalent swaps (`CONCENTRATION_BASIS_MISMATCH`), below-threshold allergen roll-up arithmetic errors (`ALLERGEN_ROLLUP_MATH_ERROR`), and joined per-substance targets (`TARGET_FORMAT_ERROR`) without changing strict pass/fail or reward scoring, a dedicated 120-episode **`ood_heldout_only`** split (`seeds 300000..300119`, 30/family) isolates the 4 held-out OOD statutes with Axis 2/3 held strictly compliant, `eval_hosted_val_ood.toml` runs `rollouts_per_example = 4` with paired `avg@k` bootstrap + sign-flip permutation + 3-axis lift in [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py), and live evals / benchmark exports enforce clean git trees unless `--allow-dirty` is passed.
- **Flattened `submit_audit` schema & targeted retry hints (`v0.2.3`):** Top-level `submit_audit` parameters (`overall_verdict`, `market_verdicts`, `violations`, `claim_audits`, `resolved_concentrations_pct`, `missing_blocking_documents`) eliminate nested `{"audit": ...}` wrapper errors (`claude-haiku-5-5` Valid-JSON `63.3% → 100.0%` with `0` retries), auto-fill `scenario_id` deterministically inside the environment, and return targeted validation hints on schema retry.
- **120-episode paired Stage 3 eval splits & statistical tooling (`v0.2.3`–`v0.2.4`):** `rl_val_120.jsonl` (`100000..100119`), `rl_ood_test_120.jsonl` (`200000..200119`), and `rl_ood_heldout_only_120.jsonl` (`300000..300119`, 30 per OOD holdout family), paired checkpoint comparison via [`scripts/compare_checkpoints.py`](scripts/compare_checkpoints.py) (Wilson 95% CIs, exact McNemar for `k = 1`, `avg@k` paired bootstrap + sign-flip permutation + 3-axis lift for `k >= 1`), and automatic `git_commit` / `git_dirty` provenance logging in every run JSON.
- **Strict EU 2023/1545 Column (i) grouping names & exact verbatim FDA `OTC000006`/`OTC000039` M020 text:** Species-only botanical INCI names no longer falsely satisfy mandatory Annex III grouping declarations; compliant EU labels print exact Column (i) grouping names, `§ M020.10`/`§ M020.20` match FDA's published `OTCMonograph_M020` text verbatim, and non-statutory operational thresholds (such as Hydroquinone `10 ppm` in `EU_ANNEX_II_1339`) are rendered separately from statutory text.
- **Zero single-number & zero single-document shortcuts (`tests/test_adversarial_eval_integrity.py`, 960 episodes):** Continuous target-first factorization eliminates BOTH raw-BOM and COA assay/potency shortcuts (`<= 0.62` 1D stump on EVERY printed feature—`bom_pct`, `coa_assay_pct`, `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`—and `<= 0.65` on Formula-Sheet-only and COA/Catalog-only 5-fold CV classifiers, including category-conditioned face vs. body slices).
- **Dense near-boundary math & realistic chemistry:** Replaces dry-powder Karl Fischer moisture with commercial aqueous/glycol solutions and Retinyl Palmitate `1.00–1.70 MIU/g` concentrates (`1 IU = 0.3 µg RE`), places ~47% of Axis 1 episodes in tight near-boundary bands (`[0.970, 0.992]×` compliant, `[1.008, 1.030]×` violating) alongside near-threshold Axis 2 multi-oil allergen roll-ups (`0.00090%–0.00097%` vs. `0.00103%–0.00112%`), and decouples Axis 2-only and Axis 3-only violations across `2025-01..2027-07` transition dates and both `market_action` values.
- **Cross-provider harness parity & Stage 3 readiness:** Uniform `16,384` default output token budget (`--max-tokens`), matched `--reasoning-effort medium` across Anthropic/Gemini/OpenAI, per-turn `stop_reason`/`finish_reason` logging (`0` invalid tools, `0` text-only turns, `0` truncations across all live `v0.2.2`, `v0.2.3`, and `v0.2.4` episodes), `48k`/`8k` Stage 3 RL configs, and worked-arithmetic SFT warm-start traces.

---

## Superseded v0.2.0 Historical Archive (`benchmarks/v0.2/`)

> [!WARNING]
> **Superseded (`v0.2.0` Historical / Invalidated Answer Key):** Retained in [`benchmarks/v0.2/`](benchmarks/v0.2/) for git reproducibility only. External auditing found that **25/30** frozen `v0.2.0` EU labels printed species-only botanical names without mandated Reg (EU) 2023/1545 Annex III Column (i) grouping names (under strict Column (i) grading via [`scripts/rescore_v02_offline.py`](scripts/rescore_v02_offline.py), frozen `v0.2.0` scores drop to `gpt-6.2-sol` **7/30**, `gemini-4-hydrogen` **5/30**, and `oracle_tool_agent` **5/30**), and the `v0.2.0` generator had a raw-BOM threshold shortcut. Use **`benchmarks/v0.2.4/`** and **`benchmarks/v0.2.2/`** above for all current comparisons.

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

1. **Tier 2 frontier models have solved the benchmark; `CosmReg-Gym` is a small-model RLVR training gym, not a frontier ranking benchmark.**
   - *Frontier solvability check (`v0.2.2`):* Under matched `--reasoning-effort medium` and `--max-tokens 16384`, `gpt-6.2-sol (medium)` achieves **100.0% (30/30)** (`45.3` tool calls) and `gemini-4-hydrogen (medium)` achieves **96.7% (29/30)** (`100.0%` Audit Pass Given Valid JSON, `40.0` tool calls, single `max_tool_calls_exceeded` miss on `G3-OD-200022`). This confirms every hardened episode is cleanly solvable without shortcuts, while leaving no meaningful accuracy discrimination among Tier 2 frontier models.
   - *Clean small-model RLVR target (`v0.2.4`, `git_commit=be94de9`, `git_dirty=False`):* With flattened `submit_audit`, explicit reporting basis, and unmistakable `PRODUCT_LEVEL` guidance, `claude-haiku-5-5 (medium)` achieves **100.0% Valid-JSON** (`0` retries) and eliminates all **4 convention errors** (`3` paraben ester-vs-acid-eq basis mismatches + `1` `PRODUCT_LEVEL` key mismatch → `0/30`), recording **63.3% (19/30)** overall (single-run delta vs. `v0.2.3`'s `18/30` has `11/30` flips, exact McNemar `p = 1.0`, sitting inside ~1/3 per-episode sampling noise; Rep #2 scores `23/30` for **`avg@2 = 70.0%`** with `10/30` identical-prompt flips). Rep #1's **11 failures** comprise **5** with allergen math errors (`allergen_rollup_math_error`), **6** with missed disclosures (`missed_allergen_disclosure`, overlapping on `G3-OD-200001` with math error and `G3-OD-200019` with `target_format_error`), and **1** abstention (`G3-OD-200023`). Combined with the **120-episode paired `val`, `ood_test`, and `ood_heldout_only` splits** (`rollouts_per_example = 4`), this provides a clean, shortcut-free target for Stage 3 open-weight GRPO training.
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

**Regulatory Provenance & Limitations:** Encoded rules are verified against primary EUR-Lex and FDA text, while an independent human cosmetic safety assessor spot-check of [`RULES_AUDIT.md`](RULES_AUDIT.md) remains an open external QA item.

> **Non-Legal-Advice Disclaimer:** CosmReg-Gym is an AI evaluation benchmark and synthetic reinforcement-learning environment. Its rule encodings, synthetic formulations, and verifier outputs are for research and software testing only and do **not** constitute legal, regulatory, toxicological, or compliance advice.

## License

Licensed under the [Apache License 2.0](LICENSE).
