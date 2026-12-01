# CosmReg-Gym v0.2.0 — Superseded Historical Leaderboard (November 2026)

> [!WARNING]
> **Superseded (`v0.2.0` Historical / Invalidated Answer Key):** Retained untouched for git reproducibility only. External auditing found that **25/30** frozen `v0.2.0` EU labels printed species-only botanical names without mandated Reg (EU) 2023/1545 Annex III Column (i) grouping names (under strict Column (i) grading, frozen `v0.2.0` scores drop to `gpt-6.2-sol` **7/30**, `gemini-4-hydrogen` **5/30**, and `oracle_tool_agent` **5/30**), and the `v0.2.0` generator had a raw-BOM threshold shortcut. Both defects—plus the `v0.2.1` COA assay range shortcut—are eliminated in **`v0.2.2`**.

- **Suite:** `gate3_ood_test_messy_compound` (30 episodes) | **Regulation Mode:** `raw_statute` | **Max Schema Retries:** `1` (`-0.10` penalty/retry)
- **Budgets:** `--max-turns 28`, `--max-tool-calls 55`, deterministic verifier reward in `[-1.0, +1.0]`.

## Tier 2 — Workhorse Agentic

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini` | `gemini-4-hydrogen (medium)` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 7.7 | 40.0 | 50.8s | 4,854,726 | — |
| `openai` | `gpt-6.2-sol` | **90.0%** (27/30) | 96.7% | 93.1% | 0 | 6.7% | **+0.883** | 7.0 | 46.3 | 66.8s | 4,468,169 | `false_positive_flag` (2), `market_verdict_mismatch` (2), `max_tool_calls_exceeded` (1) |

## Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `anthropic` | `claude-haiku-5-5` | **40.0%** (12/30) | 80.0% | 50.0% | 13 | 40.0% | **+0.252** | 10.0 | 36.3 | 60.5s | 8,609,766 | `malformed_tool_call` (12), `schema_validation_error` (6), `blend_rollup_math_error` (4) |

## Deterministic Baselines

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 4.0 | 7.0 | 0.0s | — | — |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.260** | 1.0 | 1.0 | 0.0s | — | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (23), `market_verdict_mismatch` (16) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.680** | 2.0 | 2.0 | 0.0s | — | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | 28.0 | 0.0s | — | `malformed_tool_call` (30), `max_turns_exceeded` (30) |
