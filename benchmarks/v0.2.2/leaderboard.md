# CosmReg-Gym v0.2.2 — Benchmark Leaderboard (December 2026)

- **Suite:** `gate3_ood_test_messy_compound` (30 episodes) | **Regulation Mode:** `raw_statute` | **Max Schema Retries:** `1` (`-0.10` penalty/retry)
- **Budgets:** `--max-turns 28`, `--max-tool-calls 55`, deterministic verifier reward in `[-1.0, +1.0]`.

## Tier 2 — Workhorse Agentic

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `openai` | `gpt-6.2-sol (medium)` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 7.1 | 45.3 | 0 | 0 | 0 | 44.8s | 4,853,401 | — |
| `gemini` | `gemini-4-hydrogen (medium)` | **96.7%** (29/30) | 96.7% | 100.0% | 0 | 0.0% | **+0.933** | 7.7 | 40.0 | 0 | 0 | 0 | 49.8s | 5,056,881 | `max_tool_calls_exceeded` (1) |

## Tier 3 — Current Budget (RLVR Targets)

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `anthropic` | `claude-haiku-5-5 (medium)` | **33.3%** (10/30) | 63.3% | 52.6% | 14 | 30.0% | **+0.026** | 10.2 | 40.0 | 0 | 0 | 0 | 61.5s | 9,257,980 | `schema_validation_error` (11), `blend_rollup_math_error` (4), `cosmetic_vs_drug_claim_miss` (3) |

## Deterministic Baselines

| Provider | Model | Overall Pass Rate | Valid-JSON Rate | Audit Pass Rate (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Invalid Tools | Text-Only Turns | Truncated Turns | Latency (s/case) | Total Tokens | Top Failure Tags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mock` | `oracle_tool_agent` | **100.0%** (30/30) | 100.0% | 100.0% | 0 | 0.0% | **+1.000** | 4.0 | 7.0 | 0 | 0 | 0 | 0.0s | — | — |
| `mock` | `no_retrieval_guesser` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.207** | 1.0 | 1.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `cosmetic_vs_drug_claim_miss` (21), `market_verdict_mismatch` (16) |
| `mock` | `lazy_abstainer` | **0.0%** (0/30) | 100.0% | 0.0% | 0 | 100.0% | **-0.638** | 2.0 | 2.0 | 0 | 0 | 0 | 0.0s | — | `blend_rollup_math_error` (30), `lazy_abstention_evidence_exists` (30), `market_verdict_mismatch` (30) |
| `mock` | `tool_spammer` | **0.0%** (0/30) | 0.0% | — | 0 | 0.0% | **-1.000** | 28.0 | 28.0 | 840 | 0 | 0 | 0.0s | — | `malformed_tool_call` (30), `max_turns_exceeded` (30) |
