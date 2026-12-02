# CosmReg-Gym (`cosmreg-gym`)

Deterministic multi-turn cosmetics regulatory compliance RL environment targeting **EU Regulation (EC) No 1223/2009** and **US FDA / MoCRA / OTC Monographs**, built natively for **Prime Intellect `verifiers.v1`**.

## What Agents Do

Each episode drops the agent into an isolated, lot-indexed Quality Management System (QMS) repository containing 25–105 messy technical files (BOMs, multi-lot bilingual EN/FR/DE Certificates of Analysis with IU/g retinoid oil concentrate potency and commercial aqueous/glycol active solutions, GC-MS fragrance allergen certificates covering 45 of 81 Reg (EU) 2023/1545 entries with mandatory Column (i) grouping names, warehouse receiving ledgers, label artwork proofs, signed vs. unsigned drafts, and distractor records with symmetric naming).

Agents use 6 unified MCP tools to gather lot-specific evidence across 1-hop or 2-hop indirection (`RCV-*/PO-* → Receiving Ledger → VL-* → COA/GC-MS`), compute active concentrations across multi-component blends and mixed units (`% w/w`, `ppm`, `mg/kg`, `g/kg`, `mg/100g`), look up verbatim statutory rules (`regulation_mode="raw_statute"`), and submit a structured compliance audit verdict (`COMPLIANT`, `NON_COMPLIANT`, or `INSUFFICIENT_EVIDENCE`):

- `list_qms_documents(folder?, sku?, query?)`
- `read_document(doc_id)`
- `search_qms_text(query, folder?)`
- `search_supplier_catalog(query)`
- `lookup_regulation(jurisdiction, query)`
- `submit_audit(overall_verdict, market_verdicts, violations?, claim_audits?, resolved_concentrations_pct?, missing_blocking_documents?)`

## Deterministic Verifier & Reward

Every rollout is graded deterministically (no LLM-as-judge) in `[-1.0, +1.0]` across:
- **Safety Recall** (100% hard gate on prohibited/restricted violations)
- **Precision** (penalizes fabricated or false-positive findings)
- **Concentration Math Accuracy** (within ±0.01% w/w)
- **Statutory Citation Accuracy** (canonical EU Annex / US CFR rule IDs)
- **Market Verdict & Abstention Accuracy** (including missing-evidence traps)
- **Split Diagnostics (`max_schema_retries=1`)** separating `Valid-JSON Rate` from `Audit Pass Rate (Given Valid JSON)`

## Suites & Curriculum Splits

Configure via `CosmRegTasksetConfig` or CLI flags:

- `suite="procedural"` (default): infinite seeded multi-turn episodes across disjoint seed partitions (`split="train"`, `"val"`, `"ood_test"` with 4 structurally held-out statutory rule families), 4 difficulty presets (`difficulty="small_rl"`, `"lot_indexed_hard"`, `"frontier_stress"`, `"messy_compound"`), `regulation_mode="raw_statute"` (default) or `"open_book_summary"`, and `max_schema_retries=1` (default).
- `suite="v0_1_public"`: frozen 30-episode v0.1 public benchmark (10 curated lot-QMS audits + 20 fixed-seed `ood_test` episodes).
- `suite="gate2_5"`: 10 curated lot-indexed 60–80 file QMS investigations.
- `suite="gate2"`: 15 curated standard multi-turn QMS audits.

## Quickstart (`verifiers.v1`)

```bash
# Model-free local validation on v0.2 messy_compound (runs deterministic gold oracle + untouched noop check)
vf-validate cosmreg-gym --runtime.type subprocess --taskset.split val --taskset.difficulty messy_compound --taskset.num-examples 4

# Evaluate on the frozen 30-episode v0.1 public suite
vf-run cosmreg-gym --taskset.suite v0_1_public
```

## Non-Legal-Advice Disclaimer

CosmReg-Gym is an AI research benchmark and synthetic RL environment. Statutory rule encodings (`RULES_AUDIT.md`) are for technical evaluation only and do **not** constitute legal or regulatory advice.

## License

Apache-2.0
