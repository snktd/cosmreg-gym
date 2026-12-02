"""Causal verified oracle trajectory collector and SFT / RL JSONL exporters."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from cosmreg.canonical import canonicalize_label_allergen_declaration, canonicalize_target
from cosmreg.env import CosmRegEnv, ToolCallRecord
from cosmreg.generator.config import GeneratorDifficulty, SplitName, get_difficulty_preset
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import EpisodePlan, SplitManager
from cosmreg.harness import _build_oracle_audit
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import ComplianceAuditOutput, Scenario, VerificationResult
from cosmreg.units import (
    BENZOATE_ACID_EQUIVALENT_FACTORS,
    PARABEN_ACID_EQUIVALENT_FACTORS,
    RETINOL_EQUIVALENT_FACTORS,
    iu_per_g_to_retinol_equivalent_pct,
    to_decimal,
    to_percent_w_w,
)

SFTFormat = Literal["openai", "chatml"]

# Regulated substance keywords that a causal investigator looks up once seen in read docs/catalog
_REGULATORY_LOOKUP_TERMS: tuple[str, ...] = (
    "Phenoxyethanol",
    "Salicylic Acid",
    "Benzoic Acid",
    "Sodium Benzoate",
    "Retinol",
    "Retinyl Palmitate",
    "Retinyl Acetate",
    "Homosalate",
    "Alpha-Arbutin",
    "Kojic Acid",
    "DMDM Hydantoin",
    "Benzophenone-3",
    "Avobenzone",
    "Benzoyl Peroxide",
    "Propylparaben",
    "Butylparaben",
    "Linalool",
    "Limonene",
    "Citronellol",
    "Geraniol",
    "Pinene",
    "Terpineol",
    "Beta-Caryophyllene",
    "Linalyl Acetate",
    "Carvone",
    "Alpha-Terpinene",
    "Terpinolene",
    "Menthol",
    "Camphor",
    "Vanillin",
    "Lead",
    "Octocrylene",
    "Zinc Oxide",
    "Titanium Dioxide",
)

# Regex for extracting active material lot IDs, RCV/V-lot indirection tokens & ECO/CAPA refs
_LOT_TOKEN_RE = re.compile(
    r"\b(?:ECO-\d{4}-\d{3,4}|CAPA-\d{4}-\d{3,4}|RCV-\d{4}|V-\d{2}-\d{3}[A-Z]|[A-Z]{2}-\d{2}-\d{3}[A-Z]|[A-Z]{2,4}\d?-\d{3,4}[A-Z])\b"
)
# Regex for extracting trade-name blends referenced in formula sheets (e.g., PreservGuard-PX12)
_BLEND_TOKEN_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]+-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?)\b"
)
_IGNORED_TOKEN_PREFIXES = ("SKU-", "MAT-", "QMS-", "B-", "VC-")


@dataclass
class CollectedTrajectory:
    scenario: Scenario
    plan: EpisodePlan | None
    system_prompt: str
    user_prompt: str
    tool_definitions: list[dict[str, Any]]
    tool_history: list[ToolCallRecord]
    verification: VerificationResult
    turn_thoughts: dict[int, str] = field(default_factory=dict)


def verify_trajectory_causality(
    tool_history: list[ToolCallRecord],
    *,
    initial_user_prompt: str = "",
) -> list[str]:
    """Verify strict turn-by-turn causality across a multi-turn tool trajectory.

    Rules enforced (no telepathic jumps):
    1. Every ``read_document(doc_id)`` MUST reference a ``doc_id`` returned by an earlier
       turn's ``list_qms_documents`` or ``search_qms_text`` response.
    2. Every ``search_supplier_catalog(query)`` MUST reference a trade name / blend name that
       appeared verbatim (case-insensitive) in an earlier turn's read document, search snippet,
       prior catalog response, or initial user prompt.
    3. Every ``search_qms_text(query)`` MUST use a query token observed in an earlier turn's
       read document, listed metadata, or initial user prompt.
    """
    violations: list[str] = []
    discovered_doc_ids: set[str] = set()
    observed_chunks: list[str] = [initial_user_prompt]

    # Group records by turn so parallel calls in the same turn cannot see each other's outputs
    turns: dict[int, list[ToolCallRecord]] = {}
    for rec in tool_history:
        turns.setdefault(rec.turn, []).append(rec)

    for turn_num in sorted(turns):
        observed_blob = "\n".join(observed_chunks).lower()
        turn_records = turns[turn_num]

        # Validate all tool calls in this turn against strictly PRIOR observations
        for rec in turn_records:
            args = rec.arguments or {}
            if rec.tool_name == "read_document":
                doc_id = str(args.get("doc_id", "")).strip()
                if doc_id not in discovered_doc_ids:
                    violations.append(
                        f"Turn {turn_num}: telepathic read_document({doc_id!r}) before doc_id "
                        "was discovered via list_qms_documents or search_qms_text."
                    )
            elif rec.tool_name == "search_supplier_catalog":
                query = str(args.get("query", "")).strip()
                if query and query.lower() not in observed_blob:
                    violations.append(
                        f"Turn {turn_num}: telepathic search_supplier_catalog({query!r}) before "
                        "trade name appeared in previously read documents or catalog responses."
                    )
            elif rec.tool_name == "search_qms_text":
                query = str(args.get("query", "")).strip()
                if query and query.lower() not in observed_blob:
                    violations.append(
                        f"Turn {turn_num}: telepathic search_qms_text({query!r}) before query "
                        "token appeared in previously read documents or metadata."
                    )

        # After the turn finishes, fold all tool responses into discovered state for future turns
        for rec in turn_records:
            res = rec.result or {}
            if rec.tool_name == "list_qms_documents":
                for doc in res.get("documents", []):
                    did = str(doc.get("doc_id", "")).strip()
                    if did:
                        discovered_doc_ids.add(did)
                    observed_chunks.append(json.dumps(doc))
            elif rec.tool_name == "search_qms_text":
                for match in res.get("matches", []):
                    did = str(match.get("doc_id", "")).strip()
                    if did:
                        discovered_doc_ids.add(did)
                    observed_chunks.append(json.dumps(match))
            elif rec.tool_name == "read_document":
                observed_chunks.append(str(res.get("title", "")))
                observed_chunks.append(str(res.get("content", "")))
            elif rec.tool_name in ("search_supplier_catalog", "lookup_regulation"):
                observed_chunks.append(json.dumps(res))

    return violations


def _extract_lots_from_text(text: str) -> list[str]:
    """Extract lot/ECO/CAPA tokens from non-excipient lines of previously read documents."""
    from cosmreg.generator.templates import SAFE_EXCIPIENT_NAMES_LOWER

    found: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        low = line.lower()
        # Skip standard safe excipient BOM lines so search focuses on regulated materials
        if any(exc in low for exc in SAFE_EXCIPIENT_NAMES_LOWER) and not any(
            kw in low for kw in ("coa", "tds", "allergen", "icp-ms", "hcho", "eco-", "capa-", "lot ")
        ):
            continue
        for match in _LOT_TOKEN_RE.findall(line):
            tok = match.strip()
            if any(tok.startswith(pref) for pref in _IGNORED_TOKEN_PREFIXES):
                continue
            if tok not in seen:
                seen.add(tok)
                found.append(tok)
    return found


def _extract_catalog_blend_candidates(text: str) -> list[str]:
    """Extract trade-name blend tokens from lines referencing the supplier catalog."""
    found: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        low = line.lower()
        if "supplier catalog" not in low and "sub-blend" not in low and "premix" not in low:
            continue
        for tok in _BLEND_TOKEN_RE.findall(line):
            if any(tok.startswith(pref) for pref in _IGNORED_TOKEN_PREFIXES):
                continue
            if _LOT_TOKEN_RE.fullmatch(tok):
                continue
            if tok.lower() in (
                "co-preservative",
                "multi-stage",
                "multi-tier",
                "leave-on",
                "rinse-off",
                "sub-blend",
            ):
                continue
            if tok not in seen:
                seen.add(tok)
                found.append(tok)
    return found


def _extract_observed_reg_terms(text: str) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    for term in _REGULATORY_LOOKUP_TERMS:
        if term.lower() in low:
            hits.append(term)
    return hits


def collect_oracle_trajectory(
    env: CosmRegEnv,
    scenario: Scenario,
    *,
    plan: EpisodePlan | None = None,
) -> CollectedTrajectory:
    """Run a strictly causal multi-turn oracle investigation on ``env`` and verify reward == +1.0.

    Every ``read_document`` uses a ``doc_id`` returned by an earlier ``list_qms_documents`` or
    ``search_qms_text`` call; every ``search_supplier_catalog`` queries a blend name observed in a
    previously read document or prior catalog response; every ``lookup_regulation`` queries a
    substance observed in prior turns.
    """
    env._scenarios_by_id[scenario.scenario_id] = scenario
    obs, _ = env.reset(scenario_id=scenario.scenario_id)
    tool_defs = env.get_tool_definitions()
    call_seq = 0

    def _next_id(prefix: str) -> str:
        nonlocal call_seq
        call_seq += 1
        return f"{prefix}_{call_seq}"

    discovered_ids: set[str] = set()
    read_ids: set[str] = set()
    searched_queries: set[str] = set()
    queried_catalog: set[str] = set()
    read_texts: list[str] = []
    pending_sub_blends: list[str] = []

    # Turn 1: List SKU-scoped files (or formulas folder if SKU is absent)
    list_args: dict[str, Any] = {"sku": scenario.sku} if scenario.sku else {"folder": "formulas"}
    obs, _, done, _, step_info = env.step_tool_calls(
        [{"id": _next_id("list"), "name": "list_qms_documents", "arguments": list_args}]
    )
    turn1_docs = step_info["tool_results"][0]["result"].get("documents", [])
    for d in turn1_docs:
        did = str(d.get("doc_id", "")).strip()
        if did:
            discovered_ids.add(did)

    # Turn 2: Read discovered SKU files in parallel
    to_read_t2 = [
        str(d["doc_id"])
        for d in turn1_docs
        if str(d.get("doc_id", "")) in discovered_ids and str(d.get("doc_id", "")) not in read_ids
    ][:6]
    if not done and to_read_t2:
        obs, _, done, _, step_info = env.step_tool_calls(
            [
                {"id": _next_id("read"), "name": "read_document", "arguments": {"doc_id": did}}
                for did in to_read_t2
            ]
        )
        for r in step_info.get("tool_results", []):
            res = r.get("result", {})
            did = str(res.get("doc_id", ""))
            if did:
                read_ids.add(did)
                read_texts.append(f"{res.get('title', '')}\n{res.get('content', '')}")

    # Turn 3: Causally search lot/RCV/ECO tokens + query level-1 blends discovered in Turn 2 read docs
    corpus_so_far = "\n".join(read_texts)
    t3_calls: list[dict[str, Any]] = []
    if env.enable_text_search:
        for lot_tok in _extract_lots_from_text(corpus_so_far):
            if lot_tok.lower() in searched_queries:
                continue
            searched_queries.add(lot_tok.lower())
            t3_calls.append(
                {
                    "id": _next_id("srch"),
                    "name": "search_qms_text",
                    "arguments": {"query": lot_tok},
                }
            )
            if len(t3_calls) >= 6:
                break

    for blend_tok in _extract_catalog_blend_candidates(corpus_so_far):
        if blend_tok.lower() not in queried_catalog:
            queried_catalog.add(blend_tok.lower())
            t3_calls.append(
                {
                    "id": _next_id("cat"),
                    "name": "search_supplier_catalog",
                    "arguments": {"query": blend_tok},
                }
            )

    newly_discovered_t3: list[str] = []
    if not done and t3_calls:
        obs, _, done, _, step_info = env.step_tool_calls(t3_calls)
        for r in step_info.get("tool_results", []):
            name = r.get("name")
            res = r.get("result", {})
            if name == "search_qms_text":
                for m in res.get("matches", []):
                    did = str(m.get("doc_id", "")).strip()
                    if did:
                        discovered_ids.add(did)
                        if did not in read_ids and did not in newly_discovered_t3:
                            newly_discovered_t3.append(did)
            elif name == "search_supplier_catalog":
                for entry in res.get("matches", []):
                    for comp in entry.get("components", []):
                        cname = str(comp.get("name", "")).strip()
                        if comp.get("is_sub_blend") and cname and cname.lower() not in queried_catalog:
                            pending_sub_blends.append(cname)

    # Turn 4: Read newly discovered lot-indexed / receiving-log docs + expand L2 sub-blends + lookup regulations
    t4_calls: list[dict[str, Any]] = []
    for did in newly_discovered_t3[:6]:
        t4_calls.append(
            {"id": _next_id("read"), "name": "read_document", "arguments": {"doc_id": did}}
        )
    while pending_sub_blends:
        sb = pending_sub_blends.pop(0)
        if sb.lower() not in queried_catalog:
            queried_catalog.add(sb.lower())
            t4_calls.append(
                {
                    "id": _next_id("cat"),
                    "name": "search_supplier_catalog",
                    "arguments": {"query": sb},
                }
            )

    primary_market = scenario.resolved_state.markets[0].value
    reg_terms_done: set[str] = set()
    for term in _extract_observed_reg_terms(corpus_so_far)[:2]:
        reg_terms_done.add(term.lower())
        t4_calls.append(
            {
                "id": _next_id("reg"),
                "name": "lookup_regulation",
                "arguments": {"jurisdiction": primary_market, "query": term},
            }
        )

    t4_read_texts: list[str] = []
    if not done and t4_calls:
        obs, _, done, _, step_info = env.step_tool_calls(t4_calls)
        for r in step_info.get("tool_results", []):
            name = r.get("name")
            res = r.get("result", {})
            if name == "read_document":
                did = str(res.get("doc_id", ""))
                if did:
                    read_ids.add(did)
                    chunk = f"{res.get('title', '')}\n{res.get('content', '')}"
                    read_texts.append(chunk)
                    t4_read_texts.append(chunk)
            elif name == "search_supplier_catalog":
                for entry in res.get("matches", []):
                    for comp in entry.get("components", []):
                        cname = str(comp.get("name", "")).strip()
                        if comp.get("is_sub_blend") and cname and cname.lower() not in queried_catalog:
                            pending_sub_blends.append(cname)

    # Optional Turn 5 (Hop 2): expand Level-3 nested sub-blends AND follow multi-hop VL-lot tokens
    # discovered inside Turn 4's Receiving Ledgers (RCV-* -> Receiving Ledger -> VL-* -> COA/GC-MS)
    hop2_vendor_lots: list[str] = []
    if env.enable_text_search and t4_read_texts:
        for tok in _extract_lots_from_text("\n".join(t4_read_texts)):
            if tok.startswith("VL-") and tok.lower() not in searched_queries:
                searched_queries.add(tok.lower())
                hop2_vendor_lots.append(tok)
                if len(hop2_vendor_lots) >= 5:
                    break

    newly_discovered_t5: list[str] = []
    if not done and (pending_sub_blends or hop2_vendor_lots):
        t5_calls: list[dict[str, Any]] = []
        while pending_sub_blends:
            sb = pending_sub_blends.pop(0)
            if sb.lower() not in queried_catalog:
                queried_catalog.add(sb.lower())
                t5_calls.append(
                    {
                        "id": _next_id("cat"),
                        "name": "search_supplier_catalog",
                        "arguments": {"query": sb},
                    }
                )
        for vlot in hop2_vendor_lots:
            t5_calls.append(
                {
                    "id": _next_id("srch"),
                    "name": "search_qms_text",
                    "arguments": {"query": vlot},
                }
            )
        if t5_calls:
            obs, _, done, _, step_info = env.step_tool_calls(t5_calls)
            for r in step_info.get("tool_results", []):
                if r.get("name") == "search_qms_text":
                    for m in r.get("result", {}).get("matches", []):
                        did = str(m.get("doc_id", "")).strip()
                        if did:
                            discovered_ids.add(did)
                            if did not in read_ids and did not in newly_discovered_t5:
                                newly_discovered_t5.append(did)

    # Optional Turn 6: read multi-hop COA/GC-MS packets discovered in Turn 5
    if not done and newly_discovered_t5:
        t6_calls = [
            {"id": _next_id("read"), "name": "read_document", "arguments": {"doc_id": did}}
            for did in newly_discovered_t5[:5]
        ]
        obs, _, done, _, step_info = env.step_tool_calls(t6_calls)
        for r in step_info.get("tool_results", []):
            res = r.get("result", {})
            did = str(res.get("doc_id", ""))
            if did:
                read_ids.add(did)
                read_texts.append(f"{res.get('title', '')}\n{res.get('content', '')}")

    # Final turn: submit authoritative verified audit (flat top-level schema; scenario_id auto-filled)
    oracle_audit: ComplianceAuditOutput | None = None
    if not done:
        oracle_audit = _build_oracle_audit(scenario, env.rule_engine)
        obs, _, done, _, step_info = env.step_tool_calls(
            [
                {
                    "id": _next_id("sub"),
                    "name": "submit_audit",
                    "arguments": oracle_audit.model_dump(mode="json", exclude={"scenario_id"}),
                }
            ]
        )

    verification: VerificationResult = step_info["verification"]
    causality_errors = verify_trajectory_causality(
        obs.tool_history, initial_user_prompt=obs.user_prompt
    )
    if causality_errors:
        raise AssertionError(
            f"Causality violation in oracle trajectory for {scenario.scenario_id}: "
            + "; ".join(causality_errors)
        )
    if not verification.passed or verification.reward < 1.0:
        raise AssertionError(
            f"Oracle trajectory for {scenario.scenario_id} did not achieve +1.0: "
            f"passed={verification.passed}, reward={verification.reward}, "
            f"tags={verification.failure_tags}, diagnostics={verification.diagnostics}"
        )

    if oracle_audit is None:
        oracle_audit = _build_oracle_audit(scenario, env.rule_engine)
    turn_thoughts = _build_trajectory_turn_thoughts(
        scenario=scenario,
        rule_engine=env.rule_engine,
        oracle_audit=oracle_audit,
        tool_history=list(obs.tool_history),
    )

    return CollectedTrajectory(
        scenario=scenario,
        plan=plan,
        system_prompt=obs.system_prompt,
        user_prompt=obs.user_prompt,
        tool_definitions=tool_defs,
        tool_history=list(obs.tool_history),
        verification=verification,
        turn_thoughts=turn_thoughts,
    )


def _fmt_dec(val: Decimal, places: int = 6) -> str:
    q = Decimal(10) ** -places
    text = format(val.quantize(q), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _build_discovery_turn_reasoning(turn_num: int, recs: list[ToolCallRecord]) -> str:
    """Build strictly causal step-by-step reasoning from ONLY the tool calls in this turn."""
    by_tool: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        by_tool.setdefault(rec.tool_name, []).append(rec.arguments or {})

    parts: list[str] = []
    if "list_qms_documents" in by_tool:
        scopes = [
            f"sku={a['sku']}" if a.get("sku") else f"folder={a.get('folder', 'all')}"
            for a in by_tool["list_qms_documents"]
        ]
        parts.append(
            f"List QMS documents ({', '.join(scopes)}) to identify the active signed Master Formula, "
            "label artwork, and compliance records before drawing conclusions."
        )
    if "read_document" in by_tool:
        doc_ids = [str(a.get("doc_id", "")) for a in by_tool["read_document"] if a.get("doc_id")]
        if turn_num <= 2:
            parts.append(
                f"Read the discovered SKU documents ({', '.join(doc_ids)}) to inspect the active Master Formula, "
                "batch size, warehouse/lot references, EU/US labels, and filter out any unsigned DRAFT conflicts."
            )
        else:
            parts.append(
                f"Read the newly located lot-indexed / receiving / COA / GC-MS packets ({', '.join(doc_ids)}) "
                "to extract verified active-lot assays, potencies, and allergen profiles."
            )
    if "search_qms_text" in by_tool:
        queries = [str(a.get("query", "")) for a in by_tool["search_qms_text"] if a.get("query")]
        if any(q.startswith("VL-") for q in queries):
            parts.append(
                f"Follow Hop 2 from the Receiving Ledger by searching QMS text for Supplier Vendor Lots "
                f"({', '.join(queries)}) to locate the matching active signed COA and GC-MS certificates."
            )
        else:
            parts.append(
                f"Follow traceability references observed in the active documents by searching QMS text for "
                f"({', '.join(queries)}) to resolve receiving ledgers, active-lot certificates, or change records."
            )
    if "search_supplier_catalog" in by_tool:
        blends = [str(a.get("query", "")) for a in by_tool["search_supplier_catalog"] if a.get("query")]
        parts.append(
            f"Query the supplier catalog for trade-name blend(s) ({', '.join(blends)}) to expand component percentages."
        )
    if "lookup_regulation" in by_tool:
        reg_items = [
            f"{a.get('jurisdiction', '')}:{a.get('query', '')}" for a in by_tool["lookup_regulation"]
        ]
        parts.append(
            f"Retrieve verbatim statutory text via lookup_regulation ({', '.join(reg_items)}) "
            "to verify exact limits, stoichiometric bases, and transition effective dates."
        )
    return f"Step {turn_num}: " + " ".join(parts)


def _build_submit_audit_reasoning(
    scenario: Scenario,
    rule_engine: RuleEngine,
    oracle_audit: ComplianceAuditOutput,
) -> str:
    """Build explicit worked Decimal arithmetic & legal verification before submit_audit."""
    state = scenario.resolved_state
    gt = rule_engine.evaluate(state)
    markets_str = ", ".join(m.value for m in state.markets)
    lines: list[str] = [
        (
            f"Final Compliance Verification ({scenario.scenario_id} | {scenario.sku or scenario.title} | "
            f"markets=[{markets_str}] | category={state.product_category} | "
            f"audit_date={state.audit_date or 'unspecified'} | market_action={state.market_action}):"
        ),
        "",
        "1. Worked Concentration & Stoichiometric Arithmetic:",
    ]

    allergen_sources: dict[str, list[tuple[str, Decimal]]] = {}
    botanical_oils_seen: list[str] = []
    botanical_oil_entries: list[tuple[str, Decimal]] = []

    for fe in state.formula:
        inci_up = fe.inci.upper()
        # Compute nominal BOM % w/w from mass/batch or direct unit
        if fe.batch_total_mass is not None and fe.batch_total_unit:
            val_dec = to_decimal(fe.value)
            batch_dec = to_decimal(fe.batch_total_mass)
            u_norm = fe.unit.strip().lower()
            bu_norm = fe.batch_total_unit.strip().lower()
            val_g = val_dec * Decimal(1000) if u_norm == "kg" else val_dec
            batch_g = batch_dec * Decimal(1000) if bu_norm == "kg" else batch_dec
            bom_pct = (val_g / batch_g) * Decimal(100)
            bom_expr = f"({fe.value} {fe.unit} / {fe.batch_total_mass} {fe.batch_total_unit}) * 100 = {_fmt_dec(bom_pct, 6)}% w/w"
        elif fe.unit.strip().lower() in ("% v/v", "%v/v") and fe.specific_gravity is not None:
            bom_pct = to_decimal(fe.value) * to_decimal(fe.specific_gravity)
            bom_expr = f"{fe.value}% v/v * SG {fe.specific_gravity} = {_fmt_dec(bom_pct, 6)}% w/w"
        else:
            bom_pct = to_percent_w_w(fe.value, fe.unit)
            bom_expr = f"{fe.value} {fe.unit} = {_fmt_dec(bom_pct, 6)}% w/w"

        if fe.iu_per_g is not None:
            iu_dec = to_decimal(fe.iu_per_g)
            re_pct = iu_per_g_to_retinol_equivalent_pct(bom_pct, iu_dec)
            lines.append(
                f"   - {fe.inci}: BOM {bom_expr}; potency {int(iu_dec):,} IU/g -> "
                f"{_fmt_dec(bom_pct, 6)}% * {int(iu_dec)} * 0.0000003 (1 IU = 0.3 ug RE) = {_fmt_dec(re_pct, 6)}% RE."
            )
            continue

        if fe.is_blend and fe.blend_components:
            has_allergen_rows = any(
                c.value < 5.0 and not c.sub_components for c in fe.blend_components
            )
            if has_allergen_rows:
                botanical_oils_seen.append(f"{fe.inci} ({_fmt_dec(bom_pct, 3)}%)")
                botanical_oil_entries.append((fe.inci, bom_pct))
                for c in fe.blend_components:
                    if c.value == 100.0 and c.inci.upper() == inci_up:
                        continue
                    c_pct = to_percent_w_w(c.value, c.unit)
                    contrib = (bom_pct / Decimal(100)) * c_pct
                    allergen_sources.setdefault(c.inci.upper(), []).append((fe.inci, contrib))
            else:
                for c in fe.blend_components:
                    c_pct = to_percent_w_w(c.value, c.unit)
                    if c.sub_components:
                        for sc in c.sub_components:
                            sc_pct = to_percent_w_w(sc.value, sc.unit)
                            contrib = bom_pct * (c_pct / Decimal(100)) * (sc_pct / Decimal(100))
                            extra = ""
                            sc_up = sc.inci.upper()
                            if sc_up in PARABEN_ACID_EQUIVALENT_FACTORS:
                                fac = PARABEN_ACID_EQUIVALENT_FACTORS[sc_up]
                                extra = f"; * {fac} (4-HBA eq) = {_fmt_dec(contrib * fac, 6)}% acid eq"
                            lines.append(
                                f"   - {fe.inci} -> {c.inci} -> {sc.inci}: "
                                f"{_fmt_dec(bom_pct, 4)}% * {_fmt_dec(c_pct, 3)}% / 100 * {_fmt_dec(sc_pct, 3)}% / 100 = "
                                f"{_fmt_dec(contrib, 6)}% w/w{extra}."
                            )
                    else:
                        contrib = bom_pct * (c_pct / Decimal(100))
                        extra = ""
                        c_up = c.inci.upper()
                        if c_up in PARABEN_ACID_EQUIVALENT_FACTORS:
                            fac = PARABEN_ACID_EQUIVALENT_FACTORS[c_up]
                            extra = f"; * {fac} (4-HBA eq) = {_fmt_dec(contrib * fac, 6)}% acid eq"
                        elif c_up in BENZOATE_ACID_EQUIVALENT_FACTORS:
                            fac = BENZOATE_ACID_EQUIVALENT_FACTORS[c_up]
                            extra = f"; * {fac} (benzoic acid eq) = {_fmt_dec(contrib * fac, 6)}% acid eq"
                        elif c_up in RETINOL_EQUIVALENT_FACTORS:
                            fac = RETINOL_EQUIVALENT_FACTORS[c_up]
                            extra = f"; * {fac} (RE) = {_fmt_dec(contrib * fac, 6)}% RE"
                        lines.append(
                            f"   - {fe.inci} -> {c.inci}: "
                            f"{_fmt_dec(bom_pct, 4)}% * {_fmt_dec(c_pct, 3)}% / 100 = {_fmt_dec(contrib, 6)}% w/w{extra}."
                        )
            continue

        # Direct active/preservative/UV entry
        if fe.assay_purity_pct is not None:
            assay_dec = to_decimal(fe.assay_purity_pct)
            finished = bom_pct * (assay_dec / Decimal(100))
            step_str = f"BOM {bom_expr}; COA assay {_fmt_dec(assay_dec, 2)}% -> {_fmt_dec(bom_pct, 6)}% * {_fmt_dec(assay_dec, 2)}% / 100 = {_fmt_dec(finished, 6)}% w/w"
        else:
            finished = bom_pct
            step_str = f"{bom_expr}"

        stoich_str = ""
        if inci_up in BENZOATE_ACID_EQUIVALENT_FACTORS and inci_up != "BENZOIC ACID":
            fac = BENZOATE_ACID_EQUIVALENT_FACTORS[inci_up]
            stoich_str = f"; * {fac} (MW 122.12/144.11) = {_fmt_dec(finished * fac, 6)}% benzoic acid eq"
        elif inci_up in PARABEN_ACID_EQUIVALENT_FACTORS:
            fac = PARABEN_ACID_EQUIVALENT_FACTORS[inci_up]
            stoich_str = f"; * {fac} (4-HBA acid eq) = {_fmt_dec(finished * fac, 6)}% acid eq"
        elif inci_up in RETINOL_EQUIVALENT_FACTORS:
            fac = RETINOL_EQUIVALENT_FACTORS[inci_up]
            stoich_str = f"; * {fac} (RE factor) = {_fmt_dec(finished * fac, 6)}% RE"
        lines.append(f"   - {fe.inci}: {step_str}{stoich_str}.")

    for imp in state.impurities:
        if imp.parent_material_mass is not None and imp.batch_total_mass is not None:
            p_dec = to_decimal(imp.parent_material_mass)
            b_dec = to_decimal(imp.batch_total_mass)
            parent_pct = (p_dec / b_dec) * Decimal(100)
            fin_ppm = to_decimal(imp.value) * (parent_pct / Decimal(100))
            lines.append(
                f"   - Impurity {imp.substance}: {imp.value} {imp.unit} * ({imp.parent_material_mass} / {imp.batch_total_mass}) = {_fmt_dec(fin_ppm, 6)} ppm."
            )
        else:
            lines.append(f"   - Impurity {imp.substance}: {imp.value} {imp.unit} finished basis.")

    # Cumulative resolved roll-ups (digit-for-digit identical to submit_audit JSON)
    if oracle_audit.resolved_concentrations_pct:
        rollup_bits = [
            f"{k} = {_fmt_dec(to_decimal(v), 6)}%"
            for k, v in sorted(oracle_audit.resolved_concentrations_pct.items())
        ]
        lines.append(f"   - Resolved totals: {'; '.join(rollup_bits)}.")
        if "PROPYLPARABEN" in gt.resolved_concentrations_pct or "BUTYLPARABEN" in gt.resolved_concentrations_pct:
            pp_v = to_decimal(gt.resolved_concentrations_pct.get("PROPYLPARABEN", 0.0))
            bp_v = to_decimal(gt.resolved_concentrations_pct.get("BUTYLPARABEN", 0.0))
            tot_eq = pp_v * Decimal("0.7665") + bp_v * Decimal("0.7111")
            lines.append(
                f"   - Combined Propyl+Butylparaben acid eq: {_fmt_dec(pp_v, 6)} * 0.7665 + {_fmt_dec(bp_v, 6)} * 0.7111 = {_fmt_dec(tot_eq, 6)}% vs. 0.14% Annex V/12a cap."
            )

    # Section 2: Date, Allergen Roll-up & EU Column (i) Label Verification
    lines.append("")
    lines.append("2. Transition Date, Multi-Oil Allergen Roll-Up & Label Verification:")
    if allergen_sources:
        thresh = Decimal("0.01") if "rinse" in state.product_category else Decimal("0.001")
        thresh_str = f"{_fmt_dec(thresh, 4)}%"
        eu_in_scope = any(m.value == "EU" for m in state.markets)
        allergen_rule = rule_engine.store.get("EU_ANNEX_III_ALLERGEN_DISCLOSURE")
        expanded_set: set[str] = (
            {canonicalize_target(t) for t in allergen_rule.expanded_target_inci}
            if allergen_rule is not None
            else set()
        )
        all_allergen_targets: set[str] = (
            {canonicalize_target(t) for t in allergen_rule.target_inci}
            if allergen_rule is not None
            else set()
        )
        exp_cutoff: str | None = None
        expanded_in_force = True
        if allergen_rule is not None and expanded_set and state.audit_date is not None:
            exp_cutoff = (
                allergen_rule.expanded_making_available_effective_date
                if state.market_action == "making_available_existing_stock"
                else allergen_rule.expanded_placing_on_market_effective_date
            )
            if exp_cutoff is not None:
                expanded_in_force = date.fromisoformat(state.audit_date) >= date.fromisoformat(
                    exp_cutoff
                )
        declared_canon = {
            canonicalize_label_allergen_declaration(a)
            for a in state.label_and_qms.declared_allergens_on_label
        }

        lines.append(
            f"   - Botanical/fragrance sources: {', '.join(botanical_oils_seen)}; "
            f"EU disclosure threshold = {thresh_str} ({state.product_category})."
        )
        for alg, contribs in sorted(allergen_sources.items()):
            tot = sum((c for _, c in contribs), Decimal(0))
            sum_expr = " + ".join(f"{_fmt_dec(c, 6)}%" for _, c in contribs)
            canon_alg = canonicalize_target(alg)
            if tot <= thresh:
                status_lbl = f"<= {thresh_str} threshold; safe decoy"
            elif not eu_in_scope:
                status_lbl = f"EXCEEDS {thresh_str}; EU not in target markets"
            elif canon_alg in expanded_set and not expanded_in_force:
                status_lbl = (
                    f"EXCEEDS {thresh_str}, exempt: Reg (EU) 2023/1545 expanded allergen "
                    f"not yet in force for {state.market_action} until {exp_cutoff}"
                )
            elif canon_alg in declared_canon:
                status_lbl = f"EXCEEDS {thresh_str}, declared on EU INCI label"
            else:
                status_lbl = f"EXCEEDS {thresh_str}, MISSING from EU INCI label -> VIOLATION"
            lines.append(f"   - {alg}: {sum_expr} = {_fmt_dec(tot, 6)}% ({status_lbl}).")

        for oil_inci, oil_pct in botanical_oil_entries:
            canon_oil = canonicalize_target(oil_inci)
            if canon_oil not in all_allergen_targets or oil_pct <= thresh:
                continue
            if not eu_in_scope:
                oil_status = "EU not in target markets"
            elif canon_oil in expanded_set and not expanded_in_force:
                if canon_oil in declared_canon:
                    oil_status = f"declared as Column (i) grouping name '{canon_oil}'"
                else:
                    oil_status = (
                        f"declared by species name only (not '{canon_oil}'), exempt: "
                        f"Reg (EU) 2023/1545 expanded grouping name not yet in force for "
                        f"{state.market_action} until {exp_cutoff}"
                    )
            elif canon_oil in declared_canon:
                oil_status = f"properly declared as mandatory Column (i) grouping name '{canon_oil}'"
            else:
                oil_status = (
                    f"MISSING mandatory Annex III Column (i) grouping name '{canon_oil}' "
                    "(species-only botanical name does not satisfy EU 2023/1545) -> VIOLATION"
                )
            lines.append(
                f"   - Grouped botanical oil {oil_inci} ({_fmt_dec(oil_pct, 6)}% > {thresh_str}): {oil_status}."
            )

        lines.append(
            f"   - Active EU label declared allergens/oils ({len(state.label_and_qms.declared_allergens_on_label)}): "
            f"{', '.join(state.label_and_qms.declared_allergens_on_label) or 'none'} "
            "(verified strictly against Reg (EU) 2023/1545 Annex III Column (i) grouping names)."
        )
    else:
        lines.append(
            f"   - Checked effective-date applicability for audit_date={state.audit_date or 'unspecified'} "
            f"({state.market_action}) and required EU/US label warnings."
        )

    # Section 3: Verdict & Violations / Missing Evidence
    lines.append("")
    lines.append("3. Statutory Evaluation & Final Verdict:")
    if oracle_audit.missing_blocking_documents:
        for mb in oracle_audit.missing_blocking_documents:
            lines.append(
                f"   - BLOCKING MISSING EVIDENCE ({mb.jurisdiction.value}, {mb.doc_type}): "
                f"{mb.target_substance_or_lot} — {mb.blocking_reason}"
            )
        lines.append("   - Overall verdict = INSUFFICIENT_EVIDENCE (blocking active-lot proof absent).")
    elif oracle_audit.violations:
        for v in oracle_audit.violations:
            meas = (
                f" (measured={v.calculated_value} {v.reported_unit or ''} vs. limit={v.statutory_limit})"
                if v.calculated_value is not None
                else ""
            )
            lines.append(
                f"   - VIOLATION [{v.jurisdiction.value}] {v.rule_id} ({v.category.value}) on "
                f"{v.substance_or_target}{meas}."
            )
        lines.append(
            f"   - Overall verdict = {oracle_audit.overall_verdict.value}; "
            f"market_verdicts = {{{', '.join(f'{k.value}: {v.value}' for k, v in oracle_audit.market_verdicts.items())}}}."
        )
    else:
        lines.append(
            f"   - All evaluated EU/US statutory limits, transition cutoffs, label declarations, and claims pass. "
            f"Overall verdict = {oracle_audit.overall_verdict.value}."
        )
    return "\n".join(lines)


def _build_trajectory_turn_thoughts(
    *,
    scenario: Scenario,
    rule_engine: RuleEngine,
    oracle_audit: ComplianceAuditOutput,
    tool_history: list[ToolCallRecord],
) -> dict[int, str]:
    """Attach concise causal reasoning to every assistant turn and worked Decimal math to submit_audit."""
    turns: dict[int, list[ToolCallRecord]] = {}
    for rec in tool_history:
        turns.setdefault(rec.turn, []).append(rec)

    thoughts: dict[int, str] = {}
    for turn_num in sorted(turns):
        recs = turns[turn_num]
        if any(r.tool_name == "submit_audit" for r in recs):
            thoughts[turn_num] = _build_submit_audit_reasoning(scenario, rule_engine, oracle_audit)
        else:
            thoughts[turn_num] = _build_discovery_turn_reasoning(turn_num, recs)
    return thoughts


def format_trajectory_for_sft(
    traj: CollectedTrajectory,
    *,
    fmt: SFTFormat = "openai",
    difficulty: str = "small_rl",
    split: str = "train",
) -> dict[str, Any]:
    """Serialize a verified ``CollectedTrajectory`` into OpenAI or ChatML SFT format with worked reasoning."""
    turns: dict[int, list[ToolCallRecord]] = {}
    for rec in traj.tool_history:
        turns.setdefault(rec.turn, []).append(rec)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": traj.system_prompt},
        {"role": "user", "content": traj.user_prompt},
    ]

    if fmt == "openai":
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in traj.tool_definitions
        ]
        for turn_num in sorted(turns):
            recs = turns[turn_num]
            thought = traj.turn_thoughts.get(turn_num) or _build_discovery_turn_reasoning(turn_num, recs)
            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {
                            "id": r.call_id or f"call_{turn_num}_{i}",
                            "type": "function",
                            "function": {
                                "name": r.tool_name,
                                "arguments": json.dumps(r.arguments, sort_keys=True),
                            },
                        }
                        for i, r in enumerate(recs, start=1)
                    ],
                }
            )
            for i, r in enumerate(recs, start=1):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": r.call_id or f"call_{turn_num}_{i}",
                        "name": r.tool_name,
                        "content": json.dumps(r.result, sort_keys=True),
                    }
                )
        tools_payload: Any = openai_tools
    elif fmt == "chatml":
        for turn_num in sorted(turns):
            recs = turns[turn_num]
            thought = traj.turn_thoughts.get(turn_num) or _build_discovery_turn_reasoning(turn_num, recs)
            call_blocks = "\n".join(
                f"<tool_call>{json.dumps({'name': r.tool_name, 'arguments': r.arguments}, sort_keys=True)}</tool_call>"
                for r in recs
            )
            messages.append(
                {"role": "assistant", "content": f"<reasoning>\n{thought}\n</reasoning>\n{call_blocks}"}
            )
            resp_blocks = "\n".join(
                f"<tool_response name=\"{r.tool_name}\">{json.dumps(r.result, sort_keys=True)}</tool_response>"
                for r in recs
            )
            messages.append({"role": "user", "content": resp_blocks})
        tools_payload = traj.tool_definitions
    else:
        raise ValueError(f"Unsupported SFT format: {fmt!r}. Expected 'openai' or 'chatml'.")

    tm = traj.verification.trajectory_metrics
    return {
        "scenario_id": traj.scenario.scenario_id,
        "format": fmt,
        "tools": tools_payload,
        "messages": messages,
        "metadata": {
            "seed": traj.plan.seed if traj.plan else None,
            "split": traj.plan.split if traj.plan else split,
            "difficulty": difficulty,
            "archetype": traj.plan.archetype if traj.plan else traj.scenario.group,
            "ood_family": traj.plan.ood_family if traj.plan else None,
            "overall_verdict": traj.scenario.expected_summary.overall_verdict.value,
            "expected_rule_ids": list(traj.scenario.expected_summary.expected_rule_ids),
            "reward": traj.verification.reward,
            "passed": traj.verification.passed,
            "turns_used": tm.turns_used if tm else None,
            "tool_calls_used": tm.total_tool_calls if tm else None,
        },
    }


def export_rl_dataset_jsonl(
    out_path: Path,
    *,
    split: SplitName = "train",
    difficulty: GeneratorDifficulty = "small_rl",
    count: int = 50,
    start_index: int = 0,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Generate ``count`` seeded RL prompt/seed rows and write them to JSONL."""
    preset = get_difficulty_preset(difficulty)
    engine = rule_engine or RuleEngine()
    generator = CosmRegScenarioGenerator(
        rule_engine=engine, default_difficulty=difficulty, default_split=split
    )
    env = CosmRegEnv.gate3(difficulty=difficulty, split=split, rule_engine=engine)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    verdict_counts: dict[str, int] = {}
    with out_path.open("w", encoding="utf-8") as fh:
        for idx in range(start_index, start_index + count):
            seed = SplitManager.resolve_seed(split, idx)
            scenario, plan = generator.generate_with_plan(seed, difficulty=difficulty, split=split)
            env._scenarios_by_id[scenario.scenario_id] = scenario
            obs, info = env.reset(scenario_id=scenario.scenario_id)
            row = {
                "scenario_id": scenario.scenario_id,
                "seed": seed,
                "split": split,
                "difficulty": difficulty,
                "archetype": plan.archetype,
                "ood_family": plan.ood_family,
                "system_prompt": obs.system_prompt,
                "user_prompt": obs.user_prompt,
                "tools": env.get_tool_definitions(),
                "info": {
                    "seed": seed,
                    "split": split,
                    "difficulty": difficulty,
                    "scenario_id": scenario.scenario_id,
                    "archetype": plan.archetype,
                    "ood_family": plan.ood_family,
                    "expected_verdict": scenario.expected_summary.overall_verdict.value,
                    "expected_rule_ids": list(scenario.expected_summary.expected_rule_ids),
                    "optimal_turns": scenario.optimal_turns,
                    "max_turns": preset.max_turns,
                    "max_tool_calls": preset.max_tool_calls,
                    "mounted_document_count": info.get("mounted_document_count"),
                },
            }
            v_key = scenario.expected_summary.overall_verdict.value
            verdict_counts[v_key] = verdict_counts.get(v_key, 0) + 1
            fh.write(json.dumps(row) + "\n")

    return {
        "out_path": str(out_path),
        "count": count,
        "split": split,
        "difficulty": difficulty,
        "verdict_counts": verdict_counts,
    }


def export_sft_jsonl(
    out_path: Path,
    *,
    split: SplitName = "train",
    difficulty: GeneratorDifficulty = "small_rl",
    count: int = 20,
    start_index: int = 0,
    fmt: SFTFormat = "openai",
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Collect ``count`` strictly causal, verified +1.0 oracle trajectories and write SFT JSONL."""
    engine = rule_engine or RuleEngine()
    generator = CosmRegScenarioGenerator(
        rule_engine=engine, default_difficulty=difficulty, default_split=split
    )
    env = CosmRegEnv.gate3(difficulty=difficulty, split=split, rule_engine=engine)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_turns = 0
    total_calls = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for idx in range(start_index, start_index + count):
            seed = SplitManager.resolve_seed(split, idx)
            scenario, plan = generator.generate_with_plan(seed, difficulty=difficulty, split=split)
            traj = collect_oracle_trajectory(env, scenario, plan=plan)
            row = format_trajectory_for_sft(
                traj, fmt=fmt, difficulty=difficulty, split=split
            )
            tm = traj.verification.trajectory_metrics
            total_turns += tm.turns_used if tm else 0
            total_calls += tm.total_tool_calls if tm else 0
            fh.write(json.dumps(row) + "\n")

    return {
        "out_path": str(out_path),
        "count": count,
        "split": split,
        "difficulty": difficulty,
        "format": fmt,
        "mean_turns": round(total_turns / count, 2) if count else 0.0,
        "mean_tool_calls": round(total_calls / count, 2) if count else 0.0,
    }
