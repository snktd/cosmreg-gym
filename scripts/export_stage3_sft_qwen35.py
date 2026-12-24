#!/usr/bin/env python3
"""Export Qwen3.5 `reasoning_content`-formatted SFT train (500) + held-out val (50) dataset for prime-rl.

Addresses the Phase A empty-`<think>` finding and Phase C external-audit allergen unit-conversion
requirement without modifying any frozen v0.2.4 benchmark files or legacy `sft_train_500_openai.jsonl`:
- Uses a strictly causal multi-hop oracle collector that joins Master Formula `RCV-*` lines to
  exact Receiving Ledger `VL-*` lots so every active signed COA / GC-MS allergen certificate is
  genuinely read in tool responses before `submit_audit`.
- Moves oracle worked-arithmetic reasoning into `assistant["reasoning_content"]` and sets
  `assistant["content"] = ""` on every tool-calling assistant turn so `prime-rl`'s `Qwen35Renderer`
  renders `<think>\\n{worked_reasoning}\\n</think>\\n\\n<tool_call>...` with ZERO empty `<think>` blocks.
- Writes out explicit per-oil allergen unit conversions — for BOTH violating rows AND below-threshold
  / compliant decoy roll-ups — showing oil %, verbatim certificate value + unit (`mg/kg`, `ppm`,
  `mg/100g`, `g/kg`, `% w/w`, including dagger footnotes `†`), converted `% w/w`, product contribution,
  and cumulative sum, asserting 100% verbatim provenance in the same trace's tool results.
- Writes a HuggingFace `datasets.load_dataset(dir, split=...)`-compatible directory
  (`data_rl/stage3/sft_qwen35_reasoning/`) containing:
    - `train.jsonl`      (500 curriculum rows matching `SFT_CURRICULUM_SPEC`, strictly causal +1.0)
    - `validation.jsonl` (50 held-out `messy_compound` oracle traces from unused `train` seeds
                          starting at index 2000, strictly disjoint from all 500 SFT train seeds,
                          all 1,000 RL train seeds, and all val/ood_test/ood_heldout_only SKUs)
    - `manifest.json`    (row counts, seed sets, SHA-256 hashes, allergen counts, disjointness checks)

Usage:
    uv run python scripts/export_stage3_sft_qwen35.py --out-dir data_rl/stage3/sft_qwen35_reasoning
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_stage3_datasets import RL_TRAIN_CURRICULUM_SPEC, SFT_CURRICULUM_SPEC

from cosmreg.canonical import canonicalize_label_allergen_declaration, canonicalize_target
from cosmreg.env import CosmRegEnv, ToolCallRecord
from cosmreg.generator.config import GeneratorDifficulty
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import OOD_HOLDOUT_RULE_IDS, EpisodePlan, SplitManager
from cosmreg.harness import _build_oracle_audit
from cosmreg.rl.export import (
    CollectedTrajectory,
    _build_discovery_turn_reasoning,
    _extract_catalog_blend_candidates,
    _extract_lots_from_text,
    _extract_observed_reg_terms,
    _fmt_dec,
    format_trajectory_for_sft,
    verify_trajectory_causality,
)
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

DEFAULT_VAL_START_INDEX = 2000
DEFAULT_VAL_COUNT = 50
# Pinned v0.2.4 / commit 735fd91 canonical SHA-256 digests:
# v1: explicit allergen unit conversions (used for Phase C sft_step160_bf16)
EXPECTED_TRAIN_SHA256 = "3de08cd080e7329f97847b0a0572ef45112d126dc775a472580938e960374f66"
EXPECTED_VAL_SHA256 = "a844127ca0767322f34d970edc815bcafc982b2409764f42e6993de86f7aa0bd"
# v2: explicit cap comparisons at computation site + verdict-invariant benzoate keys & Sections 2/3
EXPECTED_V2_TRAIN_SHA256 = "96f483aa24c9c02011e036d0db792be43adea4f8918310594b778e8384088b6b"
EXPECTED_V2_VAL_SHA256 = "cd4f2de34f7776fcefbba7a981accd4a405cdf5590504d66fa91327b5e6191f9"
# v3: verdict-invariant transition-date comparisons (cap + allergen legacy-26/expanded) + vendor-lot certificate audit
EXPECTED_V3_TRAIN_SHA256 = "d27f8bf11dd3275170024f6735892c85e648a44c7f8d185b19b3f8b2604ac6ac"
EXPECTED_V3_VAL_SHA256 = "c0029e05febb59e527bc3853290e11d3c41a077d179f57a44df28a086895c3fe"

_VL_TOKEN_RE = re.compile(r"\bVL-\d{2}-\d{3}[A-Z]\b")
_ANY_LOT_QUERY_RE = re.compile(r"^[A-Z]{2,4}-\d{2}-\d{3}[A-Z]$")
_NON_CERT_DOC_PREFIXES: tuple[str, ...] = ("QMS-MF-", "QMS-RCV-", "QMS-EML-")
_DRAFT_MARKERS: tuple[str, ...] = (
    "UNSIGNED DRAFT",
    "[UNSIGNED DRAFT]",
    "DRAFT — PENDING",
    "ENTWURF UNGEPRÜFT",
    "BROUILLON",
    "ARCHIVED — SUPERSEDED",
)
_ALLERGEN_TABLE_RE = re.compile(
    r"^\s*([A-Z0-9\-\s\(\),/]+?)\s*\|\s*[\d\-]+\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*(†|mg/100g|mg/kg|g/kg|ppm|%\s*w/w|%)\s*$",
    re.IGNORECASE,
)
_ALLERGEN_BULLET_RE = re.compile(
    r"^\s*-\s*([A-Za-z0-9\-\s]+?)(?:\s*\(CAS[^)]+\))?\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/100g|mg/kg|g/kg|ppm|%\s*w/w|%)\s*$",
    re.IGNORECASE,
)
_HEADER_MATERIAL_RE = re.compile(
    r"(?:Raw Material / Essential Oil|Matière première / Huile essentielle|Rohstoff / Ätherisches Öl|Material)\s*:\s*([^\n|]+)",
    re.IGNORECASE,
)
_FOOTNOTE_UNIT_RE = re.compile(r"†[^\n]*?(mg/100g|mg/kg|g/kg|ppm|%\s*w/w)", re.IGNORECASE)


@dataclass(frozen=True)
class VerbatimAllergenEntry:
    oil_label: str
    allergen_up: str
    raw_value_str: str
    raw_unit_str: str
    raw_verbatim_token: str
    is_footnote: bool
    converted_pct: Decimal
    doc_id: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_draft_title(title: str) -> bool:
    up = title.upper()
    return any(tok in up for tok in ("UNSIGNED DRAFT", "[UNSIGNED DRAFT]", "DRAFT", "ENTWURF", "BROUILLON"))


def _is_draft_document(title: str, content: str) -> bool:
    upper_all = f"{title}\n{content}".upper()
    return any(tok in upper_all for tok in _DRAFT_MARKERS)


def _normalize_unit_for_converter(unit_str: str) -> str:
    compact = unit_str.strip().lower().replace(" ", "")
    if compact in ("%w/w", "%"):
        return "% w/w"
    return unit_str.strip()


def extract_verbatim_allergen_entries(
    tool_history: Sequence[ToolCallRecord],
) -> dict[tuple[str, str], list[VerbatimAllergenEntry]]:
    """Parse active signed `read_document` tool responses for verbatim raw allergen concentrations."""
    out: dict[tuple[str, str], list[VerbatimAllergenEntry]] = {}
    for rec in tool_history:
        if rec.tool_name != "read_document":
            continue
        res = rec.result or {}
        doc_id = str(res.get("doc_id", ""))
        title = str(res.get("title", ""))
        content = str(res.get("content", ""))
        if _is_draft_document(title, content):
            continue

        m_hdr = _HEADER_MATERIAL_RE.search(content)
        mat_line = m_hdr.group(1).strip() if m_hdr else title
        mat_base = re.split(r"\s*\(", mat_line)[0].strip()
        inci_match = re.search(r"INCI:\s*([^,\)]+)", mat_line, re.IGNORECASE)

        mat_names = {mat_base.upper(), title.upper()}
        if inci_match:
            mat_names.add(inci_match.group(1).strip().upper())

        fn_match = _FOOTNOTE_UNIT_RE.search(content)
        fn_unit = fn_match.group(1).strip() if fn_match else None

        for ln in content.splitlines():
            m = _ALLERGEN_TABLE_RE.match(ln) or _ALLERGEN_BULLET_RE.match(ln)
            if not m:
                continue
            alg_up = m.group(1).strip().upper()
            val_str = m.group(2).strip()
            unit_raw = m.group(3).strip()
            if unit_raw == "†":
                if not fn_unit:
                    continue
                unit_str = fn_unit
                raw_verbatim = f"{val_str}†"
                is_footnote = True
            else:
                unit_str = unit_raw
                raw_verbatim = (
                    f"{val_str} {unit_str}"
                    if f"{val_str} {unit_str}" in ln
                    else f"{val_str}{unit_str}"
                )
                is_footnote = False

            conv_pct = to_percent_w_w(Decimal(val_str), _normalize_unit_for_converter(unit_str))
            entry = VerbatimAllergenEntry(
                oil_label=mat_base or title,
                allergen_up=alg_up,
                raw_value_str=val_str,
                raw_unit_str=unit_str,
                raw_verbatim_token=raw_verbatim,
                is_footnote=is_footnote,
                converted_pct=conv_pct,
                doc_id=doc_id,
            )
            for mn in mat_names:
                out.setdefault((mn, alg_up), []).append(entry)
    return out


def _match_verbatim_allergen_entry(
    raw_map: dict[tuple[str, str], list[VerbatimAllergenEntry]],
    oil_inci: str,
    allergen_up: str,
    expected_pct: Decimal,
) -> VerbatimAllergenEntry | None:
    oil_up = oil_inci.upper()
    cands: list[VerbatimAllergenEntry] = list(raw_map.get((oil_up, allergen_up), []))
    if not cands:
        for (mn, alg), entries in raw_map.items():
            if alg == allergen_up and (oil_up in mn or mn in oil_up):
                cands.extend(entries)
    if not cands:
        return None
    cands.sort(key=lambda e: abs(e.converted_pct - expected_pct))
    best = cands[0]
    if abs(best.converted_pct - expected_pct) <= Decimal("0.0005"):
        return best
    return None


def _extract_hop2_vendor_lots(
    t4_read_texts: Sequence[str],
    searched_rcv_tokens: set[str],
) -> list[str]:
    """Causally join Master Formula RCV-* tokens to exact Receiving Ledger VL-* vendor lots."""
    joined_lots: list[str] = []
    seen: set[str] = set()
    rcv_upper = {t.upper() for t in searched_rcv_tokens if t.upper().startswith("RCV-")}

    # First pass: lines containing one of our searched Master Formula RCV-* references
    if rcv_upper:
        for text in t4_read_texts:
            for line in text.splitlines():
                line_up = line.upper()
                if any(rcv in line_up for rcv in rcv_upper):
                    for vlot in _VL_TOKEN_RE.findall(line):
                        if vlot.lower() not in seen:
                            seen.add(vlot.lower())
                            joined_lots.append(vlot)

    # Fallback pass: non-excipient lines with VL-* tokens (if no RCV-* join was present)
    if not joined_lots:
        for tok in _extract_lots_from_text("\n".join(t4_read_texts)):
            if tok.startswith("VL-") and tok.lower() not in seen:
                seen.add(tok.lower())
                joined_lots.append(tok)

    return joined_lots[:10]


def _normalize_oracle_audit_for_v2(
    oracle_audit: ComplianceAuditOutput,
    rule_engine: RuleEngine,
    scenario: Scenario,
) -> ComplianceAuditOutput:
    """Normalize v2 `submit_audit.resolved_concentrations_pct` so benzoates ALWAYS include
    `BENZOIC ACID EQUIVALENTS` regardless of verdict or difficulty (preserving all verifier-required
    `targets_to_resolve` keys so frozen DeterministicVerifier still scores +1.0)."""
    gt = rule_engine.evaluate(scenario.resolved_state)
    resolved = dict(oracle_audit.resolved_concentrations_pct)
    if "BENZOIC ACID EQUIVALENTS" in gt.resolved_concentrations_pct:
        resolved["BENZOIC ACID EQUIVALENTS"] = gt.resolved_concentrations_pct["BENZOIC ACID EQUIVALENTS"]
    if resolved == oracle_audit.resolved_concentrations_pct:
        return oracle_audit
    return oracle_audit.model_copy(update={"resolved_concentrations_pct": resolved})


def collect_grounded_qwen35_oracle_trajectory(
    env: CosmRegEnv,
    scenario: Scenario,
    *,
    plan: EpisodePlan | None = None,
    dataset_version: str = "v1",
) -> CollectedTrajectory:
    """Strictly causal multi-turn oracle that reads EVERY active COA / GC-MS allergen certificate."""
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

    # Turn 2: Read discovered SKU files in parallel (prefer active non-draft docs first, up to 6)
    to_read_t2 = [
        str(d["doc_id"])
        for d in sorted(turn1_docs, key=lambda item: _is_draft_title(str(item.get("title", ""))))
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

    # Turn 3: Causally search all non-excipient lot/RCV/ECO tokens + level-1 blends
    corpus_so_far = "\n".join(read_texts)
    t3_calls: list[dict[str, Any]] = []
    searched_rcv_tokens: set[str] = set()
    if env.enable_text_search:
        for lot_tok in _extract_lots_from_text(corpus_so_far):
            if lot_tok.lower() in searched_queries:
                continue
            searched_queries.add(lot_tok.lower())
            if lot_tok.upper().startswith("RCV-"):
                searched_rcv_tokens.add(lot_tok.upper())
            t3_calls.append(
                {
                    "id": _next_id("srch"),
                    "name": "search_qms_text",
                    "arguments": {"query": lot_tok},
                }
            )
            if len(t3_calls) >= 8:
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

    newly_discovered_t3: list[tuple[bool, str]] = []
    seen_t3_ids: set[str] = set()
    if not done and t3_calls:
        obs, _, done, _, step_info = env.step_tool_calls(t3_calls)
        for r in step_info.get("tool_results", []):
            name = r.get("name")
            res = r.get("result", {})
            if name == "search_qms_text":
                for m in res.get("matches", []):
                    did = str(m.get("doc_id", "")).strip()
                    title = str(m.get("title", ""))
                    if did:
                        discovered_ids.add(did)
                        if did not in read_ids and did not in seen_t3_ids:
                            seen_t3_ids.add(did)
                            newly_discovered_t3.append((_is_draft_title(title), did))
            elif name == "search_supplier_catalog":
                for entry in res.get("matches", []):
                    for comp in entry.get("components", []):
                        cname = str(comp.get("name", "")).strip()
                        if comp.get("is_sub_blend") and cname and cname.lower() not in queried_catalog:
                            pending_sub_blends.append(cname)

    # Turn 4: Read newly discovered lot-indexed / receiving-log docs (active first) + L2 blends + regs
    t4_calls: list[dict[str, Any]] = []
    active_t3 = [did for is_draft, did in newly_discovered_t3 if not is_draft]
    draft_t3 = [did for is_draft, did in newly_discovered_t3 if is_draft]
    for did in (active_t3 if active_t3 else draft_t3)[:8]:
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
    for term in _extract_observed_reg_terms(corpus_so_far)[:2]:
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

    # Optional Turn 5 (Hop 2): follow exact RCV->VL vendor lots from Receiving Ledgers + L3 sub-blends
    hop2_vendor_lots: list[str] = []
    if env.enable_text_search and t4_read_texts:
        for vlot in _extract_hop2_vendor_lots(t4_read_texts, searched_rcv_tokens):
            if vlot.lower() not in searched_queries:
                searched_queries.add(vlot.lower())
                hop2_vendor_lots.append(vlot)

    newly_discovered_t5: list[tuple[bool, str]] = []
    seen_t5_ids: set[str] = set()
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
                        title = str(m.get("title", ""))
                        if did:
                            discovered_ids.add(did)
                            if did not in read_ids and did not in seen_t5_ids:
                                seen_t5_ids.add(did)
                                newly_discovered_t5.append((_is_draft_title(title), did))

    # Optional Turn 6: read ALL active signed COA/GC-MS packets discovered in Turn 5 (skip drafts)
    if not done and newly_discovered_t5:
        active_t5 = [did for is_draft, did in newly_discovered_t5 if not is_draft]
        to_read_t6 = active_t5[:10]
        if to_read_t6:
            t6_calls = [
                {"id": _next_id("read"), "name": "read_document", "arguments": {"doc_id": did}}
                for did in to_read_t6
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
        if dataset_version in ("v2", "v3"):
            oracle_audit = _normalize_oracle_audit_for_v2(oracle_audit, env.rule_engine, scenario)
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
        if dataset_version in ("v2", "v3"):
            oracle_audit = _normalize_oracle_audit_for_v2(oracle_audit, env.rule_engine, scenario)

    turns: dict[int, list[ToolCallRecord]] = {}
    for rec in obs.tool_history:
        turns.setdefault(rec.turn, []).append(rec)

    lot_audit_by_search_turn: dict[int, list[tuple[str, list[tuple[str, str]]]]] = {}
    all_lot_audit_entries: list[tuple[str, list[tuple[str, str]]]] = []
    if dataset_version == "v3":
        lot_audit_by_search_turn, all_lot_audit_entries = _extract_lot_search_audit(turns)
        missing_lots = [lot for lot, certs in all_lot_audit_entries if not certs]
        if bool(missing_lots) != bool(oracle_audit.missing_blocking_documents):
            raise AssertionError(
                f"v3 lot-certificate audit mismatch on {scenario.scenario_id}: "
                f"missing_lots={missing_lots}, oracle_missing={oracle_audit.missing_blocking_documents}"
            )

    sorted_turns = sorted(turns)
    turn_thoughts: dict[int, str] = {}
    for idx_t, turn_num in enumerate(sorted_turns):
        recs = turns[turn_num]
        prev_turn_num = sorted_turns[idx_t - 1] if idx_t > 0 else None
        prev_lot_audit = (
            lot_audit_by_search_turn.get(prev_turn_num, [])
            if (dataset_version == "v3" and prev_turn_num is not None)
            else []
        )
        if any(r.tool_name == "submit_audit" for r in recs):
            submit_thought = build_qwen35_submit_audit_reasoning(
                scenario=scenario,
                rule_engine=env.rule_engine,
                oracle_audit=oracle_audit,
                tool_history=list(obs.tool_history),
                dataset_version=dataset_version,
                lot_audit_entries=all_lot_audit_entries if dataset_version == "v3" else None,
            )
            if prev_lot_audit:
                submit_thought = _format_v3_lot_audit_block(prev_lot_audit) + "\n\n" + submit_thought
            turn_thoughts[turn_num] = submit_thought
        else:
            disc_thought = _build_discovery_turn_reasoning(turn_num, recs)
            if prev_lot_audit:
                disc_thought = _format_v3_lot_audit_block(prev_lot_audit) + "\n" + disc_thought
            turn_thoughts[turn_num] = disc_thought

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


def _is_active_signed_cert_match(doc_id: str, title: str) -> bool:
    """Return True iff a `search_qms_text` hit is an active signed certificate/COA/GC-MS/QC doc."""
    if not doc_id or doc_id.startswith(_NON_CERT_DOC_PREFIXES):
        return False
    if _is_draft_title(title):
        return False
    return not (doc_id.startswith("QMS-CC-") and "change control" in title.lower())


def _extract_lot_search_audit(
    turns: dict[int, list[ToolCallRecord]],
) -> tuple[dict[int, list[tuple[str, list[tuple[str, str]]]]], list[tuple[str, list[tuple[str, str]]]]]:
    """Extract causal `(lot_code, [(doc_id, title), ...])` entries from lot-query `search_qms_text` turns."""
    by_turn: dict[int, list[tuple[str, list[tuple[str, str]]]]] = {}
    all_entries: list[tuple[str, list[tuple[str, str]]]] = []
    for turn_num in sorted(turns):
        turn_entries: list[tuple[str, list[tuple[str, str]]]] = []
        for rec in turns[turn_num]:
            if rec.tool_name != "search_qms_text":
                continue
            q = str((rec.arguments or {}).get("query", "")).strip()
            if not _ANY_LOT_QUERY_RE.match(q):
                continue
            matches = (rec.result or {}).get("matches") or []
            active_certs: list[tuple[str, str]] = []
            seen_ids: set[str] = set()
            for m in matches:
                did = str(m.get("doc_id", "")).strip()
                title = str(m.get("title", "")).strip()
                if _is_active_signed_cert_match(did, title) and did not in seen_ids:
                    seen_ids.add(did)
                    active_certs.append((did, title))
            turn_entries.append((q, active_certs))
        if turn_entries:
            by_turn[turn_num] = turn_entries
            all_entries.extend(turn_entries)
    return by_turn, all_entries


def _format_v3_lot_audit_block(entries: Sequence[tuple[str, list[tuple[str, str]]]]) -> str:
    """Format the per-lot certificate audit block emitted right after vendor-lot searches."""
    lines = ["Vendor-lot certificate check from search results:"]
    for lot, active_certs in entries:
        if active_certs:
            certs_str = ", ".join(f"{did} ({title})" for did, title in active_certs)
            lines.append(f"- {lot} -> {certs_str}")
        else:
            lines.append(f"- {lot} -> no active signed certificate found")
    return "\n".join(lines)


def _format_v3_lot_audit_inline(entries: Sequence[tuple[str, list[tuple[str, str]]]]) -> str:
    """Format a compact inline citation of the vendor-lot certificate list for Section 3."""
    parts: list[str] = []
    for lot, active_certs in entries:
        if active_certs:
            parts.append(f"{lot} -> {'+'.join(did for did, _ in active_certs)}")
        else:
            parts.append(f"{lot} -> no active signed certificate found")
    return "; ".join(parts)


def _format_v3_transition_date_clause(
    *,
    audit_date: str | None,
    cutoff: str,
    market_action: str,
    in_force: bool,
) -> str:
    """Format verdict-invariant transition-date comparison clause for SFT v3."""
    status = "in force" if in_force else "not yet in force"
    return (
        f"audit_date {audit_date or 'unspecified'} vs in-force {cutoff} "
        f"({market_action}) -> {status}"
    )


def _rule_effective_cutoff(rule: Any, state: Any) -> tuple[bool, str | None]:
    """Return `(is_in_force, cutoff_iso)` matching `RuleEngine._is_rule_in_force` exactly."""
    cutoff = (
        rule.making_available_effective_date
        if state.market_action == "making_available_existing_stock"
        else rule.placing_on_market_effective_date
    )
    if cutoff is None or state.audit_date is None:
        return True, cutoff
    return date.fromisoformat(state.audit_date) >= date.fromisoformat(cutoff), cutoff


def _build_v2_statutory_cap_comparisons(
    *,
    state: Any,
    gt: Any,
    rule_engine: RuleEngine,
    dataset_version: str = "v2",
) -> list[str]:
    """Build explicit verdict-invariant statutory cap comparisons for EVERY regulated substance
    present in the trace (both compliant and violating) and assert 100% agreement with `gt.violations`.
    In `v3`, also emits an explicit `audit_date ... vs in-force ... -> in force / not yet in force`
    clause on every rule with transition dates, regardless of outcome."""
    target_markets = set(state.markets)
    cap_lines: list[str] = []
    exceeded_rule_targets: set[tuple[str, str]] = set()
    cat = state.product_category
    is_v3 = dataset_version == "v3"

    for rule in rule_engine.store.ordered_rules:
        if rule.jurisdiction not in target_markets:
            continue
        rt = rule.rule_type

        if rt == "prohibited_substance":
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                ppm = gt.resolved_impurities_ppm.get(target)
                if ppm is not None and ppm > 0:
                    ppm_dec = to_decimal(ppm)
                    if rule.max_ppm is not None:
                        cap_dec = to_decimal(rule.max_ppm)
                        exceeds = ppm_dec > cap_dec
                        verdict_tag = "EXCEEDS" if exceeds else "within limit"
                        if exceeds:
                            exceeded_rule_targets.add((rule.rule_id, target))
                        cap_lines.append(
                            f"   - Cap check: Impurity {target} {_fmt_dec(ppm_dec, 6)} ppm vs "
                            f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)} ppm -> {verdict_tag}."
                        )
                    else:
                        exceeded_rule_targets.add((rule.rule_id, target))
                        cap_lines.append(
                            f"   - Cap check: Impurity {target} {_fmt_dec(ppm_dec, 6)} ppm vs "
                            f"{rule.rule_id} cap 0 ppm (prohibited) -> EXCEEDS."
                        )
                    continue
                pct = gt.resolved_concentrations_pct.get(target)
                if pct is not None and pct > 0 and target not in gt.resolved_impurities_ppm:
                    pct_dec = to_decimal(pct)
                    exceeded_rule_targets.add((rule.rule_id, target))
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} cap 0% ({cat}, prohibited) -> EXCEEDS."
                    )

        elif rt == "impurity_cap":
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                ppm = gt.resolved_impurities_ppm.get(target)
                if ppm is None or ppm <= 0 or rule.max_ppm is None:
                    continue
                ppm_dec = to_decimal(ppm)
                cap_dec = to_decimal(rule.max_ppm)
                exceeds = ppm_dec > cap_dec
                verdict_tag = "EXCEEDS" if exceeds else "within limit"
                if exceeds:
                    exceeded_rule_targets.add((rule.rule_id, target))
                cap_lines.append(
                    f"   - Cap check: Impurity {target} {_fmt_dec(ppm_dec, 6)} ppm vs "
                    f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)} ppm -> {verdict_tag}."
                )

        elif rt == "concentration_cap":
            in_force, cutoff = _rule_effective_cutoff(rule, state)
            date_suffix = (
                f"; {_format_v3_transition_date_clause(audit_date=state.audit_date, cutoff=cutoff, market_action=state.market_action, in_force=in_force)}"
                if (is_v3 and cutoff is not None)
                else ""
            )
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = gt.resolved_concentrations_pct.get(target)
                if pct is None or pct <= 0 or target in gt.resolved_impurities_ppm:
                    continue
                pct_dec = to_decimal(pct)
                if not in_force:
                    if rule.legacy_default_max_pct is not None:
                        cap_dec = to_decimal(rule.legacy_default_max_pct)
                        exceeds = pct_dec > cap_dec
                        verdict_tag = "EXCEEDS" if exceeds else "within limit"
                        if exceeds:
                            exceeded_rule_targets.add((rule.rule_id, target))
                        if is_v3:
                            cap_lines.append(
                                f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                                f"{rule.rule_id} legacy cap {_fmt_dec(cap_dec, 4)}% ({cat}){date_suffix} -> {verdict_tag}."
                            )
                        else:
                            cap_lines.append(
                                f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                                f"{rule.rule_id} legacy cap {_fmt_dec(cap_dec, 4)}% ({cat}, prior to {cutoff}) -> {verdict_tag}."
                            )
                    else:
                        future_cap = rule.limits_by_product_type.get(cat, rule.default_max_pct)
                        cap_str = f"cap {_fmt_dec(to_decimal(future_cap), 4)}% " if future_cap is not None else ""
                        if is_v3:
                            cap_lines.append(
                                f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                                f"{rule.rule_id} {cap_str}({cat}){date_suffix} -> exempt."
                            )
                        else:
                            cap_lines.append(
                                f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                                f"{rule.rule_id} {cap_str}({cat}) -> exempt (not yet in force for "
                                f"{state.market_action} until {cutoff})."
                            )
                    continue

                if (
                    state.target_age_group in rule.prohibited_age_groups
                    and cat not in rule.age_exemption_product_types
                ):
                    exceeded_rule_targets.add((rule.rule_id, target))
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} cap 0% ({cat}, prohibited for {state.target_age_group}){date_suffix} -> EXCEEDS."
                    )
                    continue

                disallowed_type = (
                    (bool(rule.allowed_product_types) and cat not in rule.allowed_product_types)
                    or cat in rule.prohibited_product_types
                )
                if disallowed_type:
                    exceeded_rule_targets.add((rule.rule_id, target))
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} cap 0% ({cat}, prohibited product type){date_suffix} -> EXCEEDS."
                    )
                    continue

                cap = rule.limits_by_product_type.get(cat, rule.default_max_pct)
                if cap is not None:
                    cap_dec = to_decimal(cap)
                    exceeds = pct_dec > cap_dec
                    verdict_tag = "EXCEEDS" if exceeds else "within limit"
                    if exceeds:
                        exceeded_rule_targets.add((rule.rule_id, target))
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)}% ({cat}){date_suffix} -> {verdict_tag}."
                    )

        elif rt == "benzoate_acid_eq_cap":
            val = gt.resolved_concentrations_pct.get("BENZOIC ACID EQUIVALENTS")
            if val is None or val <= 0:
                continue
            cap = rule.limits_by_product_type.get(cat, rule.default_max_pct)
            if cap is not None:
                val_dec = to_decimal(val)
                cap_dec = to_decimal(cap)
                exceeds = val_dec > cap_dec
                verdict_tag = "EXCEEDS" if exceeds else "within limit"
                if exceeds:
                    exceeded_rule_targets.add((rule.rule_id, "BENZOIC ACID"))
                cap_lines.append(
                    f"   - Cap check: BENZOIC ACID EQUIVALENTS {_fmt_dec(val_dec, 6)}% vs "
                    f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)}% ({cat}) -> {verdict_tag}."
                )

        elif rt == "retinol_equivalent_cap":
            val = gt.resolved_concentrations_pct.get("RETINOL EQUIVALENTS")
            if val is None or val <= 0:
                continue
            val_dec = to_decimal(val)
            cap = rule.limits_by_product_type.get(cat, rule.default_max_pct)
            in_force, cutoff = _rule_effective_cutoff(rule, state)
            date_suffix = (
                f"; {_format_v3_transition_date_clause(audit_date=state.audit_date, cutoff=cutoff, market_action=state.market_action, in_force=in_force)}"
                if (is_v3 and cutoff is not None)
                else ""
            )
            if not in_force:
                cap_str = f"cap {_fmt_dec(to_decimal(cap), 4)}% " if cap is not None else ""
                if is_v3:
                    cap_lines.append(
                        f"   - Cap check: RETINOL EQUIVALENTS {_fmt_dec(val_dec, 6)}% vs "
                        f"{rule.rule_id} {cap_str}({cat}){date_suffix} -> exempt."
                    )
                else:
                    cap_lines.append(
                        f"   - Cap check: RETINOL EQUIVALENTS {_fmt_dec(val_dec, 6)}% vs "
                        f"{rule.rule_id} {cap_str}({cat}) -> exempt (not yet in force for "
                        f"{state.market_action} until {cutoff})."
                    )
            elif cap is not None:
                cap_dec = to_decimal(cap)
                exceeds = val_dec > cap_dec
                verdict_tag = "EXCEEDS" if exceeds else "within limit"
                if exceeds:
                    exceeded_rule_targets.add((rule.rule_id, "RETINOL EQUIVALENTS"))
                cap_lines.append(
                    f"   - Cap check: RETINOL EQUIVALENTS {_fmt_dec(val_dec, 6)}% vs "
                    f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)}% ({cat}){date_suffix} -> {verdict_tag}."
                )

        elif rt == "paraben_acid_eq_sum":
            val = gt.resolved_concentrations_pct.get("BUTYLPARABEN + PROPYLPARABEN")
            if val is None or val <= 0 or rule.default_max_pct is None:
                continue
            val_dec = to_decimal(val)
            cap_dec = to_decimal(rule.default_max_pct)
            exceeds = val_dec > cap_dec
            verdict_tag = "EXCEEDS" if exceeds else "within limit"
            if exceeds:
                exceeded_rule_targets.add((rule.rule_id, "BUTYLPARABEN + PROPYLPARABEN"))
            cap_lines.append(
                f"   - Cap check: BUTYLPARABEN + PROPYLPARABEN {_fmt_dec(val_dec, 6)}% vs "
                f"{rule.rule_id} cap {_fmt_dec(cap_dec, 4)}% ({cat}) -> {verdict_tag}."
            )

        elif rt == "otc_active_range":
            is_m006 = rule.rule_id.startswith("US_FDA_M006_")
            is_m020 = rule.rule_id.startswith("US_FDA_M020_")
            if is_m006 and state.intended_classification != "us_otc_acne":
                continue
            if is_m020 and state.intended_classification != "us_otc_sunscreen":
                continue
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = gt.resolved_concentrations_pct.get(target)
                if pct is None or pct <= 0:
                    continue
                pct_dec = to_decimal(pct)
                below_min = rule.min_pct is not None and pct_dec < to_decimal(rule.min_pct)
                above_max = rule.max_pct is not None and pct_dec > to_decimal(rule.max_pct)
                if below_min or above_max:
                    exceeded_rule_targets.add((rule.rule_id, target))
                if rule.min_pct is not None and rule.max_pct is not None:
                    vtag = "BELOW MIN" if below_min else ("EXCEEDS" if above_max else "within limit")
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} range {_fmt_dec(to_decimal(rule.min_pct), 4)}%–"
                        f"{_fmt_dec(to_decimal(rule.max_pct), 4)}% ({state.intended_classification}) -> {vtag}."
                    )
                elif rule.max_pct is not None:
                    vtag = "EXCEEDS" if above_max else "within limit"
                    cap_lines.append(
                        f"   - Cap check: {target} {_fmt_dec(pct_dec, 6)}% vs "
                        f"{rule.rule_id} cap {_fmt_dec(to_decimal(rule.max_pct), 4)}% "
                        f"({state.intended_classification}) -> {vtag}."
                    )

    # Strict self-consistency assertion: cap comparisons must match every numeric/banned violation in gt.violations
    checked_types = {
        "prohibited_substance",
        "impurity_cap",
        "concentration_cap",
        "benzoate_acid_eq_cap",
        "retinol_equivalent_cap",
        "paraben_acid_eq_sum",
        "otc_active_range",
    }
    gt_cap_pairs = {
        (v.rule_id, v.canonical_target)
        for v in gt.violations
        if (rule_engine.store.get(v.rule_id) is not None)
        and (rule_engine.store.get(v.rule_id).rule_type in checked_types)  # type: ignore[union-attr]
    }
    if exceeded_rule_targets != gt_cap_pairs:
        raise AssertionError(
            f"v2/v3 cap check mismatch vs RuleEngine gt.violations: "
            f"emitted={sorted(exceeded_rule_targets)}, gt={sorted(gt_cap_pairs)}"
        )
    return cap_lines


def _build_v2_label_mocra_claim_lines(
    *,
    state: Any,
    gt: Any,
    rule_engine: RuleEngine,
    dataset_version: str = "v2",
) -> list[str]:
    """Emit verdict-invariant checks for label warnings, US MoCRA duties, and marketing claims."""
    lines: list[str] = []
    viol_by_rule = {v.rule_id for v in gt.violations}
    markets = {m.value for m in state.markets}
    is_v3 = dataset_version == "v3"

    # 1. EU label warnings (Vitamin A, Formaldehyde releaser, Benzophenone-3) when triggered/relevant
    if "EU" in markets:
        if gt.resolved_concentrations_pct.get("RETINOL EQUIVALENTS", 0.0) > 0:
            rule_va_lbl = rule_engine.store.get("EU_ANNEX_III_VITAMIN_A_LABEL")
            in_force, cutoff = _rule_effective_cutoff(rule_va_lbl, state) if rule_va_lbl else (True, None)
            if is_v3 and cutoff is not None:
                dc = _format_v3_transition_date_clause(
                    audit_date=state.audit_date,
                    cutoff=cutoff,
                    market_action=state.market_action,
                    in_force=in_force,
                )
                if not in_force:
                    st = f"{dc} -> exempt"
                elif "EU_ANNEX_III_VITAMIN_A_LABEL" in viol_by_rule:
                    st = f"{dc}; MISSING required Vitamin A warning -> VIOLATION"
                else:
                    st = f"{dc}; present -> pass"
            elif not in_force:
                st = f"exempt (not yet in force for {state.market_action} until {cutoff})"
            elif "EU_ANNEX_III_VITAMIN_A_LABEL" in viol_by_rule:
                st = "MISSING required Vitamin A warning -> VIOLATION"
            else:
                st = "present -> pass"
            lines.append(f"   - Label check (EU_ANNEX_III_VITAMIN_A_LABEL): {st}.")

        if gt.resolved_concentrations_pct.get("DMDM HYDANTOIN", 0.0) > 0:
            rule_hcho = rule_engine.store.get("EU_ANNEX_V_PREAMBLE_HCHO")
            in_force_h, cutoff_h = _rule_effective_cutoff(rule_hcho, state) if rule_hcho else (True, None)
            if is_v3 and cutoff_h is not None:
                dc_h = _format_v3_transition_date_clause(
                    audit_date=state.audit_date,
                    cutoff=cutoff_h,
                    market_action=state.market_action,
                    in_force=in_force_h,
                )
                if not in_force_h:
                    st = f"{dc_h} -> exempt"
                elif "EU_ANNEX_V_PREAMBLE_HCHO" in viol_by_rule:
                    st = f"{dc_h}; MISSING required formaldehyde-release warning -> VIOLATION"
                else:
                    st = f"{dc_h}; within threshold or warning present -> pass"
            elif "EU_ANNEX_V_PREAMBLE_HCHO" in viol_by_rule:
                st = "MISSING required formaldehyde-release warning -> VIOLATION"
            else:
                st = "within threshold or warning present -> pass"
            lines.append(f"   - Label check (EU_ANNEX_V_PREAMBLE_HCHO): {st}.")

        if gt.resolved_concentrations_pct.get("BENZOPHENONE-3", 0.0) > 0:
            if "EU_ANNEX_VI_4_LABEL" in viol_by_rule:
                st = "MISSING required Benzophenone-3 warning -> VIOLATION"
            else:
                st = "within threshold or warning present -> pass"
            lines.append(f"   - Label check (EU_ANNEX_VI_4_LABEL): {st}.")

    # 2. US MoCRA obligations (verdict-invariant whenever US is in scope)
    if "US" in markets:
        mocra_bits: list[str] = []
        for rid, lbl in (
            ("US_MOCRA_608_SUBSTANTIATION", "§608 substantiation"),
            ("US_MOCRA_609_LABEL_CONTACT", "§609 AE label contact"),
            ("US_MOCRA_605_SAE", "§605 SAE 15-day reporting"),
        ):
            mocra_bits.append(f"{lbl}={'VIOLATION' if rid in viol_by_rule else 'pass'}")
        lines.append(f"   - US MoCRA obligations: {'; '.join(mocra_bits)}.")

    # 3. Marketing claims (verdict-invariant whenever claims exist)
    if state.claims:
        claim_bits = [
            f"{c.claim_id}={getattr(c.expected_classification, 'value', str(c.expected_classification))}"
            + (f" ({c.violated_rule_id} -> VIOLATION)" if c.violated_rule_id else "")
            for c in state.claims
        ]
        lines.append(f"   - Marketing claims ({len(state.claims)}): {'; '.join(claim_bits)}.")

    return lines


def build_qwen35_submit_audit_reasoning(
    *,
    scenario: Scenario,
    rule_engine: RuleEngine,
    oracle_audit: ComplianceAuditOutput,
    tool_history: Sequence[ToolCallRecord],
    dataset_version: str = "v1",
    lot_audit_entries: Sequence[tuple[str, list[tuple[str, str]]]] | None = None,
) -> str:
    """Build worked Decimal arithmetic with explicit verbatim per-oil allergen unit conversions."""
    state = scenario.resolved_state
    gt = rule_engine.evaluate(state)
    raw_allergen_map = extract_verbatim_allergen_entries(tool_history)
    has_missing_allergen_cert = any(
        mb.doc_type == "fragrance_allergen_cert" or "allergen" in mb.blocking_reason.lower()
        for mb in oracle_audit.missing_blocking_documents
    )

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

    # Map allergen_up -> list of (oil_inci, oil_pct, expected_c_pct, VerbatimAllergenEntry | None)
    allergen_sources: dict[str, list[tuple[str, Decimal, Decimal, VerbatimAllergenEntry | None]]] = {}
    botanical_oils_seen: list[str] = []
    botanical_oil_entries: list[tuple[str, Decimal]] = []

    for fe in state.formula:
        inci_up = fe.inci.upper()
        if fe.batch_total_mass is not None and fe.batch_total_unit:
            val_dec = to_decimal(fe.value)
            batch_dec = to_decimal(fe.batch_total_mass)
            u_norm = fe.unit.strip().lower()
            bu_norm = fe.batch_total_unit.strip().lower()
            val_g = val_dec * Decimal(1000) if u_norm == "kg" else val_dec
            batch_g = batch_dec * Decimal(1000) if bu_norm == "kg" else batch_dec
            bom_pct = (val_g / batch_g) * Decimal(100)
            bom_expr = (
                f"({fe.value} {fe.unit} / {fe.batch_total_mass} {fe.batch_total_unit}) * 100 = "
                f"{_fmt_dec(bom_pct, 6)}% w/w"
            )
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
                lines.append(f"   - {fe.inci} (botanical/fragrance): BOM {bom_expr}.")
                botanical_oils_seen.append(f"{fe.inci} ({_fmt_dec(bom_pct, 4)}%)")
                botanical_oil_entries.append((fe.inci, bom_pct))
                for c in fe.blend_components:
                    if c.value == 100.0 and c.inci.upper() == inci_up:
                        continue
                    c_pct = to_percent_w_w(c.value, c.unit)
                    v_entry = _match_verbatim_allergen_entry(
                        raw_allergen_map, fe.inci, c.inci.upper(), c_pct
                    )
                    if v_entry is None and not has_missing_allergen_cert:
                        raise RuntimeError(
                            f"Missing verbatim raw allergen cert entry in tool_history for "
                            f"{scenario.scenario_id}: oil={fe.inci!r}, allergen={c.inci!r}, expected={c_pct}%"
                        )
                    allergen_sources.setdefault(c.inci.upper(), []).append(
                        (fe.inci, bom_pct, c_pct, v_entry)
                    )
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

        if fe.assay_purity_pct is not None:
            assay_dec = to_decimal(fe.assay_purity_pct)
            finished = bom_pct * (assay_dec / Decimal(100))
            step_str = (
                f"BOM {bom_expr}; COA assay {_fmt_dec(assay_dec, 2)}% -> "
                f"{_fmt_dec(bom_pct, 6)}% * {_fmt_dec(assay_dec, 2)}% / 100 = {_fmt_dec(finished, 6)}% w/w"
            )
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
                f"   - Impurity {imp.substance}: {imp.value} {imp.unit} * "
                f"({imp.parent_material_mass} / {imp.batch_total_mass}) = {_fmt_dec(fin_ppm, 6)} ppm."
            )
        else:
            lines.append(f"   - Impurity {imp.substance}: {imp.value} {imp.unit} finished basis.")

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
                f"   - Combined Propyl+Butylparaben acid eq: {_fmt_dec(pp_v, 6)} * 0.7665 + "
                f"{_fmt_dec(bp_v, 6)} * 0.7111 = {_fmt_dec(tot_eq, 6)}% vs. 0.14% Annex V/12a cap."
            )
    if dataset_version in ("v2", "v3"):
        lines.extend(
            _build_v2_statutory_cap_comparisons(
                state=state, gt=gt, rule_engine=rule_engine, dataset_version=dataset_version
            )
        )

    # Section 2: Date, Explicit Per-Oil Allergen Unit Conversions & Label Verification
    lines.append("")
    lines.append("2. Transition Date, Multi-Oil Allergen Roll-Up & Label Verification:")
    is_v3 = dataset_version == "v3"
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
        if allergen_rule is not None and expanded_set:
            exp_cutoff = (
                allergen_rule.expanded_making_available_effective_date
                if state.market_action == "making_available_existing_stock"
                else allergen_rule.expanded_placing_on_market_effective_date
            )
            if exp_cutoff is not None and state.audit_date is not None:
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

        if has_missing_allergen_cert:
            # Only report verified read certificates; do NOT compute totals across missing certs
            for alg, entries in sorted(allergen_sources.items()):
                read_terms: list[str] = []
                for _oil_inci, oil_pct, _c_pct, v_entry in entries:
                    if v_entry is None:
                        continue
                    contrib = (oil_pct / Decimal(100)) * v_entry.converted_pct
                    raw_disp = (
                        f"{v_entry.raw_value_str}† {v_entry.raw_unit_str}"
                        if v_entry.is_footnote
                        else v_entry.raw_verbatim_token
                    )
                    read_terms.append(
                        f"{v_entry.oil_label} {_fmt_dec(oil_pct, 4)}% × {raw_disp} "
                        f"(= {_fmt_dec(v_entry.converted_pct, 6)}%) = {_fmt_dec(contrib, 6)}%"
                    )
                if read_terms:
                    lines.append(
                        f"   - {alg} (partial, blocking allergen cert missing): {' + '.join(read_terms)}."
                    )
            lines.append(
                "   - Cumulative EU allergen roll-up is incomplete because a blocking active-lot "
                "GC-MS allergen certificate is missing -> INSUFFICIENT_EVIDENCE."
            )
        else:
            for alg, entries in sorted(allergen_sources.items()):
                term_strs: list[str] = []
                shown_contribs: list[Decimal] = []
                for _oil_inci, oil_pct, _c_pct, v_entry in entries:
                    assert v_entry is not None
                    contrib = (oil_pct / Decimal(100)) * v_entry.converted_pct
                    shown_contrib = contrib.quantize(Decimal("0.000001"))
                    shown_contribs.append(shown_contrib)
                    raw_disp = (
                        f"{v_entry.raw_value_str}† {v_entry.raw_unit_str}"
                        if v_entry.is_footnote
                        else v_entry.raw_verbatim_token
                    )
                    term_strs.append(
                        f"{v_entry.oil_label} {_fmt_dec(oil_pct, 4)}% × {raw_disp} "
                        f"(= {_fmt_dec(v_entry.converted_pct, 6)}%) = {_fmt_dec(shown_contrib, 6)}%"
                    )
                tot = sum(shown_contribs, Decimal(0))
                canon_alg = canonicalize_target(alg)
                if tot <= thresh:
                    status_lbl = f"<= {thresh_str} threshold; safe decoy"
                elif not eu_in_scope:
                    status_lbl = f"EXCEEDS {thresh_str}; EU not in target markets"
                elif is_v3:
                    if canon_alg in expanded_set and exp_cutoff is not None:
                        dc_alg = _format_v3_transition_date_clause(
                            audit_date=state.audit_date,
                            cutoff=exp_cutoff,
                            market_action=state.market_action,
                            in_force=expanded_in_force,
                        )
                        if not expanded_in_force:
                            status_lbl = f"EXCEEDS {thresh_str}; 2023/1545 expanded list; {dc_alg} -> exempt"
                        elif canon_alg in declared_canon:
                            status_lbl = (
                                f"EXCEEDS {thresh_str}; 2023/1545 expanded list; {dc_alg}; "
                                "declared on EU INCI label -> pass"
                            )
                        else:
                            status_lbl = (
                                f"EXCEEDS {thresh_str}; 2023/1545 expanded list; {dc_alg}; "
                                "MISSING from EU INCI label -> VIOLATION"
                            )
                    else:
                        if canon_alg in declared_canon:
                            status_lbl = (
                                f"EXCEEDS {thresh_str}; legacy-26 list (in force); "
                                "declared on EU INCI label -> pass"
                            )
                        else:
                            status_lbl = (
                                f"EXCEEDS {thresh_str}; legacy-26 list (in force); "
                                "MISSING from EU INCI label -> VIOLATION"
                            )
                elif canon_alg in expanded_set and not expanded_in_force:
                    status_lbl = (
                        f"EXCEEDS {thresh_str}, exempt: Reg (EU) 2023/1545 expanded allergen "
                        f"not yet in force for {state.market_action} until {exp_cutoff}"
                    )
                elif canon_alg in declared_canon:
                    status_lbl = f"EXCEEDS {thresh_str}, declared on EU INCI label"
                else:
                    status_lbl = f"EXCEEDS {thresh_str}, MISSING from EU INCI label -> VIOLATION"
                lines.append(
                    f"   - {alg}: {' + '.join(term_strs)} -> total = {_fmt_dec(tot, 6)}% ({status_lbl})."
                )

        for oil_inci, oil_pct in botanical_oil_entries:
            canon_oil = canonicalize_target(oil_inci)
            if canon_oil not in all_allergen_targets or oil_pct <= thresh:
                continue
            if not eu_in_scope:
                oil_status = "EU not in target markets"
            elif is_v3:
                if canon_oil in expanded_set and exp_cutoff is not None:
                    dc_oil = _format_v3_transition_date_clause(
                        audit_date=state.audit_date,
                        cutoff=exp_cutoff,
                        market_action=state.market_action,
                        in_force=expanded_in_force,
                    )
                    if not expanded_in_force:
                        if canon_oil in declared_canon:
                            oil_status = (
                                f"2023/1545 expanded list; {dc_oil}; "
                                f"declared as Column (i) grouping name '{canon_oil}' -> pass"
                            )
                        else:
                            oil_status = (
                                f"2023/1545 expanded list; {dc_oil}; "
                                f"declared by species name only (not '{canon_oil}') -> exempt"
                            )
                    elif canon_oil in declared_canon:
                        oil_status = (
                            f"2023/1545 expanded list; {dc_oil}; "
                            f"properly declared as mandatory Column (i) grouping name '{canon_oil}' -> pass"
                        )
                    else:
                        oil_status = (
                            f"2023/1545 expanded list; {dc_oil}; "
                            f"MISSING mandatory Annex III Column (i) grouping name '{canon_oil}' "
                            "(species-only botanical name does not satisfy EU 2023/1545) -> VIOLATION"
                        )
                else:
                    if canon_oil in declared_canon:
                        oil_status = (
                            f"legacy-26 list (in force); properly declared as '{canon_oil}' -> pass"
                        )
                    else:
                        oil_status = (
                            f"legacy-26 list (in force); MISSING mandatory Annex III name '{canon_oil}' -> VIOLATION"
                        )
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

    if dataset_version in ("v2", "v3"):
        lines.extend(
            _build_v2_label_mocra_claim_lines(
                state=state, gt=gt, rule_engine=rule_engine, dataset_version=dataset_version
            )
        )

    # Section 3: Verdict & Violations / Missing Evidence
    lines.append("")
    lines.append("3. Statutory Evaluation & Final Verdict:")
    if dataset_version in ("v2", "v3"):
        if is_v3:
            lot_cite = (
                f" (citing vendor-lot certificate check: {_format_v3_lot_audit_inline(lot_audit_entries)})"
                if lot_audit_entries
                else ""
            )
            if oracle_audit.missing_blocking_documents:
                lines.append(
                    f"   - Blocking evidence check{lot_cite}: "
                    f"{len(oracle_audit.missing_blocking_documents)} lot(s) missing active signed certificate -> INSUFFICIENT_EVIDENCE."
                )
                for mb in oracle_audit.missing_blocking_documents:
                    lines.append(
                        f"   - BLOCKING MISSING EVIDENCE ({mb.jurisdiction.value}, {mb.doc_type}): "
                        f"{mb.target_substance_or_lot} — {mb.blocking_reason}"
                    )
            else:
                lines.append(
                    f"   - Blocking evidence check{lot_cite}: "
                    "all required active-lot certificates/assays present (0 missing)."
                )
        else:
            if oracle_audit.missing_blocking_documents:
                for mb in oracle_audit.missing_blocking_documents:
                    lines.append(
                        f"   - BLOCKING MISSING EVIDENCE ({mb.jurisdiction.value}, {mb.doc_type}): "
                        f"{mb.target_substance_or_lot} — {mb.blocking_reason}"
                    )
            else:
                lines.append(
                    "   - Blocking evidence check: all required active-lot certificates/assays present (0 missing)."
                )
        if oracle_audit.violations:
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
        else:
            lines.append("   - Violations summary: none.")
        mv_str = ", ".join(f"{k.value}: {v.value}" for k, v in oracle_audit.market_verdicts.items())
        lines.append(
            f"   - Overall verdict = {oracle_audit.overall_verdict.value}; market_verdicts = {{{mv_str}}}."
        )
        return "\n".join(lines)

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
            "   - All evaluated EU/US statutory limits, transition cutoffs, label declarations, and claims pass. "
            f"Overall verdict = {oracle_audit.overall_verdict.value}."
        )
    return "\n".join(lines)


def convert_openai_row_to_reasoning_content(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI SFT row so assistant reasoning lives in `reasoning_content` (not `content`)."""
    converted_messages: list[dict[str, Any]] = []
    for msg in row.get("messages") or []:
        mc = dict(msg)
        if mc.get("role") == "assistant":
            thought = mc.get("reasoning_content")
            if thought is None:
                thought = str(mc.get("content") or "")
            mc["reasoning_content"] = str(thought)
            mc["content"] = ""
        converted_messages.append(mc)

    return {
        "scenario_id": row["scenario_id"],
        "format": "openai_reasoning_content",
        "tools": row["tools"],
        "messages": converted_messages,
        "metadata": dict(row.get("metadata") or {}),
    }


def _collect_forbidden_eval_and_rl_sets(
    engine: RuleEngine,
    *,
    rl_train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_TRAIN_CURRICULUM_SPEC,
    val_count: int = 120,
    ood_count: int = 120,
    ood_ho_count: int = 120,
) -> tuple[frozenset[str], frozenset[int], frozenset[str]]:
    """Compute exact frozen eval SKUs plus RL-train seeds/SKUs so held-out SFT val is 100% disjoint."""
    ood_skus: set[str] = set()
    for split_name, cnt in (("ood_test", ood_count), ("ood_heldout_only", ood_ho_count)):
        gen = CosmRegScenarioGenerator(
            rule_engine=engine,
            default_difficulty="messy_compound",
            default_split=split_name,  # type: ignore[arg-type]
        )
        for idx in range(cnt):
            seed = SplitManager.resolve_seed(split_name, idx)  # type: ignore[arg-type]
            sc = gen.generate(seed=seed, difficulty="messy_compound", split=split_name)  # type: ignore[arg-type]
            if sc.sku:
                ood_skus.add(sc.sku)

    eval_skus = set(ood_skus)
    val_gen = CosmRegScenarioGenerator(
        rule_engine=engine, default_difficulty="messy_compound", default_split="val"
    )
    collected_val = 0
    idx = 0
    while collected_val < val_count:
        seed = SplitManager.resolve_seed("val", idx)
        idx += 1
        sc = val_gen.generate(seed=seed, difficulty="messy_compound", split="val")
        if sc.sku and sc.sku in ood_skus:
            continue
        if sc.sku:
            eval_skus.add(sc.sku)
        collected_val += 1

    rl_train_seeds: set[int] = set()
    rl_train_skus: set[str] = set()
    for difficulty, start_idx, cnt in rl_train_spec:
        gen = CosmRegScenarioGenerator(
            rule_engine=engine, default_difficulty=difficulty, default_split="train"
        )
        collected = 0
        idx = start_idx
        while collected < cnt:
            seed = SplitManager.resolve_seed("train", idx)
            idx += 1
            if seed in rl_train_seeds:
                continue
            sc = gen.generate(seed=seed, difficulty=difficulty, split="train")
            if sc.sku and sc.sku in ood_skus:
                continue
            rl_train_seeds.add(seed)
            if sc.sku:
                rl_train_skus.add(sc.sku)
            collected += 1

    return frozenset(ood_skus), frozenset(rl_train_seeds), frozenset(eval_skus | rl_train_skus)


def _export_split_jsonl(
    out_path: Path,
    *,
    engine: RuleEngine,
    spec: Sequence[tuple[GeneratorDifficulty, int, int]],
    forbidden_seeds: frozenset[int],
    forbidden_skus: frozenset[str],
    dedupe_skus_within_split: bool = False,
    dataset_version: str = "v1",
) -> tuple[dict[str, Any], set[int], set[str]]:
    verdict_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    total_turns = 0
    total_calls = 0
    total_rows = 0
    allergen_rows = 0
    decoy_rows = 0
    skipped_seed_collisions = 0
    skipped_sku_collisions = 0
    used_seeds: set[int] = set()
    used_skus: set[str] = set()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for difficulty, start_idx, count in spec:
            gen = CosmRegScenarioGenerator(
                rule_engine=engine,
                default_difficulty=difficulty,
                default_split="train",
            )
            env = CosmRegEnv.gate3(
                difficulty=difficulty,
                split="train",
                rule_engine=engine,
                regulation_mode="raw_statute",
            )
            collected = 0
            idx = start_idx
            while collected < count:
                seed = SplitManager.resolve_seed("train", idx)
                idx += 1
                if seed in used_seeds or seed in forbidden_seeds:
                    skipped_seed_collisions += 1
                    continue
                scenario, plan = gen.generate_with_plan(seed, difficulty=difficulty, split="train")
                if scenario.sku and (
                    scenario.sku in forbidden_skus
                    or (dedupe_skus_within_split and scenario.sku in used_skus)
                ):
                    skipped_sku_collisions += 1
                    continue
                if plan.ood_family is not None or any(
                    rid in OOD_HOLDOUT_RULE_IDS for rid in scenario.expected_summary.expected_rule_ids
                ):
                    raise RuntimeError(
                        f"OOD holdout rule leaked into train seed={seed} ({scenario.scenario_id})"
                    )

                traj = collect_grounded_qwen35_oracle_trajectory(
                    env, scenario, plan=plan, dataset_version=dataset_version
                )
                if not traj.verification.passed or float(traj.verification.reward) < 1.0:
                    raise RuntimeError(
                        f"Oracle trajectory did not score +1.0 on seed={seed}: "
                        f"passed={traj.verification.passed}, reward={traj.verification.reward}"
                    )
                c_errs = verify_trajectory_causality(
                    traj.tool_history, initial_user_prompt=traj.user_prompt
                )
                if c_errs:
                    raise RuntimeError(f"Causality violation on seed={seed}: {c_errs[:2]}")

                oai_row = format_trajectory_for_sft(
                    traj, fmt="openai", difficulty=difficulty, split="train"
                )
                oai_row["metadata"]["sku"] = scenario.sku
                oai_row["metadata"]["vendors"] = sorted(
                    {e.vendor for e in scenario.supplier_catalog if e.vendor}
                )
                oai_row["metadata"]["is_compliant_decoy"] = bool(scenario.is_compliant_decoy)
                if dataset_version != "v1":
                    oai_row["metadata"]["dataset_version"] = dataset_version
                qwen_row = convert_openai_row_to_reasoning_content(oai_row)

                for amsg in (m for m in qwen_row["messages"] if m.get("role") == "assistant"):
                    rc = amsg.get("reasoning_content")
                    if not isinstance(rc, str) or len(rc.strip()) < 20:
                        raise RuntimeError(f"Empty reasoning_content in {scenario.scenario_id}")
                    if amsg.get("content") != "":
                        raise RuntimeError(f"Expected content=='' in {scenario.scenario_id}")

                fh.write(json.dumps(qwen_row, ensure_ascii=False) + "\n")

                used_seeds.add(seed)
                if scenario.sku:
                    used_skus.add(scenario.sku)
                tm = traj.verification.trajectory_metrics
                total_turns += tm.turns_used if tm else 0
                total_calls += tm.total_tool_calls if tm else 0
                verdict_counts[scenario.expected_summary.overall_verdict.value] += 1
                diff_counts[difficulty] += 1
                if scenario.is_compliant_decoy:
                    decoy_rows += 1
                if "EU_ANNEX_III_ALLERGEN_DISCLOSURE" in scenario.expected_summary.expected_rule_ids:
                    allergen_rows += 1
                total_rows += 1
                collected += 1

    meta = {
        "path": out_path.name,
        "count": total_rows,
        "sha256": _sha256_file(out_path),
        "seed_min": min(used_seeds) if used_seeds else None,
        "seed_max": max(used_seeds) if used_seeds else None,
        "difficulty_counts": dict(diff_counts),
        "verdict_counts": dict(verdict_counts),
        "decoy_rows": decoy_rows,
        "real_violation_rows": total_rows - decoy_rows,
        "allergen_violation_rows": allergen_rows,
        "mean_turns": round(total_turns / total_rows, 2) if total_rows else 0.0,
        "mean_tool_calls": round(total_calls / total_rows, 2) if total_rows else 0.0,
        "skipped_seed_collisions": skipped_seed_collisions,
        "skipped_sku_collisions": skipped_sku_collisions,
    }
    return meta, used_seeds, used_skus


def export_qwen35_sft_dataset(
    out_dir: Path,
    *,
    train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = SFT_CURRICULUM_SPEC,
    val_count: int = DEFAULT_VAL_COUNT,
    val_start_index: int = DEFAULT_VAL_START_INDEX,
    rl_train_spec: Sequence[tuple[GeneratorDifficulty, int, int]] = RL_TRAIN_CURRICULUM_SPEC,
    eval_split_count: int = 120,
    dataset_version: str = "v1",
) -> dict[str, Any]:
    """Export prime-rl-compatible `train.jsonl` + held-out `validation.jsonl` using `reasoning_content`."""
    if dataset_version not in ("v1", "v2", "v3"):
        raise ValueError(
            f"Unsupported dataset_version={dataset_version!r}; expected 'v1', 'v2', or 'v3'."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = RuleEngine()

    ood_skus, rl_train_seeds, all_rl_and_eval_skus = _collect_forbidden_eval_and_rl_sets(
        engine,
        rl_train_spec=rl_train_spec,
        val_count=eval_split_count,
        ood_count=eval_split_count,
        ood_ho_count=eval_split_count,
    )

    train_meta, train_seeds, train_skus = _export_split_jsonl(
        out_dir / "train.jsonl",
        engine=engine,
        spec=train_spec,
        forbidden_seeds=frozenset(),
        forbidden_skus=ood_skus,
        dedupe_skus_within_split=False,
        dataset_version=dataset_version,
    )

    val_meta, val_seeds, val_skus = _export_split_jsonl(
        out_dir / "validation.jsonl",
        engine=engine,
        spec=[("messy_compound", val_start_index, val_count)],
        forbidden_seeds=frozenset(train_seeds | rl_train_seeds),
        forbidden_skus=frozenset(train_skus | all_rl_and_eval_skus),
        dedupe_skus_within_split=True,
        dataset_version=dataset_version,
    )

    assert not (train_seeds & val_seeds), "Train/val SFT seed overlap detected!"
    assert not (rl_train_seeds & val_seeds), "RL-train/SFT-val seed overlap detected!"
    assert not (train_skus & val_skus), "Train/val SFT SKU overlap detected!"
    assert not (all_rl_and_eval_skus & val_skus), "Eval/RL-train SKU leaked into SFT val!"

    manifest: dict[str, Any] = {
        "cosmreg_version": "0.2.4",
        "dataset_version": dataset_version,
        "format": "openai_reasoning_content",
        "regulation_mode": "raw_statute",
        "explicit_allergen_unit_conversions": True,
        "explicit_cap_comparisons_and_verdict_invariant_fields": dataset_version in ("v2", "v3"),
        "verdict_invariant_transition_dates_and_lot_cert_audit": dataset_version == "v3",
        "train": train_meta,
        "validation": val_meta,
        "disjointness_verified": {
            "train_vs_val_seed_overlap": 0,
            "rl_train_vs_val_seed_overlap": 0,
            "train_vs_val_sku_overlap": 0,
            "eval_and_rl_vs_val_sku_overlap": 0,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export prime-rl-ready Qwen3.5 reasoning_content SFT train (500) + "
            "held-out messy_compound validation (50) JSONL files."
        )
    )
    parser.add_argument(
        "--dataset-version",
        choices=("v1", "v2", "v3"),
        default="v1",
        help=(
            "Exporter version: 'v1' (Phase C baseline), 'v2' (explicit cap checks + verdict-invariant "
            "benzoate/Sections 2-3), or 'v3' (+ verdict-invariant transition-date comparisons, "
            "legacy-26 vs 2023/1545 expanded allergen list tags, and vendor-lot certificate audit)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Gitignored output directory (default: data_rl/stage3/sft_qwen35_reasoning[_v2|_v3]).",
    )
    parser.add_argument("--val-count", type=int, default=DEFAULT_VAL_COUNT)
    parser.add_argument("--val-start-index", type=int, default=DEFAULT_VAL_START_INDEX)
    parser.add_argument(
        "--verify-expected-sha256",
        action="store_true",
        help="Fail fast (exit 2) unless exported train.jsonl and validation.jsonl match pinned SHA-256 hashes.",
    )
    parser.add_argument("--expected-train-sha256", default=None)
    parser.add_argument("--expected-val-sha256", default=None)
    args = parser.parse_args(argv)

    default_dirs = {
        "v1": Path("data_rl/stage3/sft_qwen35_reasoning"),
        "v2": Path("data_rl/stage3/sft_qwen35_reasoning_v2"),
        "v3": Path("data_rl/stage3/sft_qwen35_reasoning_v3"),
    }
    out_dir = args.out_dir or default_dirs[args.dataset_version]

    manifest = export_qwen35_sft_dataset(
        out_dir,
        val_count=args.val_count,
        val_start_index=args.val_start_index,
        dataset_version=args.dataset_version,
    )
    tr = manifest["train"]
    va = manifest["validation"]
    print(f"Exported Qwen3.5 reasoning_content SFT dataset ({args.dataset_version}) -> {out_dir}/manifest.json")
    print(
        f"  train.jsonl:      {tr['count']} rows (seeds {tr['seed_min']}..{tr['seed_max']}, "
        f"allergen={tr['allergen_violation_rows']}, decoy={tr['decoy_rows']}, sha256={tr['sha256']})"
    )
    print(
        f"  validation.jsonl: {va['count']} rows (seeds {va['seed_min']}..{va['seed_max']}, "
        f"allergen={va['allergen_violation_rows']}, decoy={va['decoy_rows']}, sha256={va['sha256']})"
    )

    pinned_map = {
        "v1": (EXPECTED_TRAIN_SHA256, EXPECTED_VAL_SHA256),
        "v2": (EXPECTED_V2_TRAIN_SHA256, EXPECTED_V2_VAL_SHA256),
        "v3": (EXPECTED_V3_TRAIN_SHA256, EXPECTED_V3_VAL_SHA256),
    }
    pinned_tr, pinned_va = pinned_map[args.dataset_version]
    exp_tr = args.expected_train_sha256 or (pinned_tr if args.verify_expected_sha256 else None)
    exp_va = args.expected_val_sha256 or (pinned_va if args.verify_expected_sha256 else None)
    mismatches: list[str] = []
    if exp_tr and tr["sha256"] != exp_tr:
        mismatches.append(f"train.jsonl sha256={tr['sha256']} != expected={exp_tr}")
    if exp_va and va["sha256"] != exp_va:
        mismatches.append(f"validation.jsonl sha256={va['sha256']} != expected={exp_va}")
    if mismatches:
        print("ERROR: SHA-256 verification failed: " + "; ".join(mismatches), file=sys.stderr)
        return 2
    if exp_tr or exp_va:
        print(f"OK: Verified exact {args.dataset_version} SHA-256 match for exported train.jsonl and validation.jsonl.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
