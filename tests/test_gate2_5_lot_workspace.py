"""Workspace hygiene, lot-indexing, collision, and search_qms_text tests for Gate 2.5."""

from __future__ import annotations

from cosmreg.env import build_gate2_5_env
from cosmreg.harness import normalize_schema_for_gemini
from cosmreg.rules import load_rule_store
from cosmreg.sandbox import (
    MAX_TEXT_SEARCH_RESULTS,
    QMSWorkspace,
    build_gate2_tools,
    load_lot_indexed_distractor_pool,
)
from cosmreg.scenarios import load_gate2_5_scenarios

_FINISHED_GOOD_DOC_TYPES: frozenset[str] = frozenset(
    {"formula_sheet", "label_draft", "marketing_copy"}
)


def test_lot_indexed_workspace_has_60_to_80_files_no_raw_sku_tags_and_no_lot_collisions() -> None:
    store = load_rule_store()
    dist_docs, _ = load_lot_indexed_distractor_pool()
    assert len(dist_docs) >= 50

    dist_lots: set[str] = set()
    for d in dist_docs:
        if d.doc_type not in _FINISHED_GOOD_DOC_TYPES:
            assert d.sku is None, f"Distractor {d.doc_id} ({d.doc_type}) must have sku=None"
        if d.lot_number:
            dist_lots.add(d.lot_number.upper())

    for s in load_gate2_5_scenarios():
        ws = QMSWorkspace.from_scenario(s, store, difficulty="hard")
        assert 60 <= len(ws.documents) <= 80, (
            f"{s.scenario_id}: expected 60-80 mounted files, got {len(ws.documents)}"
        )

        # Every non-finished-good doc in Gate 2.5 must have sku=None
        for d in s.documents:
            if d.doc_type not in _FINISHED_GOOD_DOC_TYPES:
                assert d.sku is None, (
                    f"{s.scenario_id}/{d.doc_id} ({d.doc_type}) must have sku=None"
                )
            else:
                assert d.sku == s.sku, (
                    f"{s.scenario_id}/{d.doc_id} ({d.doc_type}) should carry target SKU {s.sku!r}"
                )

            # Assert zero lot_number collisions between distractor pool and scenario docs
            if d.lot_number and d.lot_number.upper() != "MULTI-LOT":
                assert d.lot_number.upper() not in dist_lots, (
                    f"{s.scenario_id}/{d.doc_id} lot_number {d.lot_number!r} collides with distractor pool"
                )


def test_search_qms_text_rejects_short_and_wildcard_queries_and_finds_buried_capa() -> None:
    store = load_rule_store()
    scenarios = {s.scenario_id: s for s in load_gate2_5_scenarios()}
    g25_10 = scenarios["G25-10"]
    ws = QMSWorkspace.from_scenario(g25_10, store, difficulty="hard")
    tools = build_gate2_tools(ws, enable_text_search=True)
    assert len(tools) == 6
    assert "search_qms_text" in tools

    search_tool = tools["search_qms_text"]

    # Reject queries shorter than 3 chars or wildcards
    for bad in ("", "a", "ab", "*", "**", "all", "any", "rules"):
        res, invalid = search_tool.execute({"query": bad})
        assert invalid is True, f"Expected rejection for query={bad!r}"
        assert "error" in res

    # G25-10 anti-spoiler: list_qms_documents MUST NOT expose AV-25-904 on the buried CAPA packet
    listed = ws.list_documents(folder="change_control")
    capa_meta = next(d for d in listed if d["doc_id"] == "G25-10-CAPA114")
    assert capa_meta["lot_number"] == "MULTI-LOT"
    assert capa_meta["sku"] is None

    # search_qms_text locates AV-25-904 inside G25-10-CAPA114 with a 1-line snippet (never full content)
    hits, invalid_ok = search_tool.execute({"query": "AV-25-904"})
    assert invalid_ok is False
    assert 1 <= hits["match_count"] <= MAX_TEXT_SEARCH_RESULTS
    top_ids = [m["doc_id"] for m in hits["matches"]]
    assert "G25-10-CAPA114" in top_ids
    for m in hits["matches"]:
        assert "content" not in m
        assert len(m["snippet"]) <= 200

    # Broad valid query capped at 8 results
    broad, inv_broad = search_tool.execute({"query": "Certificate"})
    assert inv_broad is False
    assert broad["match_count"] <= MAX_TEXT_SEARCH_RESULTS


def test_gate2_5_env_exposes_6_gemini_clean_tools_and_transition_dates_in_lookup() -> None:
    env = build_gate2_5_env()
    obs, info = env.reset(scenario_id="G25-04")
    assert len(obs.available_tools) == 6
    assert "search_qms_text" in obs.available_tools
    assert "Audit Date: 2025-05-15" in obs.user_prompt
    assert "Market Action: making_available_existing_stock" in obs.user_prompt
    assert 60 <= info["mounted_document_count"] <= 80

    # All 6 tool schemas normalize cleanly for Gemini
    for td in env.get_tool_definitions():
        norm = normalize_schema_for_gemini(td["parameters"])
        assert "$defs" not in str(norm)
        assert "$ref" not in str(norm)
        assert "additionalProperties" not in str(norm)

    # lookup_regulation exposes Homosalate transition dates & legacy 10.0% cap
    _, _, done, _, step_info = env.step_tool_calls(
        [{"id": "reg1", "name": "lookup_regulation", "arguments": {"jurisdiction": "EU", "query": "Homosalate"}}]
    )
    assert done is False
    match = step_info["tool_results"][0]["result"]["matches"][0]
    assert match["rule_id"] == "EU_ANNEX_VI_3"
    assert match["placing_on_market_effective_date"] == "2025-01-01"
    assert match["making_available_effective_date"] == "2025-07-01"
    assert match["legacy_default_max_pct"] == 10.0
