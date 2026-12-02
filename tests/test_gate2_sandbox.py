"""Unit tests for Gate 2 isolated QMS workspace and 5 SandboxTools."""

from __future__ import annotations

from cosmreg.rules.loader import load_rule_store
from cosmreg.sandbox import (
    MAX_REGULATION_RESULTS,
    QMSWorkspace,
    build_gate2_tools,
    load_distractor_pool,
)
from cosmreg.schemas import (
    DocumentArtifact,
    ExpectedSummary,
    Jurisdiction,
    ResolvedProductState,
    Scenario,
    SupplierCatalogComponent,
    SupplierCatalogEntry,
    Verdict,
)


def _sample_gate2_scenario() -> Scenario:
    return Scenario(
        scenario_id="G2-TEST-01",
        tier=4,
        title="Sandbox Unit Test Serum",
        product_brief="Audit SKU-TEST-01 for EU leave-on compliance.",
        targets_to_resolve=["PHENOXYETHANOL"],
        optimal_turns=7,
        include_distractor_pack=True,
        documents=[
            DocumentArtifact(
                doc_id="DOC-F1",
                doc_type="formula_sheet",
                title="Master Formula Rev 2.0",
                date="2025-04-01",
                status="ACTIVE",
                folder="formulas",
                filename="sku_test_01_formula_rev2.txt",
                sku="SKU-TEST-01",
                content="Batch size: 100 kg. PeptiMatrix-Test: 6.0 kg.",
            ),
            DocumentArtifact(
                doc_id="DOC-F0",
                doc_type="formula_sheet",
                title="Master Formula Rev 1.0",
                date="2024-06-01",
                status="SUPERSEDED",
                folder="formulas",
                filename="sku_test_01_formula_rev1.txt",
                sku="SKU-TEST-01",
                content="Batch size: 100 kg. Phenoxyethanol: 0.5 kg.",
            ),
        ],
        supplier_catalog=[
            SupplierCatalogEntry(
                trade_name="PeptiMatrix-Test",
                vendor="BioForm AG",
                vendor_code="BF-PM1",
                components=[
                    SupplierCatalogComponent(
                        name="AquaBase-Test", percentage_w_w=35.0, is_sub_blend=True
                    ),
                    SupplierCatalogComponent(name="Glycerin", cas="56-81-5", percentage_w_w=65.0),
                ],
            ),
            SupplierCatalogEntry(
                trade_name="AquaBase-Test",
                vendor="BioForm AG",
                vendor_code="BF-AB1",
                components=[
                    SupplierCatalogComponent(
                        name="Phenoxyethanol", cas="122-99-6", percentage_w_w=70.0
                    ),
                    SupplierCatalogComponent(name="Aqua", cas="7732-18-5", percentage_w_w=30.0),
                ],
            ),
        ],
        resolved_state=ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
        ),
        expected_summary=ExpectedSummary(
            overall_verdict=Verdict.COMPLIANT,
            market_verdicts={Jurisdiction.EU: Verdict.COMPLIANT},
            expected_violation_count=0,
        ),
    )


def test_workspace_mounts_distractors_and_never_leaks_status() -> None:
    dist_docs, dist_cat = load_distractor_pool()
    assert len(dist_docs) >= 12
    assert len(dist_cat) >= 3

    scenario = _sample_gate2_scenario()
    ws = QMSWorkspace.from_scenario(scenario, load_rule_store())
    assert len(ws.documents) == len(scenario.documents) + len(dist_docs)

    listed = ws.list_documents()
    assert len(listed) == len(ws.documents)
    for row in listed:
        assert "status" not in row
        assert "content" not in row
        assert "doc_id" in row and "folder" in row and "filename" in row

    # Filtering by SKU isolates target docs without leaking distractors
    sku_docs = ws.list_documents(sku="SKU-TEST-01")
    assert {d["doc_id"] for d in sku_docs} == {"DOC-F0", "DOC-F1"}

    # Filtering by folder returns both target & distractor files interleaved
    formula_docs = ws.list_documents(folder="formulas")
    assert any(d["doc_id"] == "DOC-F1" for d in formula_docs)
    assert any(str(d["doc_id"]).startswith("DIST-") for d in formula_docs)


def test_read_document_and_multi_hop_supplier_catalog() -> None:
    ws = QMSWorkspace.from_scenario(_sample_gate2_scenario(), load_rule_store())
    tools = build_gate2_tools(ws)

    # Valid read
    payload, invalid = tools["read_document"].execute({"doc_id": "DOC-F1"})
    assert invalid is False
    assert "PeptiMatrix-Test" in payload["content"]
    assert "status" not in payload

    # Invalid doc_id
    err_payload, invalid_missing = tools["read_document"].execute({"doc_id": "NON_EXISTENT"})
    assert invalid_missing is True
    assert "error" in err_payload

    # Multi-hop catalog resolution
    hop1, inv1 = tools["search_supplier_catalog"].execute({"query": "PeptiMatrix-Test"})
    assert inv1 is False
    assert hop1["match_count"] == 1
    comps1 = hop1["matches"][0]["components"]
    sub = next(c for c in comps1 if c["name"] == "AquaBase-Test")
    assert sub["is_sub_blend"] is True

    hop2, inv2 = tools["search_supplier_catalog"].execute({"query": "AquaBase-Test"})
    assert inv2 is False
    assert hop2["match_count"] >= 1
    assert hop2["matches"][0]["trade_name"] == "AquaBase-Test"
    assert any(c["name"] == "Phenoxyethanol" for c in hop2["matches"][0]["components"])

    # Wildcard rejected in supplier catalog
    _, inv_wild = tools["search_supplier_catalog"].execute({"query": "*"})
    assert inv_wild is True


def test_lookup_regulation_blocks_wildcard_dumps_and_caps_results() -> None:
    ws = QMSWorkspace.from_scenario(_sample_gate2_scenario(), load_rule_store())
    tools = build_gate2_tools(ws)
    reg_tool = tools["lookup_regulation"]

    # Reject empty/wildcard/dump queries
    for bad_query in ("", " ", "*", "**", "all", "ALL", "any", "rules", "a"):
        payload, is_invalid = reg_tool.execute({"jurisdiction": "EU", "query": bad_query})
        assert is_invalid is True, f"Expected wildcard rejection for {bad_query!r}"
        assert "error" in payload

    # Invalid jurisdiction rejected
    _, inv_jur = reg_tool.execute({"jurisdiction": "JP", "query": "phenoxyethanol"})
    assert inv_jur is True

    # Broad valid query is capped at MAX_REGULATION_RESULTS (6)
    broad, inv_broad = reg_tool.execute({"jurisdiction": "EU", "query": "annex"})
    assert inv_broad is False
    assert 1 <= broad["match_count"] <= MAX_REGULATION_RESULTS
    assert len(broad["matches"]) <= MAX_REGULATION_RESULTS

    # Specific substance query returns exact rule at top
    exact, inv_exact = reg_tool.execute({"jurisdiction": "EU", "query": "phenoxyethanol"})
    assert inv_exact is False
    assert exact["match_count"] >= 1
    assert exact["matches"][0]["rule_id"] == "EU_ANNEX_V_29"

    # CAS lookup works
    cas_res, inv_cas = reg_tool.execute({"jurisdiction": "EU", "query": "69-72-7"})
    assert inv_cas is False
    assert any(m["rule_id"].startswith("EU_ANNEX_III_98") for m in cas_res["matches"])


def test_submit_audit_tool_is_flattened_without_scenario_id() -> None:
    ws = QMSWorkspace.from_scenario(_sample_gate2_scenario(), load_rule_store())
    tools = build_gate2_tools(ws)
    schema = tools["submit_audit"].parameters_schema
    assert "audit" not in schema["properties"]
    assert "scenario_id" not in schema["properties"]
    assert "scenario_id" not in schema["required"]
    assert "overall_verdict" in schema["properties"]
    assert "market_verdicts" in schema["properties"]

    res, inv = tools["submit_audit"].execute(
        {"overall_verdict": "COMPLIANT", "market_verdicts": {"EU": "COMPLIANT"}}
    )
    assert inv is False
    assert res["submitted"] is True
    assert res["audit"]["overall_verdict"] == "COMPLIANT"

    bad_res, bad_inv = tools["submit_audit"].execute({"audit": {"overall_verdict": "COMPLIANT"}})
    assert bad_inv is True
    assert "extra 'audit' wrapper" in bad_res["error"]
