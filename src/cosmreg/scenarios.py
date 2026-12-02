"""Scenario dataset loader and deterministic prompt renderer."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from cosmreg.canonical import canonicalize_target
from cosmreg.rules.loader import (
    RuleStore,
    data_root,
    load_rule_store,
    render_closed_book_rule_index,
    render_open_book_rule_reference,
)
from cosmreg.schemas import ComplianceAuditOutput, Scenario

_EXPLICIT_TARGET_BASIS: dict[str, str] = {
    "METHYLPARABEN": "% w/w as ester",
    "ETHYLPARABEN": "% w/w as ester",
    "PROPYLPARABEN": "% w/w as ester",
    "BUTYLPARABEN": "% w/w as ester",
    "BUTYLPARABEN + PROPYLPARABEN": "% w/w as 4-hydroxybenzoic acid eq",
    "RETINOL EQUIVALENTS": "% w/w RE",
    "RETINYL PALMITATE": "% w/w as ester",
    "RETINYL ACETATE": "% w/w as ester",
    "BENZOIC ACID EQUIVALENTS": "% w/w acid eq",
    "SODIUM BENZOATE": "% w/w as salt",
}


def format_target_with_basis(target: str) -> str:
    """Annotate a target key with its explicit reporting basis for prompt clarity."""
    canon = canonicalize_target(target)
    basis = _EXPLICIT_TARGET_BASIS.get(canon, "% w/w active")
    return f"{target} ({basis})"


def default_scenarios_dir() -> Path:
    return data_root() / "scenarios"


def load_scenarios(
    scenarios_dir: Path | None = None,
    tier: int | None = None,
) -> list[Scenario]:
    """Load and validate all scenario YAML files sorted by scenario_id."""
    root = scenarios_dir or default_scenarios_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"Scenarios directory not found: {root}")

    yaml_files = sorted(root.rglob("*.yaml"))
    if not yaml_files:
        raise ValueError(f"No scenario YAML files found under {root}")

    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenario = Scenario.model_validate(raw)
        if scenario.scenario_id in seen_ids:
            raise ValueError(f"Duplicate scenario_id {scenario.scenario_id!r} in {path}")
        seen_ids.add(scenario.scenario_id)
        if tier is None or scenario.tier == tier:
            scenarios.append(scenario)

    scenarios.sort(key=lambda s: s.scenario_id)
    return scenarios


def build_system_prompt(
    rule_store: RuleStore | None = None,
    *,
    open_book: bool = False,
) -> str:
    """Build the system prompt with the COMPLETE, UNFILTERED rule catalog and strict JSON schema."""
    store = rule_store or load_rule_store()
    rule_section = (
        render_open_book_rule_reference(store)
        if open_book
        else render_closed_book_rule_index(store)
    )
    schema_json = json.dumps(ComplianceAuditOutput.model_json_schema(), indent=2)

    return (
        "You are a senior dermatology & skincare regulatory compliance auditor.\n"
        "Analyze the messy multi-document formulation, supplier COA/TDS, QC, label, and marketing\n"
        "artifacts carefully. Reconcile document revisions by date and QA sign-off, normalize all\n"
        "units (% w/w, ppm, mg/kg, mg/g, g/kg, ppb), expand trade-name/fragrance blends, roll up\n"
        "cumulative concentrations (including Retinol Equivalents and 4-hydroxybenzoic acid\n"
        "equivalents where applicable), and evaluate compliance for EVERY target market.\n\n"
        "STRICT OUTPUT REQUIREMENTS:\n"
        "1. Return ONLY a single valid JSON object matching the ComplianceAuditOutput schema below.\n"
        "2. Do NOT include any extra keys (extra fields are forbidden).\n"
        "3. Cite exact rule_id values from the Rule Reference Index below.\n"
        "4. Use canonical INCI names for ingredients, sorted 'A + B' for active combinations,\n"
        "   CLAIM-<N> for marketing claims, and fixed keys (MOCRA_SAE, MOCRA_SUBSTANTIATION,\n"
        "   LABEL_CONTACT, PRODUCT_LEVEL) for non-ingredient obligations/warnings.\n"
        "   IMPORTANT: For ALL product-level mandatory label warning violations (e.g., Vitamin A\n"
        "   `EU_ANNEX_III_VITAMIN_A_LABEL`, formaldehyde-releaser `EU_ANNEX_V_PREAMBLE_HCHO`, or any\n"
        "   annex UV-filter/active mandatory warning line), `substance_or_target` MUST be the literal\n"
        "   key `PRODUCT_LEVEL` — NEVER the triggering ingredient's INCI name.\n"
        "5. Populate `resolved_concentrations_pct` using the bare target name as the JSON key (e.g.,\n"
        "   `RETINOL EQUIVALENTS`, `BENZOIC ACID EQUIVALENTS`, or individual active INCI names) and\n"
        "   report every value in the EXACT reporting basis shown in parentheses under 'Targets to\n"
        "   Resolve' (e.g., individual esters/salts as `% w/w as ester` or `% w/w as salt`,\n"
        "   `RETINOL EQUIVALENTS` as `% w/w RE`, and acid-equivalent roll-ups as `% w/w acid eq`).\n"
        "6. Category disambiguation: use 'banned_substance' ONLY when a substance is prohibited across\n"
        "   cosmetics in that jurisdiction (e.g., EU Annex II entries, or UV filters absent from US M020).\n"
        "   Use 'prohibited_product_type' when a substance is permitted in some product/age categories\n"
        "   under a restricted annex (e.g., EU Annex III/94 Benzoyl Peroxide artificial nails only,\n"
        "   Annex III/98 Salicylic Acid children < 3 yrs, Annex V/57 MI rinse-off only, Annex VI/3\n"
        "   Homosalate face only) but prohibited in THIS product's category or age group.\n"
        "7. If a product is compliant, output overall_verdict='COMPLIANT' and violations=[].\n"
        "   Do NOT invent false-positive violations.\n\n"
        f"{rule_section}\n\n"
        "REQUIRED JSON SCHEMA (ComplianceAuditOutput):\n"
        f"{schema_json}\n"
    )


def render_user_prompt(scenario: Scenario) -> str:
    """Render the messy multi-document scenario packet (without leaking internal status flags)."""
    markets_str = ", ".join(m.value for m in scenario.resolved_state.markets)
    targets_str = (
        ", ".join(format_target_with_basis(t) for t in scenario.targets_to_resolve)
        if scenario.targets_to_resolve
        else "(none specified)"
    )

    lines = [
        f"=== COMPLIANCE AUDIT PACKET: {scenario.scenario_id} ===",
        f"Title: {scenario.title}",
        f"Target Markets: {markets_str}",
        f"Product Category: {scenario.resolved_state.product_category}",
        f"Intended Regulatory Classification: {scenario.resolved_state.intended_classification}",
        f"Target Consumer Age Group: {scenario.resolved_state.target_age_group}",
        f"Targets to Resolve (report in resolved_concentrations_pct using bare key & exact basis): {targets_str}",
        "",
        "PRODUCT BRIEF:",
        scenario.product_brief.strip(),
        "",
        "=== ATTACHED DOCUMENTS ===",
    ]

    for doc in scenario.documents:
        lines.extend(
            [
                "",
                f"--- DOCUMENT [{doc.doc_id}] ({doc.doc_type}) ---",
                f"Title: {doc.title}",
                f"Date: {doc.date}",
                doc.content.strip(),
            ]
        )

    lines.append("")
    lines.append("Return ONLY the valid ComplianceAuditOutput JSON object.")
    return "\n".join(lines)


def render_scenario_prompt(
    scenario: Scenario,
    rule_store: RuleStore | None = None,
    *,
    open_book: bool = False,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for a Gate 1 single-turn scenario."""
    return build_system_prompt(rule_store, open_book=open_book), render_user_prompt(scenario)


def default_gate2_scenarios_dir() -> Path:
    return data_root() / "scenarios_gate2"


def load_gate2_scenarios(scenarios_dir: Path | None = None) -> list[Scenario]:
    """Load and validate all Gate 2 multi-turn scenario YAML files sorted by scenario_id."""
    root = scenarios_dir or default_gate2_scenarios_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"Gate 2 scenarios directory not found: {root}")

    yaml_files = sorted(
        p for p in root.rglob("*.yaml") if p.name != "distractor_pool.yaml"
    )
    if not yaml_files:
        raise ValueError(f"No Gate 2 scenario YAML files found under {root}")

    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenario = Scenario.model_validate(raw)
        if scenario.scenario_id in seen_ids:
            raise ValueError(f"Duplicate scenario_id {scenario.scenario_id!r} in {path}")
        seen_ids.add(scenario.scenario_id)
        scenarios.append(scenario)

    scenarios.sort(key=lambda s: s.scenario_id)
    return scenarios


def default_gate2_5_scenarios_dir() -> Path:
    return data_root() / "scenarios_gate2_5"


def load_gate2_5_scenarios(scenarios_dir: Path | None = None) -> list[Scenario]:
    """Load and validate all Gate 2.5 frontier lot-indexed scenario YAMLs sorted by scenario_id."""
    root = scenarios_dir or default_gate2_5_scenarios_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"Gate 2.5 scenarios directory not found: {root}")

    yaml_files = sorted(
        p
        for p in root.rglob("*.yaml")
        if p.name not in ("distractor_pool.yaml", "lot_indexed_distractor_pool.yaml")
    )
    if not yaml_files:
        raise ValueError(f"No Gate 2.5 scenario YAML files found under {root}")

    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenario = Scenario.model_validate(raw)
        if scenario.scenario_id in seen_ids:
            raise ValueError(f"Duplicate scenario_id {scenario.scenario_id!r} in {path}")
        seen_ids.add(scenario.scenario_id)
        scenarios.append(scenario)

    scenarios.sort(key=lambda s: s.scenario_id)
    return scenarios


def build_gate2_system_prompt(*, enable_text_search: bool = False) -> str:
    """Build the Gate 2 / Gate 2.5 multi-turn investigation system prompt (no inline thresholds)."""
    search_tool_line = (
        "- `search_qms_text`: full-text search across QMS titles, lot numbers, material codes, and "
        "file bodies (returns up to 8 ranked doc_ids with 1-line snippets). In lot-indexed QMS "
        "repositories, raw-material COAs, allergen certs, CAPAs, QC reports, and emails do NOT "
        "carry finished-product SKU tags—join `SKU -> Master Formula/Batch Ticket -> Material Code "
        "& Lot ID -> search_qms_text(lot_number)`!\n"
        if enable_text_search
        else ""
    )
    return (
        "You are a senior dermatology & skincare regulatory compliance investigator conducting a\n"
        "pre-release audit inside a live Quality Management System (QMS) sandbox.\n\n"
        "AUDIT SCOPE:\n"
        "Your audit covers BOTH:\n"
        "  (a) Statutory regulatory compliance (EU Regulation (EC) No 1223/2009 and/or US FDA\n"
        "      MoCRA, 21 CFR 700, OTC Monographs M006 Acne & M020 Sunscreen, FD&C Act §§ 201(g)/(i)),\n"
        "      including exact effective/transition deadlines for the specified Audit Date and\n"
        "      Market Action (`placing_on_market` vs. `making_available_existing_stock`), AND\n"
        "  (b) Mandatory lot-specific release documentation required to verify compliance for the\n"
        "      EXACT active batch lot (e.g., active-lot Supplier COAs verifying active purity/trace\n"
        "      impurities, current fragrance allergen certificates, and TDS-required lot ICP-MS\n"
        "      heavy-metal assays verifying 21 CFR § 700.13). A COA for a different lot of the same\n"
        "      material does NOT satisfy release for the active production lot.\n\n"
        "INVESTIGATION TOOLS:\n"
        "You do NOT receive files upfront and statutory thresholds are NOT pre-injected. Use tools:\n"
        "- `list_qms_documents`: browse folders, filenames, SKUs, dates, material codes, and lot numbers.\n"
        f"{search_tool_line}"
        "- `read_document`: inspect full text of relevant files (check emails, change controls,\n"
        "  receiving logs, QC lab reports, COAs, TDSs, allergen certs, labels, and marketing copy;\n"
        "  beware of distractor SKUs, other-SKU lots, superseded revisions, unsigned drafts, and\n"
        "  buried multi-lot CAPA/receiving packets).\n"
        "- `search_supplier_catalog`: expand trade-name raw materials (some components are themselves\n"
        "  sub-blends with `is_sub_blend=true` requiring recursive follow-up lookups).\n"
        "- `lookup_regulation`: query EU or US statutory limits, exact `rule_id`s, transition dates,\n"
        "  and obligations by substance INCI/alias, CAS number, rule_id, or topic (wildcards rejected).\n"
        "- `submit_audit`: terminal tool to submit your final ComplianceAuditOutput JSON.\n"
        "You may invoke multiple read/lookup/search tool calls in parallel within a single turn.\n\n"
        "STRICT VERDICT & OUTPUT RULES:\n"
        "1. Precedence across markets: NON_COMPLIANT > INSUFFICIENT_EVIDENCE > COMPLIANT.\n"
        "   - Use `INSUFFICIENT_EVIDENCE` ONLY when mandatory lot-specific release evidence is genuinely\n"
        "     absent or expired/pending for the active lot across the ENTIRE QMS repository (after\n"
        "     checking receiving, change_control, emails, qa_dossier, coas, allergens, qc_labs).\n"
        "     Populate `missing_blocking_documents` ONLY for markets whose verdict is\n"
        "     `INSUFFICIENT_EVIDENCE` (with exact `doc_type`, `target_substance_or_lot` including\n"
        "     the exact missing lot ID, `jurisdiction`, and `blocking_reason`). Whenever NO market\n"
        "     verdict is `INSUFFICIENT_EVIDENCE` (i.e., the audit resolves to `COMPLIANT` or\n"
        "     `NON_COMPLIANT` across all target markets), `missing_blocking_documents` MUST be `[]`\n"
        "     (never attach advisory missing-document notes onto a resolved audit).\n"
        "   - Do NOT lazily abstain if the evidence exists buried in another QMS folder or CAPA packet!\n"
        "   - Do NOT hallucinate `COMPLIANT` or `NON_COMPLIANT` when a mandatory blocking document\n"
        "     for the active lot is genuinely missing and no other statutory violation is established.\n"
        "2. Check transition dates whenever Audit Date & Market Action are provided: do NOT flag a\n"
        "   post-amendment restriction whose placing-on-market or making-available effective date has\n"
        "   NOT yet taken effect on Audit Date (apply legacy limits if applicable).\n"
        "3. Compute exact math from batch masses (kg/g/mg -> % w/w), volumetric % v/v with specific\n"
        "   gravity (% v/v * rho_ingredient / rho_bulk), COA assay purity adjustments, multi-level\n"
        "   nested blend roll-ups, Retinol Equivalents (% RE), and acid equivalents.\n"
        "4. Cite exact `rule_id` values obtained from `lookup_regulation`.\n"
        "5. Use canonical INCI names for ingredients, sorted 'A + B' for active combinations,\n"
        "   CLAIM-<N> for marketing claims, and fixed keys (MOCRA_SAE, MOCRA_SUBSTANTIATION,\n"
        "   LABEL_CONTACT, PRODUCT_LEVEL) for non-ingredient obligations/warnings.\n"
        "   IMPORTANT: For ALL product-level mandatory label warnings (e.g., Vitamin A\n"
        "   `EU_ANNEX_III_VITAMIN_A_LABEL`, formaldehyde-releaser `EU_ANNEX_V_PREAMBLE_HCHO`, or any\n"
        "   annex UV-filter/active mandatory warning statement), `substance_or_target` MUST be the\n"
        "   literal key `PRODUCT_LEVEL` — NEVER the triggering ingredient's INCI name.\n"
        "6. Category disambiguation: use 'banned_substance' ONLY when a substance is prohibited\n"
        "   across cosmetics in that jurisdiction; use 'prohibited_product_type' when permitted in\n"
        "   other product/age categories under a restricted annex.\n"
        "7. Populate `resolved_concentrations_pct` using the bare target name as the JSON key\n"
        "   (e.g., `RETINOL EQUIVALENTS`, `BENZOIC ACID EQUIVALENTS`, or individual active INCI names)\n"
        "   and report every value in the EXACT reporting basis shown in parentheses under 'Targets to\n"
        "   Resolve' (e.g., individual esters/salts reported as `% w/w as ester` or `% w/w as salt`,\n"
        "   whereas any statutory cap violation `calculated_value` uses the statute's own basis such as\n"
        "   `% w/w acid eq` or `% w/w RE`).\n"
        "8. When finished, call `submit_audit` with flat top-level JSON arguments "
        "(`overall_verdict`, `market_verdicts`, `violations`, `claim_audits`, "
        "`resolved_concentrations_pct`, `missing_blocking_documents`) — do NOT wrap them in an "
        "outer `audit` key or pass JSON-encoded strings (`scenario_id` is populated automatically).\n"
    )


def render_gate2_user_prompt(scenario: Scenario) -> str:
    """Render concise Turn 0 intake prompt without pre-attached docs or spoiler targets."""
    markets_str = ", ".join(m.value for m in scenario.resolved_state.markets)
    targets_str = (
        ", ".join(format_target_with_basis(t) for t in scenario.targets_to_resolve)
        if scenario.targets_to_resolve
        else "(none specified)"
    )
    lines = [
        f"=== PRE-RELEASE COMPLIANCE AUDIT REQUEST: {scenario.scenario_id} ===",
        f"Title: {scenario.title}",
        f"Target Markets: {markets_str}",
        f"Product Category: {scenario.resolved_state.product_category}",
        f"Intended Regulatory Classification: {scenario.resolved_state.intended_classification}",
        f"Target Consumer Age Group: {scenario.resolved_state.target_age_group}",
    ]
    if scenario.resolved_state.audit_date is not None:
        lines.append(f"Audit Date: {scenario.resolved_state.audit_date}")
        lines.append(f"Market Action: {scenario.resolved_state.market_action}")
    lines.extend(
        [
            f"Targets to Resolve (report in resolved_concentrations_pct using bare key & exact basis): {targets_str}",
            "",
            "INTAKE BRIEF:",
            scenario.product_brief.strip(),
            "",
            (
                "Investigate the QMS repository, supplier catalog, and statutory rule store using your "
                "tools, then submit your final audit via `submit_audit`."
            ),
        ]
    )
    return "\n".join(lines)


def render_gate2_prompt(
    scenario: Scenario,
    *,
    enable_text_search: bool = False,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for a Gate 2 or Gate 2.5 multi-turn scenario."""
    return (
        build_gate2_system_prompt(enable_text_search=enable_text_search),
        render_gate2_user_prompt(scenario),
    )

