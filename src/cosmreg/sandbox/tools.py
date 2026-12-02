"""Concrete Gate 2 SandboxTool implementations with strict JSON schemas and anti-dump guards."""

from __future__ import annotations

from typing import Any, ClassVar

from cosmreg.canonical import canonicalize_target
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.schemas import ComplianceAuditOutput, Jurisdiction, RegulationMode, StatutoryRule

MAX_REGULATION_RESULTS = 6
MAX_CATALOG_RESULTS = 8
_DISALLOWED_WILDCARD_QUERIES: frozenset[str] = frozenset(
    {"", "*", "**", "all", "any", "everything", "rules", "list", "none", "%"}
)


def _is_wildcard_query(query: str) -> bool:
    norm = query.strip().lower()
    return len(norm) < 2 or norm in _DISALLOWED_WILDCARD_QUERIES


class BaseGate2Tool:
    """Base class for Gate 2 tools conforming to the CosmRegEnv SandboxTool protocol."""

    name: str
    description: str
    parameters_schema: ClassVar[dict[str, Any]]

    def call(self, arguments: dict[str, Any]) -> dict[str, Any]:
        payload, _ = self.execute(arguments)
        return payload

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Execute tool and return ``(result_payload, is_invalid_call)``."""
        raise NotImplementedError


class ListQmsDocumentsTool(BaseGate2Tool):
    name = "list_qms_documents"
    description = (
        "List files and metadata in the product QMS repository (filenames, folders, SKUs, dates, "
        "and lot numbers). Supports optional filtering by folder, sku, or filename/title query. "
        "Does not return file contents; call read_document(doc_id) to inspect a file."
    )
    parameters_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Optional folder filter (e.g., 'formulas', 'coas', 'allergens', 'qc_labs', 'change_control', 'emails', 'labels', 'receiving').",
            },
            "sku": {
                "type": "string",
                "description": "Optional SKU filter (e.g., 'SKU-SER-401').",
            },
            "query": {
                "type": "string",
                "description": "Optional substring filter over doc_id, filename, title, or lot_number.",
            },
        },
        "additionalProperties": False,
    }

    def __init__(self, workspace: QMSWorkspace) -> None:
        self._ws = workspace

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        allowed_keys = {"folder", "sku", "query"}
        if not isinstance(arguments, dict) or not set(arguments.keys()).issubset(allowed_keys):
            return {"error": f"Invalid arguments for {self.name}: {arguments}"}, True
        folder = arguments.get("folder")
        sku = arguments.get("sku")
        query = arguments.get("query")
        docs = self._ws.list_documents(
            folder=str(folder) if folder is not None else None,
            sku=str(sku) if sku is not None else None,
            query=str(query) if query is not None else None,
        )
        return (
            {
                "total_count": len(docs),
                "folders_available": self._ws.folders,
                "documents": docs,
            },
            False,
        )


class ReadDocumentTool(BaseGate2Tool):
    name = "read_document"
    description = (
        "Read the full raw text content of a single QMS document by its exact doc_id "
        "(obtained from list_qms_documents)."
    )
    parameters_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "doc_id": {
                "type": "string",
                "description": "Exact document ID from list_qms_documents.",
            }
        },
        "required": ["doc_id"],
        "additionalProperties": False,
    }

    def __init__(self, workspace: QMSWorkspace) -> None:
        self._ws = workspace

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if not isinstance(arguments, dict) or "doc_id" not in arguments:
            return {"error": "Missing required argument 'doc_id'."}, True
        doc_id = str(arguments["doc_id"]).strip()
        if not doc_id:
            return {"error": "Argument 'doc_id' cannot be empty."}, True
        doc = self._ws.get_document(doc_id)
        if doc is None:
            return {"error": f"Document not found: {doc_id!r}"}, True
        return (
            {
                "doc_id": doc.doc_id,
                "filename": doc.filename,
                "folder": doc.folder,
                "sku": doc.sku,
                "doc_type": doc.doc_type,
                "title": doc.title,
                "date": doc.date,
                "lot_number": doc.lot_number,
                "material_code": doc.material_code,
                "content": doc.content,
            },
            False,
        )


MAX_TEXT_SEARCH_RESULTS = 8


class SearchQmsTextTool(BaseGate2Tool):
    name = "search_qms_text"
    description = (
        "Full-text search across QMS document titles, lot numbers, material codes, and file contents. "
        "Returns up to 8 ranked document matches with 1-line snippets (never full file dumps). "
        "Use this to locate lot-indexed COAs, CAPAs, allergen certs, or buried attachments across "
        "large repositories, then call read_document(doc_id) on specific hits."
    )
    parameters_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Specific lot number, material code, CAS number, or keyword (minimum 3 characters; wildcards rejected).",
            },
            "folder": {
                "type": "string",
                "description": "Optional folder filter (e.g., 'coas', 'allergens', 'change_control', 'qc_labs', 'emails', 'receiving').",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, workspace: QMSWorkspace) -> None:
        self._ws = workspace

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        allowed_keys = {"query", "folder"}
        if (
            not isinstance(arguments, dict)
            or "query" not in arguments
            or not set(arguments.keys()).issubset(allowed_keys)
        ):
            return {"error": f"Invalid arguments for {self.name}: {arguments}"}, True
        query = str(arguments["query"]).strip()
        if len(query) < 3 or _is_wildcard_query(query):
            return {
                "error": (
                    "Query rejected: search_qms_text requires a specific query of at least "
                    "3 characters (no wildcards or empty queries)."
                )
            }, True
        folder = arguments.get("folder")
        matches = self._ws.search_text(
            query,
            folder=str(folder) if folder is not None else None,
            limit=MAX_TEXT_SEARCH_RESULTS,
        )
        return (
            {
                "query": query,
                "folder": folder,
                "match_count": len(matches),
                "capped_at": MAX_TEXT_SEARCH_RESULTS,
                "matches": matches,
            },
            False,
        )


class SearchSupplierCatalogTool(BaseGate2Tool):
    name = "search_supplier_catalog"
    description = (
        "Search the raw-material supplier specification catalog by trade name, vendor code, "
        "INCI name, or CAS number to retrieve component compositions. Note: some components "
        "are themselves trade-name sub-blends (is_sub_blend=true) requiring a follow-up query."
    )
    parameters_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Specific trade name, vendor code, ingredient name, or CAS number (wildcards/empty queries rejected).",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, workspace: QMSWorkspace) -> None:
        self._ws = workspace

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if not isinstance(arguments, dict) or "query" not in arguments:
            return {"error": "Missing required argument 'query'."}, True
        query = str(arguments["query"]).strip()
        if _is_wildcard_query(query):
            return {
                "error": "Query rejected: provide a specific trade name, vendor code, or substance (no wildcards/empty queries)."
            }, True

        q_low = query.lower()
        q_canon = canonicalize_target(query).lower()
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in self._ws.supplier_catalog:
            score = 0
            tn_low = entry.trade_name.lower()
            vc_low = entry.vendor_code.lower()
            if q_low == tn_low or q_low == vc_low:
                score = 100
            elif q_low in tn_low or q_low in vc_low:
                score = 70
            else:
                comp_blob = " ".join(
                    f"{c.name} {c.cas or ''} {c.notes}" for c in entry.components
                ).lower()
                if q_low in comp_blob or (q_canon and q_canon in comp_blob):
                    score = 40
                elif q_low in entry.vendor.lower() or q_low in entry.notes.lower():
                    score = 20
            if score > 0:
                scored.append((score, entry.model_dump(mode="json")))

        scored.sort(key=lambda item: (-item[0], item[1]["trade_name"]))
        matches = [item[1] for item in scored[:MAX_CATALOG_RESULTS]]
        return {"query": query, "match_count": len(matches), "matches": matches}, False


class LookupRegulationTool(BaseGate2Tool):
    name = "lookup_regulation"
    description = (
        "Search the deterministic EU (Regulation 1223/2009) or US (FDA OTC Monographs M006/M020, "
        "21 CFR 700, MoCRA, FD&C Act) statutory rule store by substance INCI/alias, CAS number, "
        "rule_id, or regulatory topic. Returns up to 6 most relevant statutory rules including "
        "placing-on-market and making-available transition dates where applicable."
    )
    parameters_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "jurisdiction": {
                "type": "string",
                "enum": ["EU", "US"],
                "description": "Target regulatory jurisdiction ('EU' or 'US').",
            },
            "query": {
                "type": "string",
                "description": "Specific substance name, CAS number, rule_id, or topic (e.g., 'phenoxyethanol', '69-72-7', 'allergen', 'mocra'). Empty/wildcard queries are rejected.",
            },
        },
        "required": ["jurisdiction", "query"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        workspace: QMSWorkspace,
        *,
        regulation_mode: RegulationMode = "raw_statute",
    ) -> None:
        self._ws = workspace
        self.regulation_mode: RegulationMode = regulation_mode

    def _format_rule(self, r: StatutoryRule) -> dict[str, Any]:
        if self.regulation_mode == "open_book_summary":
            return {
                "rule_id": r.rule_id,
                "jurisdiction": r.jurisdiction.value,
                "title": r.title,
                "source_citation": r.source_citation,
                "expected_target_format": r.expected_target_format,
                "rule_summary": r.summary_for_open_book,
                "limits_by_product_type": r.limits_by_product_type or None,
                "default_max_pct": r.default_max_pct,
                "min_pct": r.min_pct,
                "max_pct": r.max_pct,
                "max_ppm": r.max_ppm,
                "trigger_ppm": r.trigger_ppm,
                "trigger_pct": r.trigger_pct,
                "allowed_product_types": r.allowed_product_types or None,
                "prohibited_product_types": r.prohibited_product_types or None,
                "prohibited_age_groups": r.prohibited_age_groups or None,
                "placing_on_market_effective_date": r.placing_on_market_effective_date,
                "making_available_effective_date": r.making_available_effective_date,
                "legacy_default_max_pct": r.legacy_default_max_pct,
                "legacy_trigger_ppm": r.legacy_trigger_ppm,
                **(
                    {
                        "expanded_target_inci": list(r.expanded_target_inci),
                        "expanded_placing_on_market_effective_date": r.expanded_placing_on_market_effective_date,
                        "expanded_making_available_effective_date": r.expanded_making_available_effective_date,
                    }
                    if r.expanded_target_inci
                    else {}
                ),
            }

        # Strict raw_statute mode: structured official legal text columns ONLY
        # (no pre-computed stoichiometric multipliers, no pre-solved English summaries,
        # no pre-parsed product-type limit maps).
        entry: dict[str, Any] = {
            "rule_id": r.rule_id,
            "jurisdiction": r.jurisdiction.value,
            "regulation_group": r.regulation_group,
            "entry_number": r.raw_entry_number or r.source_citation,
            "source_citation": r.source_citation,
            "expected_target_format": r.expected_target_format,
            "chemical_identification": r.raw_chemical_identification,
            "inci_names": list(r.target_inci),
            "cas_numbers": list(r.cas_numbers),
            "product_type_body_parts": r.raw_product_type_body_parts,
            "max_concentration_as_written": r.raw_max_concentration,
            "conditions_and_warnings": r.raw_conditions_and_warnings,
            "effective_dates_text": r.raw_effective_dates or None,
            "placing_on_market_effective_date": r.placing_on_market_effective_date,
            "making_available_effective_date": r.making_available_effective_date,
        }
        if r.legacy_default_max_pct is not None:
            entry["legacy_default_max_pct"] = r.legacy_default_max_pct
        if r.legacy_trigger_ppm is not None:
            entry["legacy_trigger_ppm"] = r.legacy_trigger_ppm
        if r.expanded_target_inci:
            entry["expanded_target_inci"] = list(r.expanded_target_inci)
            entry["expanded_placing_on_market_effective_date"] = (
                r.expanded_placing_on_market_effective_date
            )
            entry["expanded_making_available_effective_date"] = (
                r.expanded_making_available_effective_date
            )
        if r.benchmark_threshold:
            entry["benchmark_operational_threshold_non_statutory"] = (
                f"Benchmark Operational Threshold (non-statutory): {r.benchmark_threshold}"
            )
        return entry

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if not isinstance(arguments, dict) or "jurisdiction" not in arguments or "query" not in arguments:
            return {"error": "Missing required arguments 'jurisdiction' and 'query'."}, True
        jur_raw = str(arguments["jurisdiction"]).strip().upper()
        if jur_raw not in ("EU", "US"):
            return {"error": f"Invalid jurisdiction {jur_raw!r}; expected 'EU' or 'US'."}, True
        jur = Jurisdiction(jur_raw)

        query = str(arguments["query"]).strip()
        if _is_wildcard_query(query):
            return {
                "error": "Query rejected: wildcard or empty regulation dumps are not allowed. Query a specific substance, CAS, rule_id, or obligation."
            }, True

        q_low = query.lower()
        q_upper = query.upper()
        q_canon = canonicalize_target(query)
        tokens = [t for t in q_low.replace("-", " ").split() if len(t) >= 2]

        scored: list[tuple[int, StatutoryRule]] = []
        for rule in self._ws.rule_store.ordered_rules:
            if rule.jurisdiction != jur:
                continue
            score = 0
            if q_upper == rule.rule_id:
                score += 120
            elif q_upper in rule.rule_id:
                score += 60

            rule_targets = {canonicalize_target(t) for t in rule.target_inci}
            if q_canon and q_canon in rule_targets:
                score += 95
            if any(q_low == cas.lower() for cas in rule.cas_numbers):
                score += 90

            blob_parts = [
                rule.rule_id,
                rule.title,
                rule.regulation_group,
                rule.source_citation,
                rule.raw_entry_number,
                rule.raw_chemical_identification,
                rule.raw_product_type_body_parts,
                rule.raw_max_concentration,
                rule.raw_conditions_and_warnings,
                " ".join(rule.target_inci),
                " ".join(rule.cas_numbers),
            ]
            if self.regulation_mode == "open_book_summary":
                blob_parts.append(rule.summary_for_open_book)
            blob = " ".join(blob_parts).lower()
            if q_low in blob:
                score += 35
            elif tokens:
                token_hits = sum(1 for tok in tokens if tok in blob)
                if token_hits > 0:
                    score += 12 * token_hits

            if score > 0:
                scored.append((score, rule))

        scored.sort(key=lambda item: (-item[0], item[1].rule_id))
        top_rules = [item[1] for item in scored[:MAX_REGULATION_RESULTS]]
        formatted = [self._format_rule(r) for r in top_rules]
        return (
            {
                "jurisdiction": jur.value,
                "query": query,
                "regulation_mode": self.regulation_mode,
                "match_count": len(formatted),
                "capped_at": MAX_REGULATION_RESULTS,
                "matches": formatted,
            },
            False,
        )


def _build_submit_audit_schema() -> dict[str, Any]:
    audit_schema = ComplianceAuditOutput.model_json_schema()
    audit_schema.pop("title", None)
    props = audit_schema.get("properties")
    if isinstance(props, dict):
        props.pop("scenario_id", None)
    req = audit_schema.get("required")
    if isinstance(req, list):
        audit_schema["required"] = [field for field in req if field != "scenario_id"]
    audit_schema["additionalProperties"] = False
    return audit_schema


class SubmitAuditTool(BaseGate2Tool):
    name = "submit_audit"
    description = (
        "Terminal tool: submit your final compliance audit as flat top-level JSON arguments "
        "(overall_verdict, market_verdicts, violations, claim_audits, resolved_concentrations_pct, "
        "missing_blocking_documents) to end the investigation and receive deterministic grading. "
        "Do NOT wrap arguments in an outer 'audit' key or pass a JSON-encoded string; "
        "scenario_id is populated automatically. Call this ONLY once your investigation is complete."
    )
    parameters_schema: ClassVar[dict[str, Any]] = _build_submit_audit_schema()

    def execute(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if not isinstance(arguments, dict):
            return {
                "error": (
                    "Pass a JSON object, not a JSON-encoded string or non-object, for submit_audit."
                )
            }, True
        if "audit" in arguments:
            return {
                "error": (
                    "Remove the extra 'audit' wrapper; pass overall_verdict, market_verdicts, "
                    "violations, claim_audits, resolved_concentrations_pct, and "
                    "missing_blocking_documents directly at top level."
                )
            }, True
        return {"submitted": True, "audit": arguments}, False


def build_gate2_tools(
    workspace: QMSWorkspace,
    *,
    enable_text_search: bool = False,
    regulation_mode: RegulationMode = "raw_statute",
) -> dict[str, BaseGate2Tool]:
    """Instantiate Gate 2 (5 tools) or Gate 2.5 (6 tools incl. search_qms_text) bound to workspace."""
    tools: list[BaseGate2Tool] = [
        ListQmsDocumentsTool(workspace),
        ReadDocumentTool(workspace),
        SearchSupplierCatalogTool(workspace),
        LookupRegulationTool(workspace, regulation_mode=regulation_mode),
        SubmitAuditTool(),
    ]
    if enable_text_search:
        tools.insert(2, SearchQmsTextTool(workspace))
    return {t.name: t for t in tools}
