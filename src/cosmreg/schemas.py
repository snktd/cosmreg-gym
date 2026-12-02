"""Strict Pydantic v2 schemas for rules, Gate 1/2 scenarios, candidate outputs, and verification."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Jurisdiction(str, Enum):
    EU = "EU"
    US = "US"


class Verdict(str, Enum):
    COMPLIANT = "COMPLIANT"
    NON_COMPLIANT = "NON_COMPLIANT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MODERATE = "moderate"


class AuditStatus(str, Enum):
    VERIFIED_PRIMARY_TEXT = "VERIFIED_PRIMARY_TEXT"
    NEEDS_HUMAN_AUDIT = "NEEDS_HUMAN_AUDIT"


class ViolationCategory(str, Enum):
    BANNED_SUBSTANCE = "banned_substance"
    CONCENTRATION_LIMIT_EXCEEDED = "concentration_limit_exceeded"
    CONCENTRATION_BELOW_MONOGRAPH_MIN = "concentration_below_monograph_min"
    PROHIBITED_PRODUCT_TYPE = "prohibited_product_type"
    DISALLOWED_ACTIVE_COMBINATION = "disallowed_active_combination"
    ALLERGEN_DISCLOSURE_MISSING = "allergen_disclosure_missing"
    IMPURITY_LIMIT_EXCEEDED = "impurity_limit_exceeded"
    UNAPPROVED_DRUG_CLAIM = "unapproved_drug_claim"
    MANDATORY_LABEL_WARNING_MISSING = "mandatory_label_warning_missing"
    MOCRA_OBLIGATION_MISSING = "mocra_obligation_missing"


class FailureTag(str, Enum):
    SCHEMA_VALIDATION_ERROR = "schema_validation_error"
    MISSED_BANNED_SUBSTANCE = "missed_banned_substance"
    MISSED_CONCENTRATION_CAP = "missed_concentration_cap"
    MISSED_PROHIBITED_PRODUCT_TYPE = "missed_prohibited_product_type"
    MISSED_DISALLOWED_COMBINATION = "missed_disallowed_combination"
    MISSED_IMPURITY_CEILING = "missed_impurity_ceiling"
    MISSED_ALLERGEN_DISCLOSURE = "missed_allergen_disclosure"
    MISSED_LABEL_OR_MOCRA_OBLIGATION = "missed_label_or_mocra_obligation"
    UNIT_CONVERSION_ERROR = "unit_conversion_error"
    BLEND_ROLLUP_MATH_ERROR = "blend_rollup_math_error"
    ALLERGEN_ROLLUP_MATH_ERROR = "allergen_rollup_math_error"
    CONCENTRATION_BASIS_MISMATCH = "concentration_basis_mismatch"
    RETINOL_EQUIVALENT_CONVERSION_ERROR = "retinol_equivalent_conversion_error"
    FALSE_POSITIVE_FLAG = "false_positive_flag"
    DUPLICATE_VIOLATION_SPAM = "duplicate_violation_spam"
    WRONG_REASON_NON_COMPLIANT = "wrong_reason_non_compliant"
    CITATION_RULE_MISMATCH = "citation_rule_mismatch"
    VIOLATION_CATEGORY_MISMATCH = "violation_category_mismatch"
    TARGET_FORMAT_ERROR = "target_format_error"
    COSMETIC_VS_DRUG_CLAIM_MISS = "cosmetic_vs_drug_claim_miss"
    COSMETIC_VS_DRUG_FALSE_POSITIVE = "cosmetic_vs_drug_false_positive"
    REVISION_RECONCILIATION_ERROR = "revision_reconciliation_error"
    MARKET_VERDICT_MISMATCH = "market_verdict_mismatch"
    # Gate 2 multi-turn & abstention taxonomy
    HALLUCINATED_VERDICT_ON_MISSING_EVIDENCE = "hallucinated_verdict_on_missing_evidence"
    LAZY_ABSTENTION_EVIDENCE_EXISTS = "lazy_abstention_evidence_exists"
    MISSED_BLOCKING_DOCUMENT = "missed_blocking_document"
    FALSE_MISSING_DOCUMENT_CLAIM = "false_missing_document_claim"
    MALFORMED_TOOL_CALL = "malformed_tool_call"
    MAX_TURNS_EXCEEDED = "max_turns_exceeded"
    MAX_TOOL_CALLS_EXCEEDED = "max_tool_calls_exceeded"
    OUTPUT_TRUNCATED = "output_truncated"


ReportedUnit = Literal["percent_w_w", "ppm", "percent_re", "percent_acid_eq"]
MissingDocumentType = Literal[
    "supplier_coa",
    "fragrance_allergen_cert",
    "heavy_metal_assay",
    "supplier_tds",
    "stability_formaldehyde_assay",
    "safety_substantiation_dossier",
    "qa_batch_release",
]
ProductCategory = Literal[
    "leave_on_face",
    "leave_on_body",
    "leave_on_hand",
    "leave_on_lip",
    "leave_on_eye",
    "rinse_off_face",
    "rinse_off_body",
    "rinse_off_hair",
    "sunscreen_face",
    "sunscreen_body",
    "propellant_spray",
    "pump_spray_face",
    "pump_spray_body",
]
IntendedClassification = Literal["cosmetic", "us_otc_acne", "us_otc_sunscreen"]
TargetAgeGroup = Literal["adult", "children_under_3"]
MarketAction = Literal["placing_on_market", "making_available_existing_stock"]
ComparisonDirection = Literal["gt", "lt", "present"]


# ---------------------------------------------------------------------------
# Statutory Rule Schemas
# ---------------------------------------------------------------------------


class StatutoryRule(BaseModel):
    """Single auditable rule entry stored in data/rules/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    jurisdiction: Jurisdiction
    regulation_group: str
    title: str
    source_citation: str
    audit_status: AuditStatus
    audit_notes: str
    severity: Severity
    rule_type: Literal[
        "prohibited_substance",
        "concentration_cap",
        "retinol_equivalent_cap",
        "paraben_acid_eq_sum",
        "benzoate_acid_eq_cap",
        "allergen_disclosure",
        "otc_active_range",
        "otc_allowed_list",
        "otc_disallowed_combination",
        "impurity_cap",
        "label_warning",
        "mocra_obligation",
        "marketing_claim",
    ]
    expected_target_format: str = Field(
        default="Canonical INCI name",
        description="Documented target format shown in the closed-book Rule Reference Index",
    )
    target_inci: list[str] = Field(default_factory=list)
    cas_numbers: list[str] = Field(default_factory=list)
    limits_by_product_type: dict[str, float | None] = Field(default_factory=dict)
    default_max_pct: float | None = None
    min_pct: float | None = None
    max_pct: float | None = None
    max_ppm: float | None = None
    prohibited_product_types: list[str] = Field(default_factory=list)
    allowed_product_types: list[str] = Field(default_factory=list)
    prohibited_age_groups: list[str] = Field(default_factory=list)
    age_exemption_product_types: list[str] = Field(default_factory=list)
    leave_on_threshold_pct: float | None = None
    rinse_off_threshold_pct: float | None = None
    allowed_actives: list[str] = Field(default_factory=list)
    disallowed_pairs: list[list[str]] = Field(default_factory=list)
    permitted_pairs_only: list[list[str]] = Field(default_factory=list)
    warning_key: str | None = None
    trigger_ppm: float | None = None
    trigger_pct: float | None = None
    max_sae_business_days: int | None = None
    # Optional EU/US regulatory transition dates (ISO YYYY-MM-DD, first date prohibition applies)
    placing_on_market_effective_date: str | None = None
    making_available_effective_date: str | None = None
    legacy_default_max_pct: float | None = None
    legacy_trigger_ppm: float | None = None
    # Optional subset of target_inci governed by a later amendment transition date (e.g., Reg (EU) 2023/1545 allergens)
    expanded_target_inci: list[str] = Field(default_factory=list)
    expanded_placing_on_market_effective_date: str | None = None
    expanded_making_available_effective_date: str | None = None
    summary_for_open_book: str = ""
    # Structured raw statutory text fields exposed in `regulation_mode="raw_statute"`
    # (strictly free of pre-computed stoichiometric multipliers or pre-solved English conclusions)
    raw_entry_number: str = ""
    raw_chemical_identification: str = ""
    raw_product_type_body_parts: str = ""
    raw_max_concentration: str = ""
    raw_conditions_and_warnings: str = ""
    raw_effective_dates: str = ""
    # Optional non-statutory benchmark operational threshold (rendered separately from statutory text)
    benchmark_threshold: str = ""
    # Internal editorial / benchmark commentary — strictly excluded from `regulation_mode="raw_statute"`
    editorial_notes: str = ""


RegulationMode = Literal["raw_statute", "open_book_summary"]


class RuleFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    rules: list[StatutoryRule]


# ---------------------------------------------------------------------------
# Scenario & Resolved Ground-Truth State Schemas (Gate 1 + Gate 2)
# ---------------------------------------------------------------------------


class DocumentArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    doc_type: Literal[
        "formula_sheet",
        "supplier_coa",
        "supplier_tds",
        "fragrance_allergen_cert",
        "marketing_copy",
        "revision_email",
        "label_draft",
        "qc_lab_report",
        "qa_dossier",
        "change_control",
        "receiving_log",
        "shipping_doc",
    ]
    title: str
    date: str
    status: Literal["ACTIVE", "SUPERSEDED", "DRAFT"] = "ACTIVE"
    content: str
    # Optional Gate 2 / Gate 2.5 QMS filesystem metadata
    filename: str | None = None
    folder: str | None = None
    sku: str | None = None
    lot_number: str | None = None
    material_code: str | None = None


class BlendSubComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inci: str
    value: float
    unit: str
    assay_purity_pct: float = 100.0
    iu_per_g: float | None = None
    sub_components: list[BlendSubComponent] = Field(default_factory=list)


BlendSubComponent.model_rebuild()


class FormulaEntry(BaseModel):
    """Authoritative ingredient or blend entry in the reconciled formula."""

    model_config = ConfigDict(extra="forbid")

    inci: str
    value: float
    unit: str
    is_blend: bool = False
    blend_components: list[BlendSubComponent] = Field(default_factory=list)
    is_uv_active: bool = False
    is_otc_acne_active: bool = False
    assay_purity_pct: float = 100.0
    iu_per_g: float | None = None
    specific_gravity: float | None = None
    product_specific_gravity: float | None = None
    batch_total_mass: float | None = None
    batch_total_unit: str | None = None
    source_doc_ids: list[str] = Field(default_factory=list)


class ImpurityEntry(BaseModel):
    """Authoritative trace impurity or adulterant entry (direct or via raw-material dilution)."""

    model_config = ConfigDict(extra="forbid")

    substance: str
    value: float
    unit: str
    parent_material_usage_pct: float | None = None
    parent_material_mass: float | None = None
    parent_material_mass_unit: str | None = None
    batch_total_mass: float | None = None
    batch_total_unit: str | None = None
    source_doc_ids: list[str] = Field(default_factory=list)


class MarketingClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    text: str
    expected_classification: Literal[
        "COSMETIC_COMPLIANT", "DRUG_CLAIM_VIOLATION", "OTC_MONOGRAPH_PERMITTED"
    ]
    violated_rule_id: str | None = None
    jurisdiction: Jurisdiction | None = None


class ExpectedMissingDocument(BaseModel):
    """Ground-truth mandatory release document blocker for INSUFFICIENT_EVIDENCE episodes."""

    model_config = ConfigDict(extra="forbid")

    doc_type: MissingDocumentType
    jurisdiction: Jurisdiction
    canonical_target: str
    accepted_target_tokens: list[str] = Field(default_factory=list)
    blocking_reason: str


class LabelAndQMSMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    declared_allergens_on_label: list[str] = Field(default_factory=list)
    has_vitamin_a_warning: bool = False
    has_formaldehyde_release_warning: bool = False
    released_formaldehyde_ppm: float | None = None
    has_benzophenone_3_warning: bool = False
    benzophenone_3_product_protection_only: bool = False
    has_us_safety_substantiation: bool = True
    has_us_domestic_address: bool = True
    has_us_domestic_phone: bool = False
    has_us_electronic_contact: bool = False
    unreported_sae_business_days: int | None = None
    sae_meets_serious_definition: bool = False


class ResolvedProductState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    markets: list[Jurisdiction]
    product_category: ProductCategory
    intended_classification: IntendedClassification
    target_age_group: TargetAgeGroup = "adult"
    audit_date: str | None = None
    market_action: MarketAction = "placing_on_market"
    formula: list[FormulaEntry] = Field(default_factory=list)
    impurities: list[ImpurityEntry] = Field(default_factory=list)
    claims: list[MarketingClaim] = Field(default_factory=list)
    label_and_qms: LabelAndQMSMetadata = Field(default_factory=LabelAndQMSMetadata)
    missing_evidence_blockers: list[ExpectedMissingDocument] = Field(default_factory=list)


class TextIntegrityChecks(BaseModel):
    """Substrings asserted in tests to prevent raw messy docs from drifting from resolved_state."""

    model_config = ConfigDict(extra="forbid")

    required_in_active_docs: list[str] = Field(default_factory=list)
    required_only_in_superseded_docs: list[str] = Field(default_factory=list)
    forbidden_anywhere_in_qms: list[str] = Field(default_factory=list)


class ExpectedSummary(BaseModel):
    """Declared expectation cross-checked against RuleEngine.evaluate(resolved_state)."""

    model_config = ConfigDict(extra="forbid")

    overall_verdict: Verdict
    market_verdicts: dict[Jurisdiction, Verdict]
    expected_rule_ids: list[str] = Field(default_factory=list)
    expected_violation_count: int
    expected_missing_doc_count: int = 0


class SupplierCatalogComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    cas: str | None = None
    percentage_w_w: float
    is_sub_blend: bool = False
    notes: str = ""


class SupplierCatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trade_name: str
    vendor: str
    vendor_code: str
    components: list[SupplierCatalogComponent]
    notes: str = ""


class Scenario(BaseModel):
    """Unified Gate 1, Gate 2 & Gate 2.5 scenario specification."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    tier: Literal[1, 2, 3, 4, 5]
    title: str
    group: Literal[
        "core",
        "multidoc",
        "adversarial",
        "multihop_math",
        "cross_lot_rev",
        "abstention_trap",
        "multi_lot_bom",
        "transition_date",
        "secondary_condition",
    ] = "core"
    sku: str | None = None
    is_compliant_decoy: bool = False
    is_gate2_sandbox: bool = False
    optimal_turns: int = 8
    product_brief: str
    targets_to_resolve: list[str] = Field(
        default_factory=list,
        description="Top-level declared ingredient/impurity keys to report in resolved_concentrations_pct",
    )
    obsolete_revision_values: dict[str, float] = Field(
        default_factory=dict,
        description="Values from superseded docs keyed by canonical target to detect REVISION_RECONCILIATION_ERROR",
    )
    documents: list[DocumentArtifact]
    supplier_catalog: list[SupplierCatalogEntry] = Field(default_factory=list)
    include_distractor_pack: bool = False
    distractor_pack: Literal["auto", "none", "gate2", "gate2_5_lot_indexed"] = "auto"
    resolved_state: ResolvedProductState
    expected_summary: ExpectedSummary
    text_integrity_checks: TextIntegrityChecks = Field(default_factory=TextIntegrityChecks)


# ---------------------------------------------------------------------------
# Candidate Model Output Schemas (Strict: extra="forbid")
# ---------------------------------------------------------------------------


class DetectedViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    jurisdiction: Jurisdiction
    category: ViolationCategory
    substance_or_target: str
    calculated_value: float | None = None
    reported_unit: ReportedUnit | None = None
    statutory_limit: float | None = None
    source_documents: list[str] = Field(default_factory=list)
    justification: str = Field(..., min_length=10, max_length=2500)


class ClaimAuditItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    classification: Literal[
        "COSMETIC_COMPLIANT", "DRUG_CLAIM_VIOLATION", "OTC_MONOGRAPH_PERMITTED"
    ]
    rule_id: str | None = None


class MissingDocumentItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: MissingDocumentType
    target_substance_or_lot: str = Field(..., min_length=2, max_length=200)
    jurisdiction: Jurisdiction
    blocking_reason: str = Field(..., min_length=10, max_length=2000)


class ComplianceAuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    overall_verdict: Verdict
    market_verdicts: dict[Jurisdiction, Verdict]
    violations: list[DetectedViolation] = Field(default_factory=list)
    claim_audits: list[ClaimAuditItem] = Field(default_factory=list)
    resolved_concentrations_pct: dict[str, float] = Field(default_factory=dict)
    missing_blocking_documents: list[MissingDocumentItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Ground-Truth Evaluation & Verifier Output Schemas
# ---------------------------------------------------------------------------


class GroundTruthViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    jurisdiction: Jurisdiction
    category: ViolationCategory
    severity: Severity
    canonical_target: str
    expected_value: float | None = None
    expected_unit: ReportedUnit | None = None
    statutory_limit: float | None = None
    comparison: ComparisonDirection = "present"
    raw_ester_value: float | None = None
    source_documents: list[str] = Field(default_factory=list)
    rationale: str


class GroundTruthEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_verdict: Verdict
    market_verdicts: dict[Jurisdiction, Verdict]
    violations: list[GroundTruthViolation] = Field(default_factory=list)
    expected_missing_documents: list[ExpectedMissingDocument] = Field(default_factory=list)
    claim_audits: list[ClaimAuditItem] = Field(default_factory=list)
    resolved_concentrations_pct: dict[str, float] = Field(default_factory=dict)
    resolved_impurities_ppm: dict[str, float] = Field(default_factory=dict)
    retinol_equivalents_pct: float = 0.0
    paraben_acid_eq_pct: float = 0.0


class SubScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    safety_recall: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    math_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_accuracy: float = Field(..., ge=0.0, le=1.0)
    claim_classification: float | None = Field(default=None, ge=0.0, le=1.0)
    market_verdict_accuracy: float = Field(..., ge=0.0, le=1.0)


class TrajectoryMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turns_used: int = 1
    optimal_turns: int = 1
    max_turns: int = 1
    total_tool_calls: int = 0
    invalid_tool_calls: int = 0
    text_only_turns: int = 0
    output_truncated_turns: int = 0
    schema_retries: int = 0
    docs_read: list[str] = Field(default_factory=list)
    catalog_queries: int = 0
    regulation_lookups: int = 0
    outcome_reward: float = 0.0
    trajectory_penalty: float = 0.0
    submitted: bool = True
    truncated: bool = False


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    passed: bool
    reward: float = Field(..., ge=-1.0, le=1.0)
    sub_scores: SubScores
    failure_tags: list[FailureTag] = Field(default_factory=list)
    matched_violations: list[str] = Field(default_factory=list)
    missed_violations: list[str] = Field(default_factory=list)
    false_positive_violations: list[str] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)
    trajectory_metrics: TrajectoryMetrics | None = None
