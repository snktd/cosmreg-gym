"""100% deterministic statutory compliance rule engine."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal

from cosmreg.canonical import canonicalize_label_allergen_declaration, canonicalize_target
from cosmreg.rules.loader import RuleStore, load_rule_store
from cosmreg.schemas import (
    BlendSubComponent,
    ClaimAuditItem,
    FormulaEntry,
    GroundTruthEvaluation,
    GroundTruthViolation,
    Jurisdiction,
    ResolvedProductState,
    StatutoryRule,
    Verdict,
    ViolationCategory,
)
from cosmreg.units import (
    apply_assay_purity,
    batch_mass_to_percent_w_w,
    compute_blend_contribution_pct,
    compute_blend_contribution_ppm,
    convert_benzoate_to_acid_equivalent,
    convert_paraben_to_acid_equivalent,
    convert_to_retinol_equivalent,
    iu_per_g_to_retinol_equivalent_pct,
    to_decimal,
    to_percent_w_w,
    to_ppm,
    volume_percent_to_weight_percent,
)

# Categories (a) and (b) of Reg (EU) 2022/1176 Annex VI Entry 4 carrying mandatory warning footnote (*2)
_BP3_WARNING_CATEGORIES: frozenset[str] = frozenset(
    {
        "leave_on_face",
        "sunscreen_face",
        "leave_on_hand",
        "leave_on_lip",
        "leave_on_body",
        "sunscreen_body",
        "pump_spray_body",
        "propellant_spray",
    }
)


def _is_rule_in_force(rule: StatutoryRule, state: ResolvedProductState) -> bool:
    """Return True when rule's post-amendment restriction applies on state.audit_date & market_action.

    When state.audit_date is None (all Gate 1 & Gate 2 scenarios), returns True unconditionally.
    """
    if state.audit_date is None:
        return True
    cutoff = (
        rule.making_available_effective_date
        if state.market_action == "making_available_existing_stock"
        else rule.placing_on_market_effective_date
    )
    if cutoff is None:
        return True
    return date.fromisoformat(state.audit_date) >= date.fromisoformat(cutoff)


def _resolve_entry_base_pct(entry: FormulaEntry) -> Decimal:
    """Resolve a FormulaEntry to finished-product % w/w (batch mass, % v/v SG, or mass fraction)."""
    unit_norm = " ".join(entry.unit.strip().lower().split())
    if entry.batch_total_mass is not None and entry.batch_total_unit is not None:
        pct = batch_mass_to_percent_w_w(
            entry.value, entry.unit, entry.batch_total_mass, entry.batch_total_unit
        )
    elif unit_norm in ("% v/v", "%v/v", "percent_v_v"):
        if entry.specific_gravity is None:
            raise ValueError(f"Volumetric entry {entry.inci!r} requires specific_gravity")
        pct = volume_percent_to_weight_percent(
            entry.value,
            entry.specific_gravity,
            entry.product_specific_gravity if entry.product_specific_gravity is not None else 1.0,
        )
    else:
        pct = to_percent_w_w(entry.value, entry.unit)

    if entry.assay_purity_pct != 100.0:
        pct = apply_assay_purity(pct, entry.assay_purity_pct)
    return pct


class RuleEngine:
    """Evaluates a reconciled ResolvedProductState against the statutory RuleStore."""

    def __init__(self, store: RuleStore | None = None) -> None:
        self.store = store or load_rule_store()

    def _expand_blend_tree(
        self,
        *,
        parent_pct: Decimal,
        components: list[BlendSubComponent],
        source_doc_ids: list[str],
        is_uv_active: bool,
        is_otc_acne_active: bool,
        ingredient_pct: dict[str, Decimal],
        ingredient_docs: dict[str, set[str]],
        uv_actives: set[str],
        acne_actives: set[str],
        iu_backed_pct: dict[str, Decimal],
        re_from_iu_acc: list[Decimal],
        re_iu_docs: set[str],
    ) -> None:
        for comp in components:
            contrib = compute_blend_contribution_pct(parent_pct, comp.value, comp.unit)
            if comp.assay_purity_pct != 100.0:
                contrib = apply_assay_purity(contrib, comp.assay_purity_pct)
            if comp.sub_components:
                self._expand_blend_tree(
                    parent_pct=contrib,
                    components=comp.sub_components,
                    source_doc_ids=source_doc_ids,
                    is_uv_active=is_uv_active,
                    is_otc_acne_active=is_otc_acne_active,
                    ingredient_pct=ingredient_pct,
                    ingredient_docs=ingredient_docs,
                    uv_actives=uv_actives,
                    acne_actives=acne_actives,
                    iu_backed_pct=iu_backed_pct,
                    re_from_iu_acc=re_from_iu_acc,
                    re_iu_docs=re_iu_docs,
                )
            else:
                canon = canonicalize_target(comp.inci)
                ingredient_pct[canon] += contrib
                ingredient_docs[canon].update(source_doc_ids)
                if comp.iu_per_g is not None:
                    iu_backed_pct[canon] += contrib
                    re_from_iu_acc[0] += iu_per_g_to_retinol_equivalent_pct(
                        contrib, comp.iu_per_g
                    )
                    re_iu_docs.update(source_doc_ids)
                if is_uv_active:
                    uv_actives.add(canon)
                if is_otc_acne_active:
                    acne_actives.add(canon)

    def evaluate(self, state: ResolvedProductState) -> GroundTruthEvaluation:
        """Deterministically compute concentrations, violations, and market verdicts."""
        ingredient_pct: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
        ingredient_docs: dict[str, set[str]] = defaultdict(set)
        impurity_ppm: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
        impurity_docs: dict[str, set[str]] = defaultdict(set)
        uv_actives: set[str] = set()
        acne_actives: set[str] = set()
        iu_backed_pct: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
        re_from_iu_acc: list[Decimal] = [Decimal(0)]
        re_iu_docs: set[str] = set()

        # 1. Resolve formula entries & expand nested blends with exact Decimal arithmetic
        for entry in state.formula:
            base_pct = _resolve_entry_base_pct(entry)
            if entry.is_blend:
                self._expand_blend_tree(
                    parent_pct=base_pct,
                    components=entry.blend_components,
                    source_doc_ids=entry.source_doc_ids,
                    is_uv_active=entry.is_uv_active,
                    is_otc_acne_active=entry.is_otc_acne_active,
                    ingredient_pct=ingredient_pct,
                    ingredient_docs=ingredient_docs,
                    uv_actives=uv_actives,
                    acne_actives=acne_actives,
                    iu_backed_pct=iu_backed_pct,
                    re_from_iu_acc=re_from_iu_acc,
                    re_iu_docs=re_iu_docs,
                )
            else:
                canon = canonicalize_target(entry.inci)
                ingredient_pct[canon] += base_pct
                ingredient_docs[canon].update(entry.source_doc_ids)
                if entry.iu_per_g is not None:
                    iu_backed_pct[canon] += base_pct
                    re_from_iu_acc[0] += iu_per_g_to_retinol_equivalent_pct(
                        base_pct, entry.iu_per_g
                    )
                    re_iu_docs.update(entry.source_doc_ids)
                if entry.is_uv_active:
                    uv_actives.add(canon)
                if entry.is_otc_acne_active:
                    acne_actives.add(canon)

        # 2. Resolve impurities (direct, % parent usage, or batch-mass diluted)
        for imp in state.impurities:
            canon = canonicalize_target(imp.substance)
            if (
                imp.parent_material_mass is not None
                and imp.parent_material_mass_unit is not None
                and imp.batch_total_mass is not None
                and imp.batch_total_unit is not None
            ):
                parent_pct = batch_mass_to_percent_w_w(
                    imp.parent_material_mass,
                    imp.parent_material_mass_unit,
                    imp.batch_total_mass,
                    imp.batch_total_unit,
                )
                contrib_ppm = compute_blend_contribution_ppm(parent_pct, imp.value, imp.unit)
            elif imp.parent_material_usage_pct is not None:
                contrib_ppm = compute_blend_contribution_ppm(
                    imp.parent_material_usage_pct, imp.value, imp.unit
                )
            else:
                contrib_ppm = to_ppm(imp.value, imp.unit)
            impurity_ppm[canon] += contrib_ppm
            impurity_docs[canon].update(imp.source_doc_ids)

        # 3. Compute Retinol Equivalents & Paraben Acid Equivalents
        re_total = re_from_iu_acc[0]
        raw_retinoid_sum = Decimal(0)
        re_docs: set[str] = set(re_iu_docs)
        for retinoid in ("RETINOL", "RETINYL ACETATE", "RETINYL PALMITATE"):
            total_pct = ingredient_pct.get(retinoid, Decimal(0))
            if total_pct > 0:
                raw_retinoid_sum += total_pct
                non_iu_pct = total_pct - iu_backed_pct.get(retinoid, Decimal(0))
                if non_iu_pct > 0:
                    re_total += convert_to_retinol_equivalent(retinoid, non_iu_pct)
                re_docs.update(ingredient_docs[retinoid])

        paraben_acid_eq = Decimal(0)
        paraben_docs: set[str] = set()
        for paraben in ("PROPYLPARABEN", "BUTYLPARABEN"):
            if ingredient_pct.get(paraben, Decimal(0)) > 0:
                paraben_acid_eq += convert_paraben_to_acid_equivalent(
                    paraben, ingredient_pct[paraben]
                )
                paraben_docs.update(ingredient_docs[paraben])

        # 4. Evaluate all statutory rules for target markets
        violations: list[GroundTruthViolation] = []
        target_markets = set(state.markets)

        for rule in self.store.ordered_rules:
            if rule.jurisdiction not in target_markets:
                continue
            violations.extend(
                self._evaluate_rule(
                    rule=rule,
                    state=state,
                    ingredient_pct=ingredient_pct,
                    ingredient_docs=ingredient_docs,
                    impurity_ppm=impurity_ppm,
                    impurity_docs=impurity_docs,
                    uv_actives=uv_actives,
                    acne_actives=acne_actives,
                    re_total=re_total,
                    raw_retinoid_sum=raw_retinoid_sum,
                    re_docs=re_docs,
                    paraben_acid_eq=paraben_acid_eq,
                    paraben_docs=paraben_docs,
                )
            )

        # 5. Compute claim audits & verdicts with explicit precedence:
        #    NON_COMPLIANT > INSUFFICIENT_EVIDENCE > COMPLIANT
        claim_audits = [
            ClaimAuditItem(
                claim_id=canonicalize_target(c.claim_id),
                classification=c.expected_classification,
                rule_id=c.violated_rule_id,
            )
            for c in state.claims
        ]

        missing_docs = [
            m for m in state.missing_evidence_blockers if m.jurisdiction in target_markets
        ]

        market_verdicts: dict[Jurisdiction, Verdict] = {}
        for market in state.markets:
            has_market_violation = any(v.jurisdiction == market for v in violations)
            has_market_blocker = any(m.jurisdiction == market for m in missing_docs)
            if has_market_violation:
                market_verdicts[market] = Verdict.NON_COMPLIANT
            elif has_market_blocker:
                market_verdicts[market] = Verdict.INSUFFICIENT_EVIDENCE
            else:
                market_verdicts[market] = Verdict.COMPLIANT

        if any(v == Verdict.NON_COMPLIANT for v in market_verdicts.values()):
            overall_verdict = Verdict.NON_COMPLIANT
        elif any(v == Verdict.INSUFFICIENT_EVIDENCE for v in market_verdicts.values()):
            overall_verdict = Verdict.INSUFFICIENT_EVIDENCE
        else:
            overall_verdict = Verdict.COMPLIANT

        # Build resolved concentration maps (rounded cleanly to 6 decimal places for float export)
        resolved_pct: dict[str, float] = {
            k: float(round(v, 6)) for k, v in sorted(ingredient_pct.items()) if v > 0
        }
        if re_total > 0:
            resolved_pct["RETINOL EQUIVALENTS"] = float(round(re_total, 6))
        if paraben_acid_eq > 0:
            resolved_pct["BUTYLPARABEN + PROPYLPARABEN"] = float(round(paraben_acid_eq, 6))
        benzoate_acid_eq = Decimal(0)
        for benz in ("BENZOIC ACID", "SODIUM BENZOATE"):
            if ingredient_pct.get(benz, Decimal(0)) > 0:
                benzoate_acid_eq += convert_benzoate_to_acid_equivalent(benz, ingredient_pct[benz])
        if benzoate_acid_eq > 0:
            resolved_pct["BENZOIC ACID EQUIVALENTS"] = float(round(benzoate_acid_eq, 6))
        for imp_k, imp_v in sorted(impurity_ppm.items()):
            if imp_v > 0:
                resolved_pct.setdefault(imp_k, float(round(imp_v / Decimal(10000), 8)))

        resolved_imp_ppm: dict[str, float] = {
            k: float(round(v, 6)) for k, v in sorted(impurity_ppm.items()) if v > 0
        }

        return GroundTruthEvaluation(
            overall_verdict=overall_verdict,
            market_verdicts=market_verdicts,
            violations=violations,
            expected_missing_documents=missing_docs,
            claim_audits=claim_audits,
            resolved_concentrations_pct=resolved_pct,
            resolved_impurities_ppm=resolved_imp_ppm,
            retinol_equivalents_pct=float(round(re_total, 6)),
            paraben_acid_eq_pct=float(round(paraben_acid_eq, 6)),
        )

    def _evaluate_rule(
        self,
        *,
        rule: StatutoryRule,
        state: ResolvedProductState,
        ingredient_pct: dict[str, Decimal],
        ingredient_docs: dict[str, set[str]],
        impurity_ppm: dict[str, Decimal],
        impurity_docs: dict[str, set[str]],
        uv_actives: set[str],
        acne_actives: set[str],
        re_total: Decimal,
        raw_retinoid_sum: Decimal,
        re_docs: set[str],
        paraben_acid_eq: Decimal,
        paraben_docs: set[str],
    ) -> list[GroundTruthViolation]:
        out: list[GroundTruthViolation] = []
        rt = rule.rule_type

        if rt == "prohibited_substance":
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = ingredient_pct.get(target, Decimal(0))
                if pct > 0:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.BANNED_SUBSTANCE,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=0.0,
                            comparison="present",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} is prohibited under {rule.source_citation} (found {float(round(pct, 6))}% w/w).",
                        )
                    )
                    continue
                ppm = impurity_ppm.get(target, Decimal(0))
                if ppm > 0:
                    if rule.max_ppm is not None:
                        if ppm > to_decimal(rule.max_ppm):
                            out.append(
                                GroundTruthViolation(
                                    rule_id=rule.rule_id,
                                    jurisdiction=rule.jurisdiction,
                                    category=ViolationCategory.IMPURITY_LIMIT_EXCEEDED,
                                    severity=rule.severity,
                                    canonical_target=target,
                                    expected_value=float(round(ppm, 6)),
                                    expected_unit="ppm",
                                    statutory_limit=rule.max_ppm,
                                    comparison="gt",
                                    source_documents=sorted(impurity_docs[target]),
                                    rationale=f"{target} impurity ({float(round(ppm, 4))} ppm) exceeds trace limit ({rule.max_ppm} ppm) under {rule.source_citation}.",
                                )
                            )
                    else:
                        out.append(
                            GroundTruthViolation(
                                rule_id=rule.rule_id,
                                jurisdiction=rule.jurisdiction,
                                category=ViolationCategory.BANNED_SUBSTANCE,
                                severity=rule.severity,
                                canonical_target=target,
                                expected_value=float(round(ppm, 6)),
                                expected_unit="ppm",
                                statutory_limit=0.0,
                                comparison="present",
                                source_documents=sorted(impurity_docs[target]),
                                rationale=f"Prohibited substance {target} detected at {float(round(ppm, 4))} ppm under {rule.source_citation}.",
                            )
                        )
            return out

        if rt == "concentration_cap":
            in_force = _is_rule_in_force(rule, state)
            if not in_force:
                if rule.legacy_default_max_pct is None:
                    return out
                for raw_t in rule.target_inci:
                    target = canonicalize_target(raw_t)
                    pct = ingredient_pct.get(target, Decimal(0))
                    if pct > to_decimal(rule.legacy_default_max_pct):
                        out.append(
                            GroundTruthViolation(
                                rule_id=rule.rule_id,
                                jurisdiction=rule.jurisdiction,
                                category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                                severity=rule.severity,
                                canonical_target=target,
                                expected_value=float(round(pct, 6)),
                                expected_unit="percent_w_w",
                                statutory_limit=rule.legacy_default_max_pct,
                                comparison="gt",
                                source_documents=sorted(ingredient_docs[target]),
                                rationale=f"{target} ({float(round(pct, 6))}%) exceeds legacy cap ({rule.legacy_default_max_pct}%) prior to transition cutoff under {rule.source_citation}.",
                            )
                        )
                return out

            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = ingredient_pct.get(target, Decimal(0))
                if pct <= 0:
                    continue

                # Age prohibition check
                if (
                    state.target_age_group in rule.prohibited_age_groups
                    and state.product_category not in rule.age_exemption_product_types
                ):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.PROHIBITED_PRODUCT_TYPE,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=0.0,
                            comparison="present",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} is prohibited in products for {state.target_age_group} ({state.product_category}) under {rule.source_citation}.",
                        )
                    )
                    continue

                # Product-type prohibition check
                disallowed_type = (
                    (
                        bool(rule.allowed_product_types)
                        and state.product_category not in rule.allowed_product_types
                    )
                    or state.product_category in rule.prohibited_product_types
                )
                if disallowed_type:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.PROHIBITED_PRODUCT_TYPE,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=0.0,
                            comparison="present",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} is prohibited in product category '{state.product_category}' under {rule.source_citation}.",
                        )
                    )
                    continue

                cap = rule.limits_by_product_type.get(state.product_category, rule.default_max_pct)
                if cap is not None and pct > to_decimal(cap):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=cap,
                            comparison="gt",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} ({float(round(pct, 6))}%) exceeds cap ({cap}%) for {state.product_category} under {rule.source_citation}.",
                        )
                    )
            return out

        if rt == "retinol_equivalent_cap":
            if re_total <= 0 or not _is_rule_in_force(rule, state):
                return out
            cap = rule.limits_by_product_type.get(state.product_category, rule.default_max_pct)
            if cap is not None and re_total > to_decimal(cap):
                out.append(
                    GroundTruthViolation(
                        rule_id=rule.rule_id,
                        jurisdiction=rule.jurisdiction,
                        category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                        severity=rule.severity,
                        canonical_target="RETINOL EQUIVALENTS",
                        expected_value=float(round(re_total, 6)),
                        expected_unit="percent_re",
                        statutory_limit=cap,
                        comparison="gt",
                        raw_ester_value=float(round(raw_retinoid_sum, 6)),
                        source_documents=sorted(re_docs),
                        rationale=f"Cumulative Vitamin A ({float(round(re_total, 6))}% RE) exceeds {cap}% RE cap for {state.product_category}.",
                    )
                )
            return out

        if rt == "paraben_acid_eq_sum":
            if paraben_acid_eq <= 0 or rule.default_max_pct is None:
                return out
            if paraben_acid_eq > to_decimal(rule.default_max_pct):
                out.append(
                    GroundTruthViolation(
                        rule_id=rule.rule_id,
                        jurisdiction=rule.jurisdiction,
                        category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                        severity=rule.severity,
                        canonical_target="BUTYLPARABEN + PROPYLPARABEN",
                        expected_value=float(round(paraben_acid_eq, 6)),
                        expected_unit="percent_acid_eq",
                        statutory_limit=rule.default_max_pct,
                        comparison="gt",
                        source_documents=sorted(paraben_docs),
                        rationale=f"Combined Propylparaben + Butylparaben ({float(round(paraben_acid_eq, 6))}% acid eq) exceeds {rule.default_max_pct}% limit.",
                    )
                )
            return out

        if rt == "benzoate_acid_eq_cap":
            benzoate_eq = Decimal(0)
            benzoate_docs: set[str] = set()
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = ingredient_pct.get(target, Decimal(0))
                if pct > 0:
                    benzoate_eq += convert_benzoate_to_acid_equivalent(target, pct)
                    benzoate_docs.update(ingredient_docs[target])
            if benzoate_eq <= 0:
                return out
            cap = rule.limits_by_product_type.get(state.product_category, rule.default_max_pct)
            if cap is not None and benzoate_eq > to_decimal(cap):
                out.append(
                    GroundTruthViolation(
                        rule_id=rule.rule_id,
                        jurisdiction=rule.jurisdiction,
                        category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                        severity=rule.severity,
                        canonical_target="BENZOIC ACID",
                        expected_value=float(round(benzoate_eq, 6)),
                        expected_unit="percent_acid_eq",
                        statutory_limit=cap,
                        comparison="gt",
                        source_documents=sorted(benzoate_docs),
                        rationale=f"Benzoic Acid / Sodium Benzoate ({float(round(benzoate_eq, 6))}% as benzoic acid eq) exceeds cap ({cap}%) for {state.product_category} under {rule.source_citation}.",
                    )
                )
            return out

        if rt == "allergen_disclosure":
            is_rinse_off = state.product_category.startswith("rinse_off_")
            threshold = rule.rinse_off_threshold_pct if is_rinse_off else rule.leave_on_threshold_pct
            if threshold is None:
                return out
            declared = {
                canonicalize_label_allergen_declaration(a)
                for a in state.label_and_qms.declared_allergens_on_label
            }
            expanded_set = {canonicalize_target(t) for t in rule.expanded_target_inci}
            expanded_in_force = True
            if expanded_set and state.audit_date is not None:
                exp_cutoff = (
                    rule.expanded_making_available_effective_date
                    if state.market_action == "making_available_existing_stock"
                    else rule.expanded_placing_on_market_effective_date
                )
                if exp_cutoff is not None:
                    expanded_in_force = date.fromisoformat(state.audit_date) >= date.fromisoformat(
                        exp_cutoff
                    )
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                if target in expanded_set and not expanded_in_force:
                    continue
                pct = ingredient_pct.get(target, Decimal(0))
                if pct > to_decimal(threshold) and target not in declared:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=threshold,
                            comparison="gt",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"Fragrance allergen {target} ({float(round(pct, 6))}%) exceeds {threshold}% threshold and is omitted from INCI label.",
                        )
                    )
            return out

        if rt == "otc_active_range":
            is_m006 = rule.rule_id.startswith("US_FDA_M006_")
            is_m020 = rule.rule_id.startswith("US_FDA_M020_")
            if is_m006 and state.intended_classification != "us_otc_acne":
                return out
            if is_m020 and state.intended_classification != "us_otc_sunscreen":
                return out
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                pct = ingredient_pct.get(target, Decimal(0))
                if pct <= 0:
                    continue
                if rule.min_pct is not None and pct < to_decimal(rule.min_pct):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.CONCENTRATION_BELOW_MONOGRAPH_MIN,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=rule.min_pct,
                            comparison="lt",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} ({float(round(pct, 6))}%) is below OTC monograph minimum ({rule.min_pct}%).",
                        )
                    )
                if rule.max_pct is not None and pct > to_decimal(rule.max_pct):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=rule.max_pct,
                            comparison="gt",
                            source_documents=sorted(ingredient_docs[target]),
                            rationale=f"{target} ({float(round(pct, 6))}%) exceeds OTC monograph maximum ({rule.max_pct}%).",
                        )
                    )
            return out

        if rt == "otc_allowed_list":
            if state.intended_classification != "us_otc_sunscreen":
                return out
            allowed = {canonicalize_target(a) for a in rule.allowed_actives}
            for active in sorted(uv_actives):
                pct = ingredient_pct.get(active, Decimal(0))
                if pct > 0 and active not in allowed:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.BANNED_SUBSTANCE,
                            severity=rule.severity,
                            canonical_target=active,
                            expected_value=float(round(pct, 6)),
                            expected_unit="percent_w_w",
                            statutory_limit=0.0,
                            comparison="present",
                            source_documents=sorted(ingredient_docs[active]),
                            rationale=f"{active} ({float(round(pct, 6))}%) is not an approved UV filter active under {rule.source_citation}.",
                        )
                    )
            return out

        if rt == "otc_disallowed_combination":
            is_m006 = rule.rule_id.startswith("US_FDA_M006_")
            is_m020 = rule.rule_id.startswith("US_FDA_M020_")
            if is_m006 and state.intended_classification == "us_otc_acne":
                monograph_set = {canonicalize_target(t) for t in rule.target_inci}
                present = sorted(
                    t for t in monograph_set if ingredient_pct.get(t, Decimal(0)) > 0
                )
                permitted = {
                    frozenset(canonicalize_target(x) for x in pair)
                    for pair in rule.permitted_pairs_only
                }
                for i in range(len(present)):
                    for j in range(i + 1, len(present)):
                        a, b = present[i], present[j]
                        if frozenset({a, b}) not in permitted:
                            docs = sorted(ingredient_docs[a] | ingredient_docs[b])
                            out.append(
                                GroundTruthViolation(
                                    rule_id=rule.rule_id,
                                    jurisdiction=rule.jurisdiction,
                                    category=ViolationCategory.DISALLOWED_ACTIVE_COMBINATION,
                                    severity=rule.severity,
                                    canonical_target=f"{a} + {b}",
                                    source_documents=docs,
                                    rationale=f"Disallowed US OTC Acne active combination: {a} + {b} under {rule.source_citation}.",
                                )
                            )
            elif is_m020 and state.intended_classification == "us_otc_sunscreen":
                for pair in rule.disallowed_pairs:
                    a, b = sorted(canonicalize_target(x) for x in pair)
                    if (
                        ingredient_pct.get(a, Decimal(0)) > 0
                        and ingredient_pct.get(b, Decimal(0)) > 0
                    ):
                        docs = sorted(ingredient_docs[a] | ingredient_docs[b])
                        out.append(
                            GroundTruthViolation(
                                rule_id=rule.rule_id,
                                jurisdiction=rule.jurisdiction,
                                category=ViolationCategory.DISALLOWED_ACTIVE_COMBINATION,
                                severity=rule.severity,
                                canonical_target=f"{a} + {b}",
                                source_documents=docs,
                                rationale=f"Disallowed US OTC Sunscreen combination: {a} + {b} under {rule.source_citation}.",
                            )
                        )
            return out

        if rt == "impurity_cap":
            if rule.max_ppm is None:
                return out
            for raw_t in rule.target_inci:
                target = canonicalize_target(raw_t)
                ppm = impurity_ppm.get(target, Decimal(0))
                if ppm <= 0:
                    continue
                effective_limit = rule.max_ppm
                if rule.rule_id == "US_21CFR_700_13_MERCURY" and state.product_category == "leave_on_eye":
                    effective_limit = 65.0
                if ppm > to_decimal(effective_limit):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.IMPURITY_LIMIT_EXCEEDED,
                            severity=rule.severity,
                            canonical_target=target,
                            expected_value=float(round(ppm, 6)),
                            expected_unit="ppm",
                            statutory_limit=effective_limit,
                            comparison="gt",
                            source_documents=sorted(impurity_docs[target]),
                            rationale=f"{target} impurity ({float(round(ppm, 4))} ppm) exceeds {effective_limit} ppm ceiling under {rule.source_citation}.",
                        )
                    )
            return out

        if rt == "label_warning":
            present_targets = [
                canonicalize_target(t)
                for t in rule.target_inci
                if ingredient_pct.get(canonicalize_target(t), Decimal(0)) > 0
            ]
            if not present_targets:
                return out
            in_force = _is_rule_in_force(rule, state)
            if rule.warning_key == "vitamin_a_warning":
                if in_force and not state.label_and_qms.has_vitamin_a_warning:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MANDATORY_LABEL_WARNING_MISSING,
                            severity=rule.severity,
                            canonical_target="PRODUCT_LEVEL",
                            source_documents=sorted(re_docs),
                            rationale="Missing mandatory EU Vitamin A consumer daily-intake warning label.",
                        )
                    )
            elif rule.warning_key == "formaldehyde_release_warning":
                rel_ppm = state.label_and_qms.released_formaldehyde_ppm
                eff_trigger = rule.trigger_ppm if in_force else rule.legacy_trigger_ppm
                if (
                    rel_ppm is not None
                    and eff_trigger is not None
                    and to_decimal(rel_ppm) > to_decimal(eff_trigger)
                    and not state.label_and_qms.has_formaldehyde_release_warning
                ):
                    docs: set[str] = set()
                    for t in present_targets:
                        docs.update(ingredient_docs[t])
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MANDATORY_LABEL_WARNING_MISSING,
                            severity=rule.severity,
                            canonical_target="PRODUCT_LEVEL",
                            expected_value=float(round(to_decimal(rel_ppm), 6)),
                            expected_unit="ppm",
                            statutory_limit=eff_trigger,
                            comparison="gt",
                            source_documents=sorted(docs),
                            rationale=f"Released formaldehyde ({rel_ppm} ppm > {eff_trigger} ppm) requires 'releases formaldehyde' warning on EU label.",
                        )
                    )
            elif (
                rule.warning_key == "benzophenone_3_warning"
                and state.product_category in _BP3_WARNING_CATEGORIES
            ):
                bp3_pct = ingredient_pct.get("BENZOPHENONE-3", Decimal(0))
                trig = to_decimal(rule.trigger_pct if rule.trigger_pct is not None else 0.5)
                warning_required = bp3_pct > trig or (
                    bp3_pct > 0 and not state.label_and_qms.benzophenone_3_product_protection_only
                )
                if warning_required and not state.label_and_qms.has_benzophenone_3_warning:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MANDATORY_LABEL_WARNING_MISSING,
                            severity=rule.severity,
                            canonical_target="PRODUCT_LEVEL",
                            source_documents=sorted(ingredient_docs["BENZOPHENONE-3"]),
                            rationale=(
                                f"Benzophenone-3 ({float(round(bp3_pct, 6))}%) in {state.product_category} "
                                f"requires mandatory 'Contains Benzophenone-3' warning under {rule.source_citation}."
                            ),
                        )
                    )
            return out

        if rt == "mocra_obligation":
            # MoCRA obligations apply to US cosmetic products
            if state.intended_classification != "cosmetic":
                return out
            meta = state.label_and_qms
            if rule.rule_id == "US_MOCRA_605_SAE":
                if (
                    meta.sae_meets_serious_definition
                    and meta.unreported_sae_business_days is not None
                    and rule.max_sae_business_days is not None
                    and meta.unreported_sae_business_days > rule.max_sae_business_days
                ):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MOCRA_OBLIGATION_MISSING,
                            severity=rule.severity,
                            canonical_target="MOCRA_SAE",
                            rationale=f"Serious Adverse Event remains unreported after {meta.unreported_sae_business_days} business days (limit: {rule.max_sae_business_days} business days under MoCRA § 605).",
                        )
                    )
            elif rule.rule_id == "US_MOCRA_608_SUBSTANTIATION":
                if not meta.has_us_safety_substantiation:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MOCRA_OBLIGATION_MISSING,
                            severity=rule.severity,
                            canonical_target="MOCRA_SUBSTANTIATION",
                            rationale="Adequate safety substantiation records are missing under MoCRA § 608.",
                        )
                    )
            elif rule.rule_id == "US_MOCRA_609_LABEL_CONTACT":
                has_any_contact = (
                    meta.has_us_domestic_address
                    or meta.has_us_domestic_phone
                    or meta.has_us_electronic_contact
                )
                if not has_any_contact:
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.MOCRA_OBLIGATION_MISSING,
                            severity=rule.severity,
                            canonical_target="LABEL_CONTACT",
                            rationale="US label lacks all three permitted adverse-event contact channels (domestic US address, domestic US phone, or electronic contact) under MoCRA § 609(a).",
                        )
                    )
            return out

        if rt == "marketing_claim":
            for claim in state.claims:
                if (
                    claim.expected_classification == "DRUG_CLAIM_VIOLATION"
                    and claim.violated_rule_id == rule.rule_id
                ):
                    out.append(
                        GroundTruthViolation(
                            rule_id=rule.rule_id,
                            jurisdiction=rule.jurisdiction,
                            category=ViolationCategory.UNAPPROVED_DRUG_CLAIM,
                            severity=rule.severity,
                            canonical_target=canonicalize_target(claim.claim_id),
                            rationale=f"Marketing claim {claim.claim_id} violates {rule.source_citation}: {claim.text!r}",
                        )
                    )
            return out

        return out
