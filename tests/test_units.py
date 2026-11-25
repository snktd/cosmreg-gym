"""Unit tests for canonical target normalization, Decimal unit conversion, and strict schemas."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from cosmreg.canonical import FIXED_TARGET_KEYS, canonicalize_target
from cosmreg.schemas import (
    ComplianceAuditOutput,
    DetectedViolation,
    Jurisdiction,
    Verdict,
    ViolationCategory,
)
from cosmreg.units import (
    compute_blend_contribution_pct,
    compute_blend_contribution_ppm,
    convert_benzoate_to_acid_equivalent,
    convert_between_canonical_units,
    convert_paraben_to_acid_equivalent,
    convert_to_retinol_equivalent,
    is_power_of_ten_unit_error,
    to_percent_w_w,
    to_ppm,
    values_within_tolerance,
)


def test_canonicalize_aliases_and_cas_stripping() -> None:
    assert canonicalize_target("Salicylic Acid (CAS 69-72-7)") == "SALICYLIC ACID"
    assert canonicalize_target("1,4-Benzenediol (CAS: 123-31-9)") == "HYDROQUINONE"
    assert canonicalize_target("CAS 2682-20-4") == "METHYLISOTHIAZOLINONE"
    assert canonicalize_target("CAS 51229-78-8") == "QUATERNIUM-15"
    assert canonicalize_target("CAS 4080-31-3") == "QUATERNIUM-15"
    assert canonicalize_target("CAS 532-32-1") == "SODIUM BENZOATE"
    assert canonicalize_target("Avobenzone") == "BUTYL METHOXYDIBENZOYLMETHANE"
    assert canonicalize_target("Octinoxate") == "ETHYLHEXYL METHOXYCINNAMATE"
    assert canonicalize_target("Lilial") == "BUTYLPHENYL METHYLPROPIONAL"
    assert canonicalize_target("Uvinul T 150") == "ETHYLHEXYL TRIAZONE"
    assert canonicalize_target("Clobetasol-17-propionate") == "CLOBETASOL PROPIONATE"


def test_canonicalize_combo_pairs_sorted() -> None:
    assert (
        canonicalize_target("Avobenzone + Titanium Dioxide")
        == "BUTYL METHOXYDIBENZOYLMETHANE + TITANIUM DIOXIDE"
    )
    assert (
        canonicalize_target("TiO2 & BMDBM")
        == "BUTYL METHOXYDIBENZOYLMETHANE + TITANIUM DIOXIDE"
    )
    assert (
        canonicalize_target("Salicylic Acid + Benzoyl Peroxide")
        == "BENZOYL PEROXIDE + SALICYLIC ACID"
    )
    assert (
        canonicalize_target("BPO / BHA")
        == "BENZOYL PEROXIDE + SALICYLIC ACID"
    )


def test_canonicalize_fixed_keys_and_claims() -> None:
    for key in FIXED_TARGET_KEYS:
        assert canonicalize_target(key) == key
    assert canonicalize_target("Serious Adverse Event") == "MOCRA_SAE"
    assert canonicalize_target("Safety Substantiation") == "MOCRA_SUBSTANTIATION"
    assert canonicalize_target("domestic contact") == "LABEL_CONTACT"
    assert canonicalize_target("claim_02") == "CLAIM-2"
    assert canonicalize_target("CLAIM-1") == "CLAIM-1"


def test_decimal_unit_conversions() -> None:
    assert to_percent_w_w(12000, "mg/kg") == Decimal("1.2")
    assert to_percent_w_w(11.5, "mg/g") == Decimal("1.15")
    assert to_percent_w_w(3500, "ppm") == Decimal("0.35")
    assert to_percent_w_w(15, "ppm") == Decimal("0.0015")
    assert to_percent_w_w(1000, "ppb") == Decimal("0.0001")
    assert to_percent_w_w(50, "g/kg") == Decimal("5.0")
    assert to_percent_w_w(250, "mg/100g") == Decimal("0.25")
    assert to_ppm(0.001, "% w/w") == Decimal(10)
    assert to_ppm(4.8, "mg/kg") == Decimal("4.8")

    with pytest.raises(ValueError, match="Unsupported concentration unit"):
        to_percent_w_w(1.0, "molar")


def test_blend_dilution_and_chemical_equivalents() -> None:
    # 0.75% of 90% phenoxyethanol + 4.0% of 8.5% + 2.0% of 5000 ppm
    c1 = compute_blend_contribution_pct(0.75, 90.0, "% w/w")
    c2 = compute_blend_contribution_pct(4.0, 8.5, "% w/w")
    c3 = compute_blend_contribution_pct(2.0, 5000, "ppm")
    assert c1 + c2 + c3 == Decimal("1.025")

    # 25% Bentonite @ 4.8 mg/kg Hg + 15% Kaolin @ 0.2 ppm Hg = 1.23 ppm
    hg = compute_blend_contribution_ppm(25, 4.8, "mg/kg") + compute_blend_contribution_ppm(
        15, 0.2, "ppm"
    )
    assert hg == Decimal("1.23")

    # Retinol equivalents (EU Reg 2024/996)
    re_palmitate = convert_to_retinol_equivalent("Retinyl Palmitate", Decimal("0.15"))
    assert re_palmitate == Decimal("0.081870")
    re_multi = convert_to_retinol_equivalent("Retinol", Decimal("0.20")) + (
        convert_to_retinol_equivalent("Retinyl Acetate", Decimal("0.18"))
    )
    assert re_multi == Decimal("0.356960")

    # Paraben acid equivalents (EU Annex V/12a)
    paraben_eq = convert_paraben_to_acid_equivalent("Propylparaben", Decimal("0.12")) + (
        convert_paraben_to_acid_equivalent("Butylparaben", Decimal("0.10"))
    )
    assert paraben_eq == Decimal("0.163090")

    # Sodium Benzoate acid equivalent (EU Annex V/1: factor 0.8475)
    assert convert_benzoate_to_acid_equivalent("Sodium Benzoate", Decimal("0.60")) == Decimal(
        "0.508500"
    )
    assert convert_benzoate_to_acid_equivalent("Benzoic Acid", Decimal("0.40")) == Decimal(
        "0.400000"
    )


def test_canonical_unit_conversion_and_tolerance() -> None:
    assert convert_between_canonical_units(0.0015, "percent_w_w", "ppm") == Decimal("15.0000")
    assert convert_between_canonical_units(15, "ppm", "percent_w_w") == Decimal("0.0015")
    assert convert_between_canonical_units(0.15, "percent_w_w", "percent_re") is None
    assert convert_between_canonical_units(0.16, "percent_acid_eq", "percent_acid_eq") == Decimal("0.16")

    assert values_within_tolerance(1.02, 1.025, "percent_w_w")
    assert not values_within_tolerance(102.5, 1.025, "percent_w_w")
    assert is_power_of_ten_unit_error(102.5, 1.025)
    assert is_power_of_ten_unit_error(0.0012, 1.2)
    assert not is_power_of_ten_unit_error(1.5, 1.025)


def test_strict_schema_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ComplianceAuditOutput.model_validate(
            {
                "scenario_id": "T1-01",
                "overall_verdict": "COMPLIANT",
                "market_verdicts": {"EU": "COMPLIANT"},
                "hallucinated_extra_field": True,
            }
        )

    v = DetectedViolation(
        rule_id="EU_ANNEX_V_12A",
        jurisdiction=Jurisdiction.EU,
        category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
        substance_or_target="BUTYLPARABEN + PROPYLPARABEN",
        calculated_value=0.1631,
        reported_unit="percent_acid_eq",
        statutory_limit=0.14,
        source_documents=["DOC-1"],
        justification="Combined propylparaben and butylparaben exceed 0.14% acid equivalent.",
    )
    assert v.reported_unit == "percent_acid_eq"
    out = ComplianceAuditOutput(
        scenario_id="T2-08",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[v],
    )
    assert out.overall_verdict == Verdict.NON_COMPLIANT
