"""Exact Decimal-backed unit normalization, blend dilution, and chemical equivalent math."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from cosmreg.canonical import canonicalize_target

CanonicalUnit = Literal["percent_w_w", "ppm", "percent_re", "percent_acid_eq"]

# Exact Decimal factors for converting input unit -> % w/w
_UNIT_TO_PERCENT_WW: dict[str, Decimal] = {
    "%": Decimal(1),
    "% w/w": Decimal(1),
    "%w/w": Decimal(1),
    "percent": Decimal(1),
    "percent_w_w": Decimal(1),
    "pct": Decimal(1),
    "g/100g": Decimal(1),
    "g/100 g": Decimal(1),
    "ppm": Decimal("0.0001"),
    "mg/kg": Decimal("0.0001"),
    "ug/g": Decimal("0.0001"),
    "µg/g": Decimal("0.0001"),
    "ppb": Decimal("0.0000001"),
    "ug/kg": Decimal("0.0000001"),
    "µg/kg": Decimal("0.0000001"),
    "mg/g": Decimal("0.1"),
    "g/kg": Decimal("0.1"),
    "mg/100g": Decimal("0.001"),
    "mg/100 g": Decimal("0.001"),
}

# Molecular-weight conversion factors to Retinol Equivalents (RE) per Regulation (EU) 2024/996
# MW(Retinol) = 286.45, MW(Retinyl Acetate) = 328.49, MW(Retinyl Palmitate) = 524.86
RETINOL_EQUIVALENT_FACTORS: dict[str, Decimal] = {
    "RETINOL": Decimal("1.0000"),
    "RETINYL ACETATE": Decimal("0.8720"),
    "RETINYL PALMITATE": Decimal("0.5458"),
}

# Molecular-weight conversion factors to 4-hydroxybenzoic acid equivalent (EU Annex V/12 & 12a)
# MW(4-HBA) = 138.12; Methyl=152.15, Ethyl=166.17, Propyl=180.20, Butyl=194.23
PARABEN_ACID_EQUIVALENT_FACTORS: dict[str, Decimal] = {
    "METHYLPARABEN": Decimal("0.9078"),
    "ETHYLPARABEN": Decimal("0.8312"),
    "PROPYLPARABEN": Decimal("0.7665"),
    "BUTYLPARABEN": Decimal("0.7111"),
}

# Molecular-weight conversion factors to benzoic acid equivalent (EU Annex V/1)
# MW(Benzoic Acid) = 122.12, MW(Sodium Benzoate) = 144.11 -> 122.12 / 144.11 = 0.8475
BENZOATE_ACID_EQUIVALENT_FACTORS: dict[str, Decimal] = {
    "BENZOIC ACID": Decimal("1.0000"),
    "SODIUM BENZOATE": Decimal("0.8475"),
}

POWER_OF_TEN_RATIOS: tuple[Decimal, ...] = (
    Decimal("0.0001"),
    Decimal("0.001"),
    Decimal("0.01"),
    Decimal("0.1"),
    Decimal(10),
    Decimal(100),
    Decimal(1000),
    Decimal(10000),
)


def to_decimal(value: Decimal | float | str) -> Decimal:
    """Convert numeric input cleanly to Decimal via string representation."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def normalize_unit_name(unit: str) -> str:
    """Normalize a raw unit label for lookup."""
    return " ".join(unit.strip().lower().split())


def to_percent_w_w(value: Decimal | float | str, unit: str) -> Decimal:
    """Convert a concentration value from any supported mass-fraction unit to % w/w."""
    norm = normalize_unit_name(unit)
    if norm not in _UNIT_TO_PERCENT_WW:
        raise ValueError(f"Unsupported concentration unit: {unit!r}")
    return to_decimal(value) * _UNIT_TO_PERCENT_WW[norm]


def to_ppm(value: Decimal | float | str, unit: str) -> Decimal:
    """Convert a concentration value from any supported mass-fraction unit to ppm (mg/kg)."""
    return to_percent_w_w(value, unit) * Decimal(10000)


def convert_between_canonical_units(
    value: Decimal | float | str,
    from_unit: CanonicalUnit,
    to_unit: CanonicalUnit,
) -> Decimal | None:
    """Convert between compatible canonical reporting units; returns None if incompatible."""
    d_val = to_decimal(value)
    if from_unit == to_unit:
        return d_val
    if from_unit == "percent_w_w" and to_unit == "ppm":
        return d_val * Decimal(10000)
    if from_unit == "ppm" and to_unit == "percent_w_w":
        return d_val / Decimal(10000)
    # percent_re and percent_acid_eq are distinct chemical-equivalent scales and do not convert
    # directly from raw percent_w_w or ppm without ester identity.
    return None


def compute_blend_contribution_pct(
    blend_usage_pct: Decimal | float | str,
    component_value: Decimal | float | str,
    component_unit: str,
) -> Decimal:
    """Compute finished-product % w/w contribution of a component inside a raw-material blend.

    Example: A blend added at 4.0% w/w containing 8.5% w/w Phenoxyethanol contributes
    ``(4.0 / 100) * 8.5 = 0.34% w/w``.
    """
    blend_fraction = to_decimal(blend_usage_pct) / Decimal(100)
    component_pct = to_percent_w_w(component_value, component_unit)
    return blend_fraction * component_pct


def compute_blend_contribution_ppm(
    blend_usage_pct: Decimal | float | str,
    component_value: Decimal | float | str,
    component_unit: str,
) -> Decimal:
    """Compute finished-product ppm contribution of an impurity/component inside a raw material.

    Example: 25% Bentonite clay carrying 4.8 mg/kg (ppm) Hg contributes
    ``(25 / 100) * 4.8 = 1.2 ppm`` in the finished product.
    """
    blend_fraction = to_decimal(blend_usage_pct) / Decimal(100)
    component_ppm = to_ppm(component_value, component_unit)
    return blend_fraction * component_ppm


# Standard Vitamin A international unit potency: 1 IU = 0.3 µg Retinol Equivalents (RE)
RETINOL_UG_PER_IU: Decimal = Decimal("0.3")


def convert_to_retinol_equivalent(
    inci_name: str,
    pct_w_w: Decimal | float | str,
) -> Decimal:
    """Convert Retinol, Retinyl Acetate, or Retinyl Palmitate % w/w to % Retinol Equivalents."""
    canonical = canonicalize_target(inci_name)
    if canonical not in RETINOL_EQUIVALENT_FACTORS:
        raise ValueError(f"Ingredient {inci_name!r} is not a regulated Vitamin A ester/retinol")
    return to_decimal(pct_w_w) * RETINOL_EQUIVALENT_FACTORS[canonical]


def iu_per_g_to_retinol_equivalent_pct(
    bom_pct_w_w: Decimal | float | str,
    iu_per_g: Decimal | float | str,
) -> Decimal:
    """Compute finished-product % w/w Retinol Equivalents (RE) from an IU/g oil concentrate.

    Uses the exact international equivalence ``1 IU = 0.3 µg RE`` (so ``1,000,000 IU/g`` =
    ``30.0% w/w RE`` and ``1,700,000 IU/g`` = ``51.0% w/w RE`` in the concentrate).
    """
    bom_d = to_decimal(bom_pct_w_w)
    iu_d = to_decimal(iu_per_g)
    if iu_d <= 0:
        raise ValueError(f"iu_per_g must be positive, got {iu_per_g!r}")
    re_mass_fraction = iu_d * RETINOL_UG_PER_IU * Decimal("0.000001")
    return bom_d * re_mass_fraction


def convert_paraben_to_acid_equivalent(
    inci_name: str,
    pct_w_w: Decimal | float | str,
) -> Decimal:
    """Convert paraben ester % w/w to 4-hydroxybenzoic acid equivalent % w/w."""
    canonical = canonicalize_target(inci_name)
    if canonical not in PARABEN_ACID_EQUIVALENT_FACTORS:
        raise ValueError(f"Ingredient {inci_name!r} is not a supported paraben ester")
    return to_decimal(pct_w_w) * PARABEN_ACID_EQUIVALENT_FACTORS[canonical]


def convert_benzoate_to_acid_equivalent(
    inci_name: str,
    pct_w_w: Decimal | float | str,
) -> Decimal:
    """Convert Benzoic Acid or Sodium Benzoate % w/w to Benzoic Acid equivalent % w/w."""
    canonical = canonicalize_target(inci_name)
    if canonical not in BENZOATE_ACID_EQUIVALENT_FACTORS:
        raise ValueError(f"Ingredient {inci_name!r} is not a supported benzoate preservative")
    return to_decimal(pct_w_w) * BENZOATE_ACID_EQUIVALENT_FACTORS[canonical]


_MASS_UNIT_TO_GRAMS: dict[str, Decimal] = {
    "kg": Decimal(1000),
    "g": Decimal(1),
    "mg": Decimal("0.001"),
    "ug": Decimal("0.000001"),
    "µg": Decimal("0.000001"),
}


def mass_to_grams(value: Decimal | float | str, unit: str) -> Decimal:
    """Convert a batch/ingredient mass (kg, g, mg, ug) to exact grams."""
    norm = normalize_unit_name(unit)
    if norm not in _MASS_UNIT_TO_GRAMS:
        raise ValueError(f"Unsupported mass unit: {unit!r}")
    return to_decimal(value) * _MASS_UNIT_TO_GRAMS[norm]


def batch_mass_to_percent_w_w(
    component_mass: Decimal | float | str,
    component_unit: str,
    total_batch_mass: Decimal | float | str,
    total_batch_unit: str,
) -> Decimal:
    """Convert raw material batch mass (e.g. 2.4 kg in 400 kg batch) to % w/w."""
    comp_g = mass_to_grams(component_mass, component_unit)
    batch_g = mass_to_grams(total_batch_mass, total_batch_unit)
    if batch_g <= 0:
        raise ValueError("total_batch_mass must be positive")
    return (comp_g / batch_g) * Decimal(100)


def volume_percent_to_weight_percent(
    volume_pct: Decimal | float | str,
    ingredient_specific_gravity: Decimal | float | str,
    product_specific_gravity: Decimal | float | str = Decimal("1.0"),
) -> Decimal:
    """Convert % v/v concentration to % w/w using ingredient and finished-bulk specific gravities."""
    vol_d = to_decimal(volume_pct)
    ing_sg = to_decimal(ingredient_specific_gravity)
    prod_sg = to_decimal(product_specific_gravity)
    if ing_sg <= 0 or prod_sg <= 0:
        raise ValueError("Specific gravities must be positive")
    return vol_d * (ing_sg / prod_sg)


def apply_assay_purity(
    nominal_pct_w_w: Decimal | float | str,
    assay_purity_pct: Decimal | float | str,
) -> Decimal:
    """Adjust nominal % w/w by supplier COA assay purity percentage (e.g. 95.0%)."""
    return to_decimal(nominal_pct_w_w) * (to_decimal(assay_purity_pct) / Decimal(100))


def values_within_tolerance(
    predicted: Decimal | float | str,
    expected: Decimal | float | str,
    unit: CanonicalUnit,
    rel_tol: Decimal = Decimal("0.02"),
) -> bool:
    """Check whether predicted numeric value matches expected within unit-appropriate tolerance."""
    pred_d = to_decimal(predicted)
    exp_d = to_decimal(expected)
    abs_tol = Decimal("0.05") if unit == "ppm" else Decimal("0.00001")
    allowed = max(abs_tol, rel_tol * abs(exp_d))
    return abs(pred_d - exp_d) <= allowed


def is_power_of_ten_unit_error(
    predicted: Decimal | float | str,
    expected: Decimal | float | str,
    rel_tol: Decimal = Decimal("0.03"),
) -> bool:
    """Return True if ``predicted / expected`` is within 3% of a power-of-10 unit-swap factor."""
    pred_d = to_decimal(predicted)
    exp_d = to_decimal(expected)
    if exp_d == 0 or pred_d <= 0:
        return False
    ratio = pred_d / exp_d
    for factor in POWER_OF_TEN_RATIOS:
        if abs(ratio - factor) <= rel_tol * factor:
            return True
    return False
