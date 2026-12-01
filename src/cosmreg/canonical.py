"""Deterministic target canonicalization for INCI names, aliases, combos, and fixed keys."""

from __future__ import annotations

import re
from collections.abc import Mapping

FIXED_TARGET_KEYS: frozenset[str] = frozenset(
    {
        "MOCRA_SAE",
        "MOCRA_SUBSTANTIATION",
        "LABEL_CONTACT",
        "PRODUCT_LEVEL",
    }
)

_CAS_PAREN_RE = re.compile(r"\(\s*CAS\s*(?:NO\.?|#|:)?\s*[0-9\-]+\s*\)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_COMBO_SPLIT_RE = re.compile(r"\s*(?:\+|&|\band\b|\/)\s*", re.IGNORECASE)
_CLAIM_ID_RE = re.compile(r"^CLAIM[\-_ ]?(\d+)$", re.IGNORECASE)

# Canonical INCI / chemical / OTC / fixed-key alias map (keys MUST be uppercase & single-spaced).
DEFAULT_TARGET_ALIASES: dict[str, str] = {
    # Fixed non-ingredient target keys
    "MOCRA_SAE": "MOCRA_SAE",
    "MOCRA SAE": "MOCRA_SAE",
    "SERIOUS ADVERSE EVENT": "MOCRA_SAE",
    "SAE REPORTING": "MOCRA_SAE",
    "SAE": "MOCRA_SAE",
    "MOCRA_SUBSTANTIATION": "MOCRA_SUBSTANTIATION",
    "MOCRA SUBSTANTIATION": "MOCRA_SUBSTANTIATION",
    "SAFETY SUBSTANTIATION": "MOCRA_SUBSTANTIATION",
    "LABEL_CONTACT": "LABEL_CONTACT",
    "LABEL CONTACT": "LABEL_CONTACT",
    "MOCRA LABEL CONTACT": "LABEL_CONTACT",
    "ADVERSE EVENT CONTACT": "LABEL_CONTACT",
    "DOMESTIC CONTACT": "LABEL_CONTACT",
    "PRODUCT_LEVEL": "PRODUCT_LEVEL",
    "PRODUCT LEVEL": "PRODUCT_LEVEL",
    "PRODUCT LABEL": "PRODUCT_LEVEL",
    "LABEL WARNING": "PRODUCT_LEVEL",
    "VITAMIN A LABEL": "PRODUCT_LEVEL",
    "FORMALDEHYDE WARNING": "PRODUCT_LEVEL",
    # EU Annex II prohibited & dermatology actives
    "1,4-BENZENEDIOL": "HYDROQUINONE",
    "1,4 BENZENEDIOL": "HYDROQUINONE",
    "BENZENE-1,4-DIOL": "HYDROQUINONE",
    "P-DIHYDROXYBENZENE": "HYDROQUINONE",
    "HYDROQUINONE": "HYDROQUINONE",
    "RETINOIC ACID": "TRETINOIN",
    "ALL-TRANS-RETINOIC ACID": "TRETINOIN",
    "ATRA": "TRETINOIN",
    "TRETINOIN": "TRETINOIN",
    "BPO": "BENZOYL PEROXIDE",
    "DIBENZOYL PEROXIDE": "BENZOYL PEROXIDE",
    "BENZOYL PEROXIDE": "BENZOYL PEROXIDE",
    "CLOBETASOL-17-PROPIONATE": "CLOBETASOL PROPIONATE",
    "CLOBETASOL 17-PROPIONATE": "CLOBETASOL PROPIONATE",
    "CLOBETASOL PROPIONATE": "CLOBETASOL PROPIONATE",
    "GLUCOCORTICOIDS": "CLOBETASOL PROPIONATE",
    "HG": "MERCURY",
    "MERCURY": "MERCURY",
    "MERCURY COMPOUNDS": "MERCURY",
    "PB": "LEAD",
    "LEAD": "LEAD",
    "LILIAL": "BUTYLPHENYL METHYLPROPIONAL",
    "BMHCA": "BUTYLPHENYL METHYLPROPIONAL",
    "P-BMHCA": "BUTYLPHENYL METHYLPROPIONAL",
    "2-(4-TERT-BUTYLBENZYL)PROPIONALDEHYDE": "BUTYLPHENYL METHYLPROPIONAL",
    "BUTYLPHENYL METHYLPROPIONAL": "BUTYLPHENYL METHYLPROPIONAL",
    "QUATERNIUM-15": "QUATERNIUM-15",
    "QUATERNIUM 15": "QUATERNIUM-15",
    "METHENAMINE 3-CHLOROALLYLOCHLORIDE": "QUATERNIUM-15",
    "CIS-1-(3-CHLOROALLYL)-3,5,7-TRIAZA-1-AZONIAADAMANTANE CHLORIDE": "QUATERNIUM-15",
    "HCHO": "FORMALDEHYDE",
    "FORMALDEHYDE": "FORMALDEHYDE",
    # EU Annex III restricted & US OTC acne actives
    "BHA": "SALICYLIC ACID",
    "2-HYDROXYBENZOIC ACID": "SALICYLIC ACID",
    "O-HYDROXYBENZOIC ACID": "SALICYLIC ACID",
    "SALICYLIC ACID": "SALICYLIC ACID",
    "SA": "SALICYLIC ACID",
    "SULPHUR": "SULFUR",
    "SULFUR": "SULFUR",
    "RESORCINOL": "RESORCINOL",
    "RESORCINOL MONOACETATE": "RESORCINOL MONOACETATE",
    "ALPHA ARBUTIN": "ALPHA-ARBUTIN",
    "ALPHA-ARBUTIN": "ALPHA-ARBUTIN",
    "BETA-ARBUTIN": "ARBUTIN",
    "BETA ARBUTIN": "ARBUTIN",
    "ARBUTIN": "ARBUTIN",
    "KOJIC ACID": "KOJIC ACID",
    "RETINOL": "RETINOL",
    "RETINYL ACETATE": "RETINYL ACETATE",
    "RETINYL PALMITATE": "RETINYL PALMITATE",
    "VITAMIN A": "RETINOL EQUIVALENTS",
    "RETINOIDS": "RETINOL EQUIVALENTS",
    "RETINOL EQUIVALENT": "RETINOL EQUIVALENTS",
    "RETINOL EQUIVALENTS": "RETINOL EQUIVALENTS",
    "RETINOL_EQUIVALENTS": "RETINOL EQUIVALENTS",
    # EU Annex V preservatives
    "2-PHENOXYETHANOL": "PHENOXYETHANOL",
    "PHENOXYETHANOL": "PHENOXYETHANOL",
    "MI": "METHYLISOTHIAZOLINONE",
    "MIT": "METHYLISOTHIAZOLINONE",
    "2-METHYL-4-ISOTHIAZOLIN-3-ONE": "METHYLISOTHIAZOLINONE",
    "2-METHYL-2H-ISOTHIAZOL-3-ONE": "METHYLISOTHIAZOLINONE",
    "METHYLISOTHIAZOLINONE": "METHYLISOTHIAZOLINONE",
    "BENZOIC ACID": "BENZOIC ACID",
    "SODIUM BENZOATE": "SODIUM BENZOATE",
    "PROPYLPARABEN": "PROPYLPARABEN",
    "PROPYL 4-HYDROXYBENZOATE": "PROPYLPARABEN",
    "BUTYLPARABEN": "BUTYLPARABEN",
    "BUTYL 4-HYDROXYBENZOATE": "BUTYLPARABEN",
    "METHYLPARABEN": "METHYLPARABEN",
    "ETHYLPARABEN": "ETHYLPARABEN",
    "DMDM HYDANTOIN": "DMDM HYDANTOIN",
    # EU Annex VI & US M020 UV filters (canonicalized to EU INCI names)
    "AVOBENZONE": "BUTYL METHOXYDIBENZOYLMETHANE",
    "BMDBM": "BUTYL METHOXYDIBENZOYLMETHANE",
    "PARSOL 1789": "BUTYL METHOXYDIBENZOYLMETHANE",
    "BUTYL METHOXYDIBENZOYLMETHANE": "BUTYL METHOXYDIBENZOYLMETHANE",
    "OCTINOXATE": "ETHYLHEXYL METHOXYCINNAMATE",
    "OCTYL METHOXYCINNAMATE": "ETHYLHEXYL METHOXYCINNAMATE",
    "OMC": "ETHYLHEXYL METHOXYCINNAMATE",
    "ETHYLHEXYL METHOXYCINNAMATE": "ETHYLHEXYL METHOXYCINNAMATE",
    "HOMOSALATE": "HOMOSALATE",
    "HMS": "HOMOSALATE",
    "OCTISALATE": "ETHYLHEXYL SALICYLATE",
    "OCTYL SALICYLATE": "ETHYLHEXYL SALICYLATE",
    "ETHYLHEXYL SALICYLATE": "ETHYLHEXYL SALICYLATE",
    "OCTOCRYLENE": "OCTOCRYLENE",
    "OXYBENZONE": "BENZOPHENONE-3",
    "BP-3": "BENZOPHENONE-3",
    "BENZOPHENONE-3": "BENZOPHENONE-3",
    "ZNO": "ZINC OXIDE",
    "ZINC OXIDE": "ZINC OXIDE",
    "TIO2": "TITANIUM DIOXIDE",
    "TITANIUM DIOXIDE": "TITANIUM DIOXIDE",
    "UVINUL T 150": "ETHYLHEXYL TRIAZONE",
    "OCTYL TRIAZONE": "ETHYLHEXYL TRIAZONE",
    "ETHYLHEXYL TRIAZONE": "ETHYLHEXYL TRIAZONE",
    # Fragrance allergens (45 of 81 EU Reg 2023/1545 entries: 24 classic + 21 expanded)
    "D-LIMONENE": "LIMONENE",
    "L-LIMONENE": "LIMONENE",
    "DL-LIMONENE": "LIMONENE",
    "LIMONENE": "LIMONENE",
    "LINALOOL": "LINALOOL",
    "CITRONELLOL": "CITRONELLOL",
    "GERANIOL": "GERANIOL",
    "EUGENOL": "EUGENOL",
    "CITRAL": "CITRAL",
    "NERAL": "CITRAL",
    "GERANIAL": "CITRAL",
    "BENZYL ALCOHOL": "BENZYL ALCOHOL",
    "COUMARIN": "COUMARIN",
    "HEXYL CINNAMAL": "HEXYL CINNAMAL",
    "HYDROXYCITRONELLAL": "HYDROXYCITRONELLAL",
    "AMYL CINNAMAL": "AMYL CINNAMAL",
    "AMYLCINNAMYL ALCOHOL": "AMYLCINNAMYL ALCOHOL",
    "ANISE ALCOHOL": "ANISE ALCOHOL",
    "BENZYL BENZOATE": "BENZYL BENZOATE",
    "BENZYL CINNAMATE": "BENZYL CINNAMATE",
    "BENZYL SALICYLATE": "BENZYL SALICYLATE",
    "CINNAMAL": "CINNAMAL",
    "CINNAMALDEHYDE": "CINNAMAL",
    "CINNAMYL ALCOHOL": "CINNAMYL ALCOHOL",
    "FARNESOL": "FARNESOL",
    "ISOEUGENOL": "ISOEUGENOL",
    "ALPHA-ISOMETHYL IONONE": "ALPHA-ISOMETHYL IONONE",
    "ALPHA ISOMETHYL IONONE": "ALPHA-ISOMETHYL IONONE",
    "METHYL 2-OCTYNOATE": "METHYL 2-OCTYNOATE",
    "EVERNIA PRUNASTRI EXTRACT": "EVERNIA PRUNASTRI EXTRACT",
    "OAKMOSS EXTRACT": "EVERNIA PRUNASTRI EXTRACT",
    "EVERNIA FURFURACEA EXTRACT": "EVERNIA FURFURACEA EXTRACT",
    "TREEMOSS EXTRACT": "EVERNIA FURFURACEA EXTRACT",
    # Expanded Reg (EU) 2023/1545 entries
    "PINENE": "PINENE",
    "ALPHA-PINENE": "PINENE",
    "BETA-PINENE": "PINENE",
    "ALPHA PINENE": "PINENE",
    "BETA PINENE": "PINENE",
    "TERPINEOL": "TERPINEOL",
    "ALPHA-TERPINEOL": "TERPINEOL",
    "BETA-TERPINEOL": "TERPINEOL",
    "GAMMA-TERPINEOL": "TERPINEOL",
    "ALPHA-TERPINENE": "ALPHA-TERPINENE",
    "ALPHA TERPINENE": "ALPHA-TERPINENE",
    "TERPINOLENE": "TERPINOLENE",
    "CARVONE": "CARVONE",
    "D-CARVONE": "CARVONE",
    "L-CARVONE": "CARVONE",
    "BETA-CARYOPHYLLENE": "BETA-CARYOPHYLLENE",
    "BETA CARYOPHYLLENE": "BETA-CARYOPHYLLENE",
    "CARYOPHYLLENE": "BETA-CARYOPHYLLENE",
    "MENTHOL": "MENTHOL",
    "L-MENTHOL": "MENTHOL",
    "DL-MENTHOL": "MENTHOL",
    "CAMPHOR": "CAMPHOR",
    "D-CAMPHOR": "CAMPHOR",
    "SANTALOL": "SANTALOL",
    "ALPHA-SANTALOL": "SANTALOL",
    "BETA-SANTALOL": "SANTALOL",
    "VANILLIN": "VANILLIN",
    "LINALYL ACETATE": "LINALYL ACETATE",
    "GERANYL ACETATE": "GERANYL ACETATE",
    "ANETHOLE": "ANETHOLE",
    "TRANS-ANETHOLE": "ANETHOLE",
    "BENZALDEHYDE": "BENZALDEHYDE",
    "LAVANDULA OIL/EXTRACT": "LAVANDULA OIL/EXTRACT",
    "LAVANDULA ANGUSTIFOLIA OIL": "LAVANDULA OIL/EXTRACT",
    "LAVANDULA HYBRIDA OIL": "LAVANDULA OIL/EXTRACT",
    "LAVENDER OIL": "LAVANDULA OIL/EXTRACT",
    "CITRUS AURANTIUM PEEL OIL": "CITRUS AURANTIUM PEEL OIL",
    "CITRUS AURANTIUM DULCIS PEEL OIL": "CITRUS AURANTIUM PEEL OIL",
    "CITRUS AURANTIUM AMARA PEEL OIL": "CITRUS AURANTIUM PEEL OIL",
    "SWEET ORANGE PEEL OIL": "CITRUS AURANTIUM PEEL OIL",
    "CITRUS LIMON PEEL OIL": "CITRUS LIMON PEEL OIL",
    "LEMON PEEL OIL": "CITRUS LIMON PEEL OIL",
    "EUCALYPTUS GLOBULUS OIL": "EUCALYPTUS GLOBULUS OIL",
    "EUCALYPTUS GLOBULUS LEAF OIL": "EUCALYPTUS GLOBULUS OIL",
    "PELARGONIUM GRAVEOLENS FLOWER OIL": "PELARGONIUM GRAVEOLENS FLOWER OIL",
    "GERANIUM OIL": "PELARGONIUM GRAVEOLENS FLOWER OIL",
    "CANANGA ODORATA OIL/EXTRACT": "CANANGA ODORATA OIL/EXTRACT",
    "CANANGA ODORATA FLOWER OIL": "CANANGA ODORATA OIL/EXTRACT",
    "YLANG YLANG OIL": "CANANGA ODORATA OIL/EXTRACT",
    "EUGENIA CARYOPHYLLUS OIL": "EUGENIA CARYOPHYLLUS OIL",
    "EUGENIA CARYOPHYLLUS BUD OIL": "EUGENIA CARYOPHYLLUS OIL",
    "CLOVE BUD OIL": "EUGENIA CARYOPHYLLUS OIL",
    # Common safe actives / excipients for resolved_concentrations_pct
    "NIACINAMIDE": "NIACINAMIDE",
    "ASCORBIC ACID": "ASCORBIC ACID",
    "L-ASCORBIC ACID": "ASCORBIC ACID",
    "VITAMIN C": "ASCORBIC ACID",
    "FERULIC ACID": "FERULIC ACID",
}

# CAS-to-canonical mapping when a candidate supplies only a CAS number
CAS_TO_CANONICAL: dict[str, str] = {
    "123-31-9": "HYDROQUINONE",
    "302-79-4": "TRETINOIN",
    "94-36-0": "BENZOYL PEROXIDE",
    "25122-46-7": "CLOBETASOL PROPIONATE",
    "7439-97-6": "MERCURY",
    "7439-92-1": "LEAD",
    "80-54-6": "BUTYLPHENYL METHYLPROPIONAL",
    "51229-78-8": "QUATERNIUM-15",
    "4080-31-3": "QUATERNIUM-15",
    "50-00-0": "FORMALDEHYDE",
    "69-72-7": "SALICYLIC ACID",
    "7704-34-9": "SULFUR",
    "84380-01-8": "ALPHA-ARBUTIN",
    "497-76-7": "ARBUTIN",
    "501-30-4": "KOJIC ACID",
    "68-26-8": "RETINOL",
    "127-47-9": "RETINYL ACETATE",
    "79-81-2": "RETINYL PALMITATE",
    "122-99-6": "PHENOXYETHANOL",
    "2682-20-4": "METHYLISOTHIAZOLINONE",
    "65-85-0": "BENZOIC ACID",
    "532-32-1": "SODIUM BENZOATE",
    "94-13-3": "PROPYLPARABEN",
    "94-26-8": "BUTYLPARABEN",
    "6440-58-0": "DMDM HYDANTOIN",
    "118-56-9": "HOMOSALATE",
    "70356-09-1": "BUTYL METHOXYDIBENZOYLMETHANE",
    "5466-77-3": "ETHYLHEXYL METHOXYCINNAMATE",
    "118-60-5": "ETHYLHEXYL SALICYLATE",
    "6197-30-4": "OCTOCRYLENE",
    "131-57-7": "BENZOPHENONE-3",
    "1314-13-2": "ZINC OXIDE",
    "13463-67-7": "TITANIUM DIOXIDE",
    "88122-99-0": "ETHYLHEXYL TRIAZONE",
    "5989-27-5": "LIMONENE",
    "78-70-6": "LINALOOL",
    "106-22-9": "CITRONELLOL",
    "106-24-1": "GERANIOL",
    "97-53-0": "EUGENOL",
    "5392-40-5": "CITRAL",
    "100-51-6": "BENZYL ALCOHOL",
    "91-64-5": "COUMARIN",
    "101-86-0": "HEXYL CINNAMAL",
    "107-75-5": "HYDROXYCITRONELLAL",
    "122-40-7": "AMYL CINNAMAL",
    "101-85-9": "AMYLCINNAMYL ALCOHOL",
    "105-13-5": "ANISE ALCOHOL",
    "120-51-4": "BENZYL BENZOATE",
    "103-41-3": "BENZYL CINNAMATE",
    "118-58-1": "BENZYL SALICYLATE",
    "104-55-2": "CINNAMAL",
    "104-54-1": "CINNAMYL ALCOHOL",
    "4602-84-0": "FARNESOL",
    "97-54-1": "ISOEUGENOL",
    "127-51-5": "ALPHA-ISOMETHYL IONONE",
    "111-12-6": "METHYL 2-OCTYNOATE",
    "90028-68-5": "EVERNIA PRUNASTRI EXTRACT",
    "90028-67-4": "EVERNIA FURFURACEA EXTRACT",
    "80-56-8": "PINENE",
    "127-91-3": "PINENE",
    "98-55-5": "TERPINEOL",
    "99-86-5": "ALPHA-TERPINENE",
    "586-62-9": "TERPINOLENE",
    "99-49-0": "CARVONE",
    "87-44-5": "BETA-CARYOPHYLLENE",
    "89-78-1": "MENTHOL",
    "76-22-2": "CAMPHOR",
    "11031-45-1": "SANTALOL",
    "121-33-5": "VANILLIN",
    "115-95-7": "LINALYL ACETATE",
    "105-87-3": "GERANYL ACETATE",
    "104-46-1": "ANETHOLE",
    "100-52-7": "BENZALDEHYDE",
    "8000-28-0": "LAVANDULA OIL/EXTRACT",
    "8008-57-9": "CITRUS AURANTIUM PEEL OIL",
    "8008-56-8": "CITRUS LIMON PEEL OIL",
    "8000-48-4": "EUCALYPTUS GLOBULUS OIL",
    "8000-46-2": "PELARGONIUM GRAVEOLENS FLOWER OIL",
    "8006-81-3": "CANANGA ODORATA OIL/EXTRACT",
    "8000-34-8": "EUGENIA CARYOPHYLLUS OIL",
}


def _clean_single_token(
    raw: str,
    alias_map: Mapping[str, str],
) -> str:
    # Remove CAS parentheticals first, preserving text if string is ONLY a CAS number
    stripped = _CAS_PAREN_RE.sub("", raw).strip()
    if not stripped:
        stripped = raw.strip()
    cleaned = _WHITESPACE_RE.sub(" ", stripped).strip(" .,:;").upper()

    # Check claim IDs (e.g. "claim-1", "CLAIM_01" -> "CLAIM-1")
    claim_match = _CLAIM_ID_RE.match(cleaned)
    if claim_match:
        return f"CLAIM-{int(claim_match.group(1))}"

    # Strip optional "CAS " prefix if candidate passed a raw CAS string
    cas_candidate = cleaned.removeprefix("CAS").lstrip(":# ").strip()
    if cas_candidate in CAS_TO_CANONICAL:
        return CAS_TO_CANONICAL[cas_candidate]

    if cleaned in alias_map:
        return alias_map[cleaned]

    # Try replacing underscores with spaces for fixed keys or multi-word INCI names
    spaced = cleaned.replace("_", " ")
    if spaced in alias_map:
        return alias_map[spaced]

    return cleaned


def canonicalize_target(
    raw: str,
    extra_aliases: Mapping[str, str] | None = None,
) -> str:
    """Canonicalize an ingredient, impurity, combo pair, claim ID, or fixed target key.

    Rules:
    - Strips CAS parentheticals (e.g., ``Salicylic Acid (CAS 69-72-7)`` -> ``SALICYLIC ACID``).
    - Maps INCI/USAN/IUPAC/CAS aliases to canonical EU INCI or documented fixed keys.
    - For combination targets (containing ``+``, ``&``, ``/``, or ``and``), canonicalizes
      each component and joins unique members alphabetically with ``" + "``.
    - Standardizes claim IDs to ``CLAIM-<N>`` and fixed non-ingredient keys to
      ``MOCRA_SAE``, ``MOCRA_SUBSTANTIATION``, ``LABEL_CONTACT``, ``PRODUCT_LEVEL``.
    """
    if not raw or not raw.strip():
        return ""

    alias_map: dict[str, str] = dict(DEFAULT_TARGET_ALIASES)
    if extra_aliases:
        for k, v in extra_aliases.items():
            alias_map[_WHITESPACE_RE.sub(" ", k.strip()).upper()] = v.strip().upper()

    # Check exact single-token match before attempting combo split (avoids splitting IUPAC names)
    pre_cleaned = _WHITESPACE_RE.sub(" ", _CAS_PAREN_RE.sub("", raw).strip()).strip(" .,:;").upper()
    if pre_cleaned in alias_map:
        return alias_map[pre_cleaned]

    # Detect combination separator
    if any(sep in pre_cleaned for sep in ("+", "&", "/")) or " AND " in pre_cleaned:
        parts = [p for p in _COMBO_SPLIT_RE.split(raw) if p and p.strip()]
        if len(parts) >= 2:
            canonical_parts = sorted({_clean_single_token(p, alias_map) for p in parts})
            return " + ".join(canonical_parts)

    return _clean_single_token(raw, alias_map)


_SLASH_SPACING_RE = re.compile(r"\s*/\s*")


def canonicalize_label_allergen_declaration(raw: str) -> str:
    """Normalize an INCI allergen declaration printed on a product label (EU Annex III Column i).

    Unlike :func:`canonicalize_target` (which rolls up BOM/GC-MS source identities such as
    ``Lavandula Angustifolia Oil`` or ``Alpha-Pinene`` into their parent Annex III group),
    this function strictly preserves the declared label string while normalizing case,
    repeated whitespace, punctuation, and slash spacing (e.g., ``Lavandula Oil/ Extract``
    and ``Lavandula Oil / Extract`` both normalize to ``LAVANDULA OIL/EXTRACT``).

    Species-only botanical names (``Lavandula Angustifolia Oil``, ``Eucalyptus Globulus Leaf Oil``,
    ``Citrus Aurantium Dulcis Peel Oil``, ``Cananga Odorata Flower Oil``,
    ``Eugenia Caryophyllus Bud Oil``) and isomer-only names (``Alpha-Pinene``, ``Alpha-Terpineol``)
    are intentionally NOT aliased onto mandated Annex III grouping names so missing mandatory
    grouping names fail EU 2023/1545 compliance checks accurately.
    """
    if not raw or not raw.strip():
        return ""
    stripped = _CAS_PAREN_RE.sub("", raw).strip()
    if not stripped:
        stripped = raw.strip()
    cleaned = _WHITESPACE_RE.sub(" ", stripped).strip(" .,:;").upper()
    return _SLASH_SPACING_RE.sub("/", cleaned)
