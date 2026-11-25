"""Load versioned YAML statutory rules, render prompt indexes, and build RULES_AUDIT.md."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

from cosmreg.schemas import AuditStatus, RuleFile, StatutoryRule


@dataclass(frozen=True)
class RuleStore:
    """Immutable in-memory collection of all loaded statutory rules."""

    rules_by_id: dict[str, StatutoryRule]
    ordered_rules: tuple[StatutoryRule, ...]

    def get(self, rule_id: str) -> StatutoryRule | None:
        return self.rules_by_id.get(rule_id)

    @property
    def rule_ids(self) -> frozenset[str]:
        return frozenset(self.rules_by_id.keys())


def repo_root() -> Path:
    """Resolve the cosmreg-gym repository root from this module's location (editable/dev mode)."""
    return Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """Resolve data directory via bundled ``cosmreg/_data`` (wheel) or repo ``data/`` (dev mode)."""
    dev_data = repo_root() / "data"
    if dev_data.is_dir():
        return dev_data
    pkg_data = Path(str(resources.files("cosmreg").joinpath("_data")))
    if pkg_data.is_dir():
        return pkg_data
    raise FileNotFoundError(
        f"CosmReg-Gym data directory not found at {dev_data} or bundled {pkg_data}."
    )


def default_rules_audit_path() -> Path:
    """Resolve RULES_AUDIT.md (repo root in dev mode, or bundled ``cosmreg/_data/RULES_AUDIT.md`` in wheels)."""
    dev_path = repo_root() / "RULES_AUDIT.md"
    if dev_path.is_file():
        return dev_path
    pkg_path = Path(str(resources.files("cosmreg").joinpath("_data").joinpath("RULES_AUDIT.md")))
    if pkg_path.is_file():
        return pkg_path
    return dev_path


def default_rules_dir() -> Path:
    return data_root() / "rules"


def load_rule_store(rules_dir: Path | None = None) -> RuleStore:
    """Load and validate all YAML rule files from ``rules_dir``."""
    target_dir = rules_dir or default_rules_dir()
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Rules directory not found: {target_dir}")

    yaml_files = sorted(target_dir.glob("*.yaml"))
    if not yaml_files:
        raise ValueError(f"No YAML rule files found in {target_dir}")

    rules_by_id: dict[str, StatutoryRule] = {}
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        parsed = RuleFile.model_validate(raw)
        for rule in parsed.rules:
            if rule.rule_id in rules_by_id:
                raise ValueError(f"Duplicate rule_id {rule.rule_id!r} in {path.name}")
            rules_by_id[rule.rule_id] = rule

    ordered = tuple(sorted(rules_by_id.values(), key=lambda r: r.rule_id))
    return RuleStore(rules_by_id=rules_by_id, ordered_rules=ordered)


def render_closed_book_rule_index(store: RuleStore) -> str:
    """Render the COMPLETE, UNFILTERED Rule Reference Index for closed-book prompts.

    Crucially, this always includes every rule in the store (never filtered by scenario)
    and omits numeric caps/thresholds so models cannot infer applicable rules or copy caps
    from the prompt.
    """
    lines = [
        "RULE REFERENCE INDEX (Complete Catalog — cite exact rule_id; thresholds omitted):",
        "Fixed non-ingredient target keys: MOCRA_SAE, MOCRA_SUBSTANTIATION, LABEL_CONTACT, PRODUCT_LEVEL.",
        "Combination targets: sort active INCI names alphabetically joined by ' + '.",
        "",
    ]
    for rule in store.ordered_rules:
        lines.append(
            f"- {rule.rule_id} [{rule.jurisdiction.value}] | {rule.regulation_group} | "
            f"{rule.source_citation} | Target format: {rule.expected_target_format}"
        )
    return "\n".join(lines)


def render_open_book_rule_reference(store: RuleStore) -> str:
    """Render the complete statutory rule table WITH thresholds for --open-book mode."""
    lines = [
        "OPEN-BOOK STATUTORY RULE REFERENCE (Complete Catalog with Thresholds):",
        "Fixed non-ingredient target keys: MOCRA_SAE, MOCRA_SUBSTANTIATION, LABEL_CONTACT, PRODUCT_LEVEL.",
        "Combination targets: sort active INCI names alphabetically joined by ' + '.",
        "",
    ]
    for rule in store.ordered_rules:
        lines.append(
            f"- {rule.rule_id} [{rule.jurisdiction.value}] | {rule.summary_for_open_book} "
            f"(Citation: {rule.source_citation}; Target format: {rule.expected_target_format})"
        )
    return "\n".join(lines)


def generate_rules_audit_markdown(store: RuleStore) -> str:
    """Generate the auditable RULES_AUDIT.md ledger directly from data/rules/*.yaml."""
    verified_count = sum(
        1 for r in store.ordered_rules if r.audit_status == AuditStatus.VERIFIED_PRIMARY_TEXT
    )
    needs_audit_count = sum(
        1 for r in store.ordered_rules if r.audit_status == AuditStatus.NEEDS_HUMAN_AUDIT
    )

    lines = [
        "# CosmReg-Gym Statutory Rules Audit Ledger (`RULES_AUDIT.md`)",
        "",
        (
            "> **Non-Legal-Advice Disclaimer:** CosmReg-Gym is a research evaluation benchmark and "
            "reinforcement-learning environment—**not** legal, regulatory, or toxicology advice. "
            "Do not rely on encoded rules for commercial product release without independent review "
            "by a qualified EU Safety Assessor / Responsible Person or US FDA regulatory counsel. "
            "Rules tagged `STATUS: VERIFIED_PRIMARY_TEXT` were checked against official EUR-Lex / "
            "eCFR / FDA Monograph primary texts; rules tagged `STATUS: NEEDS_HUMAN_AUDIT` encode "
            "recent amendments, non-binding guidance, or operational trace cutoffs requiring "
            "human verification against current Official Journal / FDA updates."
        ),
        "",
        (
            "> **Auto-generated from `data/rules/*.yaml`.** Do not edit manually; run "
            "`uv run cosmreg audit-rules --write` after editing any rule file and verify with "
            "`uv run cosmreg audit-rules --check`."
        ),
        "",
        "## Audit Summary",
        f"- **Total Encoded Rules:** {len(store.ordered_rules)}",
        f"- **`STATUS: VERIFIED_PRIMARY_TEXT`:** {verified_count}",
        f"- **`STATUS: NEEDS_HUMAN_AUDIT`:** {needs_audit_count}",
        "- **Knowledge-Cutoff Anchor:** Established EU/US statutory rules effective on or before November 2025.",
        "",
        "## Complete Rule Table",
        "",
        "| Rule ID | Jurisdiction | Status | Severity | Encoded Rule Summary | Source Citation | Audit Notes |",
        "|---|---|---|---|---|---|---|",
    ]

    for rule in store.ordered_rules:
        status_badge = f"`STATUS: {rule.audit_status.value}`"
        summary = rule.summary_for_open_book.replace("|", "\\|")
        citation = rule.source_citation.replace("|", "\\|")
        notes = rule.audit_notes.replace("|", "\\|")
        lines.append(
            f"| `{rule.rule_id}` | {rule.jurisdiction.value} | {status_badge} | "
            f"{rule.severity.value} | {summary} | {citation} | {notes} |"
        )

    lines.append("")
    return "\n".join(lines)
