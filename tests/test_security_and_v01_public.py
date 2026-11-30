"""Phase 1 release-gate tests: transport auth hygiene, secret redaction, secret scanner, v0_1_public suite & wheel packaging."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

from cosmreg.cli import main as cli_main
from cosmreg.generator.splits import ALL_OOD_FAMILIES, OOD_HOLDOUT_RULE_IDS
from cosmreg.harness import evaluate_gate2_model, load_v0_1_public_scenarios
from cosmreg.providers import LLMProviderClient, ProviderError
from cosmreg.rules.loader import default_rules_audit_path
from cosmreg.security import redact_obj, redact_secrets


def _load_secret_scanner_module():
    scanner_path = Path(__file__).resolve().parents[1] / "scripts" / "check_secrets.py"
    spec = importlib.util.spec_from_file_location("check_secrets", scanner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_redact_secrets_and_provider_error_scrubbing() -> None:
    # Construct synthetic tokens dynamically so scripts/check_secrets.py stays strict on tests/
    fake_openai = "sk-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    fake_anthropic = "sk-" + "ant-" + "api03-Z9y8X7w6V5u4T3s2R1q0"
    fake_gemini = "AI" + "za" + "SyFakeTestKey0123456789abcdef"
    fake_gh = "gh" + "p_" + "1234567890abcdef1234567890"
    fake_prime = "pi" + "t_" + "abcdef0123456789xyz"

    raw_msg = (
        f"Error calling https://generativelanguage.googleapis.com/v1beta/m?key={fake_gemini} "
        f"Authorization: Bearer {fake_openai} x-api-key: {fake_anthropic} "
        f"tokens={fake_gh},{fake_prime}"
    )
    scrubbed = redact_secrets(raw_msg)
    for secret in (fake_openai, fake_anthropic, fake_gemini, fake_gh, fake_prime):
        assert secret not in scrubbed
    assert "[REDACTED]" in scrubbed

    nested = {
        "headers": {
            "Authorization": f"Bearer {fake_openai}",
            "x-goog-api-key": fake_gemini,
            "x-api-key": fake_anthropic,
        },
        "trace": [f"failed with ?key={fake_gemini}"],
    }
    clean_obj = redact_obj(nested)
    dumped = json.dumps(clean_obj)
    for secret in (fake_openai, fake_anthropic, fake_gemini):
        assert secret not in dumped
    assert clean_obj["headers"]["x-goog-api-key"] == "[REDACTED]"

    # Verify HTTP error path in LLMProviderClient scrubs leaked keys and never uses ?key=
    def err_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == fake_gemini
        assert "key" not in request.url.params
        return httpx.Response(
            403,
            text=f"API key rejected: {fake_gemini} Authorization: Bearer {fake_openai}",
        )

    with httpx.Client(transport=httpx.MockTransport(err_handler)) as hc:
        client = LLMProviderClient(
            provider="gemini",
            model="gemini-4-hydrogen",
            api_key=fake_gemini,
            http_client=hc,
            max_retries=0,
        )
        with pytest.raises(ProviderError) as exc_info:
            client.generate(system_prompt="sys", user_prompt="usr")
        assert fake_gemini not in str(exc_info.value)
        assert fake_openai not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)


def test_secret_scanner_flags_synthetic_leaks_and_passes_clean_repo(tmp_path: Path) -> None:
    scanner = _load_secret_scanner_module()

    # Negative check: synthetic secret file & wheel MUST be caught
    fake_gem = "AI" + "za" + "SyUnitTestLeak0123456789ABCDEF"
    fake_vm = "/" + "home/" + "antigravity/" + "leak.txt"
    dirty_file = tmp_path / "dirty.txt"
    dirty_file.write_text(f"token={fake_gem}\npath={fake_vm}\n", encoding="utf-8")
    findings = scanner.scan_file(dirty_file)
    rules_hit = {f.rule for f in findings}
    assert "google_api_key" in rules_hit
    assert "hardcoded_vm_home_path" in rules_hit

    bad_whl = tmp_path / "bad_pkg.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr(".env", f"GEMINI_API_KEY={fake_gem}\n")
        zf.writestr("results/raw.json", "{}")
    whl_findings = scanner.scan_wheel(bad_whl)
    whl_rules = {f.rule for f in whl_findings}
    assert "forbidden_wheel_file" in whl_rules
    assert "results_leaked_in_wheel" in whl_rules
    assert "google_api_key" in whl_rules

    # Positive check: actual repository working tree MUST pass with 0 findings
    repo_root = Path(__file__).resolve().parents[1]
    assert scanner.scan_working_tree(repo_root) == []


def test_v0_1_public_frozen_suite_determinism_and_baselines(tmp_path: Path) -> None:
    s1 = load_v0_1_public_scenarios()
    s2 = load_v0_1_public_scenarios()
    assert len(s1) == 30
    assert [s.scenario_id for s in s1] == [s.scenario_id for s in s2]

    curated = [s for s in s1 if s.scenario_id.startswith("G25-")]
    ood_20 = [s for s in s1 if s.scenario_id.startswith("G3-OD-")]
    assert len(curated) == 10
    assert len(ood_20) == 20

    # All 4 OOD holdout rule families must appear in OOD-20
    ood_rules = {rid for s in ood_20 for rid in s.expected_summary.expected_rule_ids}
    assert OOD_HOLDOUT_RULE_IDS.issubset(ood_rules)
    assert len(ALL_OOD_FAMILIES) == 4

    # Oracle tool agent must score 30/30 (+1.000) across both curated + OOD-20
    payload_oracle, json_p, md_p = evaluate_gate2_model(
        provider="mock",
        model="oracle_tool_agent",
        suite="v0_1_public",
        out_dir=tmp_path,
    )
    m = payload_oracle["metrics"]
    assert m["total_scenarios"] == 30
    assert m["passed_count"] == 30
    assert m["pass_rate"] == 1.0
    assert m["mean_reward"] == 1.0
    assert m["split_breakdown"]["curated_lot_qms"]["pass_rate"] == 1.0
    assert m["split_breakdown"]["ood_20"]["pass_rate"] == 1.0
    assert json_p is not None and json_p.is_file()
    assert md_p is not None and md_p.is_file()

    # CLI smoke check on --suite v0_1_public --all-baselines
    assert cli_main(["eval-gate2", "--suite", "v0_1_public", "--all-baselines", "--out-dir", str(tmp_path)]) == 0
    summary_md = tmp_path / "v0_1_public_baselines_leaderboard.md"
    assert summary_md.is_file()
    text = summary_md.read_text(encoding="utf-8")
    assert "Curated Lot-QMS (10)" in text
    assert "OOD-20 (20)" in text


def test_rules_audit_contains_non_legal_advice_disclaimer() -> None:
    audit_path = default_rules_audit_path()
    assert audit_path.is_file()
    text = audit_path.read_text(encoding="utf-8")
    assert "Non-Legal-Advice Disclaimer" in text
    assert "VERIFIED_PRIMARY_TEXT" in text
    assert "NEEDS_HUMAN_AUDIT" in text


def test_wheel_bundles_data_inside_package_and_runs_standalone(tmp_path: Path) -> None:
    """Build wheel, verify cosmreg/_data packaging + 0 secret findings, and run CLI in clean temp venv."""
    repo_root = Path(__file__).resolve().parents[1]
    dist_dir = tmp_path / "dist"
    build = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert build.returncode == 0
    wheels = sorted(dist_dir.glob("cosmreg-*.whl"))
    assert len(wheels) == 1, f"Expected 1 built wheel, found {wheels}"
    whl = wheels[0]

    # Verify data/ is bundled inside cosmreg/_data/ (NEVER top-level site-packages/data/)
    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())
    assert "cosmreg/_data/RULES_AUDIT.md" in names
    assert "cosmreg/_data/rules/eu_annex_ii_prohibited.yaml" in names
    assert "cosmreg/_data/scenarios_gate2_5/g25_01.yaml" in names
    assert not any(n.startswith("data/") for n in names), "data/ leaked to top-level site-packages!"
    assert not any(n.startswith("results/") for n in names), "results/ leaked into wheel!"

    # Secret scanner on built wheel MUST report 0 findings
    scanner = _load_secret_scanner_module()
    assert scanner.scan_wheel(whl) == []

    # Install built wheel into an isolated temporary venv outside the repository and run CLI commands
    venv_dir = tmp_path / "clean_venv"
    subprocess.run(["uv", "venv", str(venv_dir)], cwd=tmp_path, check=True, capture_output=True)
    venv_py = venv_dir / "bin" / "python"
    venv_cli = venv_dir / "bin" / "cosmreg"
    subprocess.run(
        ["uv", "pip", "install", "--python", str(venv_py), str(whl)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    v_ds = subprocess.run(
        [str(venv_cli), "verify-dataset"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Verified 30 Gate 1 + 15 Gate 2 + 10 Gate 2.5 scenarios" in v_ds.stdout

    v_ar = subprocess.run(
        [str(venv_cli), "audit-rules", "--check"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "48 rules audited" in v_ar.stdout


def test_prime_hub_package_wheel_hygiene(tmp_path: Path) -> None:
    """Ensure environments/cosmreg_gym builds a clean verifiers.v1 Hub wheel with 0 secrets."""
    repo_root = Path(__file__).resolve().parents[1]
    hub_dir = repo_root / "environments" / "cosmreg_gym"
    pyproject_text = (hub_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "verifiers>=0.4.0" in pyproject_text
    assert "[tool.uv.sources]" not in pyproject_text
    assert "../" not in pyproject_text

    dist_dir = tmp_path / "hub_dist"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist_dir)],
        cwd=hub_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    wheels = sorted(dist_dir.glob("cosmreg_gym-*.whl"))
    assert len(wheels) == 1, f"Expected 1 Hub wheel, found {wheels}"
    whl = wheels[0]

    with zipfile.ZipFile(whl, "r") as zf:
        names = set(zf.namelist())
    assert "cosmreg_gym/__init__.py" in names
    assert "cosmreg_gym/taskset.py" in names
    assert "cosmreg_gym/toolset.py" in names
    assert not any(n.startswith("results/") for n in names)

    scanner = _load_secret_scanner_module()
    assert scanner.scan_wheel(whl) == []


def test_active_lot_coa_coverage_invariant_across_all_suites() -> None:
    """Every non-abstention episode across Gate 2, Gate 2.5, v0_1_public, and 60 generated seeds
    must mount an active-lot COA/cert for every regulated active lot on its Master Formula."""
    import re

    from cosmreg.generator.engine import CosmRegScenarioGenerator
    from cosmreg.generator.splits import SplitManager
    from cosmreg.sandbox.workspace import QMSWorkspace
    from cosmreg.scenarios import (
        build_gate2_system_prompt,
        load_gate2_5_scenarios,
        load_gate2_scenarios,
    )
    from cosmreg.schemas import Verdict

    # 1. Verify system prompt explicitly restricts missing_blocking_documents to INSUFFICIENT_EVIDENCE
    sys_prompt = build_gate2_system_prompt(enable_text_search=True)
    assert "Populate `missing_blocking_documents` ONLY for markets whose verdict is" in sys_prompt
    assert "`missing_blocking_documents` MUST be `[]`" in sys_prompt

    lot_pattern = re.compile(r"(?:DLOT-[A-Z0-9-]+|[A-Z]{2,3}-\d{2}-[A-Z0-9]+)")

    def _check_scenario(sc, ws_diff: str) -> None:
        ws = QMSWorkspace.from_scenario(sc, difficulty=ws_diff)
        active_ev_docs = [
            d
            for d in ws.documents
            if d.status == "ACTIVE"
            and d.doc_type in ("supplier_coa", "fragrance_allergen_cert", "change_control")
        ]
        ev_corpus = "\n".join(
            f"{d.lot_number or ''} {d.title}\n{d.content}" for d in active_ev_docs
        )
        active_formulas = [
            d
            for d in sc.documents
            if d.doc_type == "formula_sheet"
            and d.status == "ACTIVE"
            and (sc.sku is None or d.sku == sc.sku)
        ]
        if not active_formulas:
            return
        fdoc = active_formulas[-1]

        if sc.expected_summary.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE:
            # Verify genuine abstention traps truly lack an active COA/cert for their blocker lot
            assert sc.resolved_state.missing_evidence_blockers
            for blocker in sc.resolved_state.missing_evidence_blockers:
                blocker_lots = lot_pattern.findall(blocker.canonical_target)
                for blot in blocker_lots:
                    coa_docs = [
                        d
                        for d in ws.documents
                        if d.status == "ACTIVE"
                        and d.doc_type in ("supplier_coa", "fragrance_allergen_cert")
                        and d.lot_number == blot
                    ]
                    assert not coa_docs, (
                        f"{sc.scenario_id}: abstention trap blocker lot {blot} unexpectedly has active COA!"
                    )
            return

        # Non-abstention episodes: every regulated formula entry lot on the active BOM must have
        # an active COA/cert/CAPA-attachment in the QMS!
        regulated_names: list[str] = [f.inci for f in sc.resolved_state.formula]
        if any(i.substance.lower() == "lead" for i in sc.resolved_state.impurities):
            regulated_names.append("Iron Oxide")
        for name in regulated_names:
            aliases = [name.lower()]
            if name == "Butyl Methoxydibenzoylmethane":
                aliases.append("avobenzone")
            matched_lines = [
                line
                for line in fdoc.content.splitlines()
                if any(a in line.lower() for a in aliases)
            ]
            for line in matched_lines:
                for lot in lot_pattern.findall(line):
                    assert lot in ev_corpus, (
                        f"{sc.scenario_id}: non-abstention episode missing active-lot COA/cert "
                        f"for regulated material {name!r} lot {lot!r}!"
                    )

    for sc in load_gate2_scenarios():
        _check_scenario(sc, "standard")
    for sc in load_gate2_5_scenarios():
        _check_scenario(sc, "hard")
    for sc in load_v0_1_public_scenarios():
        _check_scenario(sc, "hard" if sc.scenario_id.startswith("G25-") else "auto")

    gen = CosmRegScenarioGenerator()
    for split, diff in [
        ("train", "small_rl"),
        ("val", "lot_indexed_hard"),
        ("ood_test", "frontier_stress"),
    ]:
        for idx in range(20):
            seed = SplitManager.resolve_seed(split, idx)
            sc = gen.generate(seed, difficulty=diff, split=split)
            _check_scenario(sc, "auto")

    # Multi-hop coverage invariant on messy_compound:
    # Master Formula (RCV-*/PO-*) -> Receiving Log (VL-lot) -> Active COA/GC-MS/CAPA/Email Packet
    rcv_re = re.compile(r"\bRCV-\d{4}\b")
    vlot_re = re.compile(r"\bVL-\d{2}-\d{3}[A-Z]\b")
    for split in ("train", "val", "ood_test"):
        for idx in range(20):
            seed = SplitManager.resolve_seed(split, idx)
            sc = gen.generate(seed, difficulty="messy_compound", split=split)
            ws = QMSWorkspace.from_scenario(sc, difficulty="auto")
            active_formulas = [
                d
                for d in sc.documents
                if d.doc_type == "formula_sheet" and d.status == "ACTIVE" and d.sku == sc.sku
            ]
            assert active_formulas, f"{sc.scenario_id}: missing active Master Formula"
            fdoc = active_formulas[-1]
            # Multi-hop indirection: Master Formula must NEVER contain vendor lots directly
            assert not vlot_re.findall(fdoc.content), (
                f"{sc.scenario_id}: vendor lot leaked directly into Master Formula!"
            )

            # Build RCV-XXXX -> VL-YY-XXXA lookup table from active Warehouse Receiving Ledgers
            rcv_to_vlot: dict[str, str] = {}
            for d in ws.documents:
                if d.status == "ACTIVE" and d.doc_type == "receiving_log":
                    for line in d.content.splitlines():
                        rcvs = rcv_re.findall(line)
                        vlots = vlot_re.findall(line)
                        if rcvs and vlots:
                            rcv_to_vlot[rcvs[0]] = vlots[0]

            active_ev_docs = [
                d
                for d in ws.documents
                if d.status == "ACTIVE"
                and d.doc_type
                in ("supplier_coa", "fragrance_allergen_cert", "change_control", "revision_email")
            ]
            ev_corpus = "\n".join(
                f"{d.lot_number or ''} {d.title}\n{d.content}" for d in active_ev_docs
            )

            if sc.expected_summary.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE:
                assert sc.resolved_state.missing_evidence_blockers
                for blocker in sc.resolved_state.missing_evidence_blockers:
                    for blot in vlot_re.findall(blocker.canonical_target):
                        active_certs = [
                            d
                            for d in ws.documents
                            if d.status == "ACTIVE"
                            and d.doc_type in ("supplier_coa", "fragrance_allergen_cert")
                            and blot in f"{d.lot_number or ''} {d.title}\n{d.content}"
                        ]
                        assert not active_certs, (
                            f"{sc.scenario_id}: abstention trap blocker {blot} unexpectedly has active cert!"
                        )
                continue

            # Trace EVERY regulated formula entry through RCV -> Receiving Log -> VL-lot -> Active Packet
            for fe in sc.resolved_state.formula:
                aliases = [fe.inci.lower()]
                if fe.inci.upper() == "BUTYL METHOXYDIBENZOYLMETHANE":
                    aliases.append("avobenzone")
                if fe.inci.upper() == "PARFUM":
                    aliases.append("fragrance")
                matched_lines = [
                    line
                    for line in fdoc.content.splitlines()
                    if any(a in line.lower() for a in aliases)
                ]
                assert matched_lines, (
                    f"{sc.scenario_id}: regulated entry {fe.inci!r} not found on Master Formula"
                )
                for line in matched_lines:
                    rcvs = rcv_re.findall(line)
                    assert rcvs, f"{sc.scenario_id}: BOM line missing RCV-* ID: {line!r}"
                    for rcv in rcvs:
                        assert rcv in rcv_to_vlot, (
                            f"{sc.scenario_id}: {rcv} missing from Warehouse Receiving Ledger"
                        )
                        vlot = rcv_to_vlot[rcv]
                        assert vlot in ev_corpus, (
                            f"{sc.scenario_id}: Bucket C gap — non-abstention material {fe.inci!r} "
                            f"({rcv} -> {vlot}) missing active COA/GC-MS/CAPA/email packet!"
                        )


