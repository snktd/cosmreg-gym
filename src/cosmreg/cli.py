"""Command-line interface for CosmReg-Gym (Gate 1 & Gate 2)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from cosmreg.baselines import BASELINE_NAMES
from cosmreg.env import (
    DEFAULT_GATE2_5_MAX_TOOL_CALLS,
    DEFAULT_GATE2_5_MAX_TURNS,
    DEFAULT_GATE2_MAX_TOOL_CALLS,
    DEFAULT_GATE2_MAX_TURNS,
)
from cosmreg.eval_runner import evaluate_model, render_markdown_report
from cosmreg.harness import (
    GATE2_BASELINE_NAMES,
    evaluate_gate2_model,
    render_gate2_markdown_report,
)
from cosmreg.rules import RuleEngine, generate_rules_audit_markdown, load_rule_store
from cosmreg.rules.loader import default_rules_audit_path
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.scenarios import load_gate2_5_scenarios, load_gate2_scenarios, load_scenarios
from cosmreg.schemas import Scenario


def _cmd_audit_rules(args: argparse.Namespace) -> int:
    store = load_rule_store()
    rendered = generate_rules_audit_markdown(store)
    audit_path = Path(args.output) if args.output else default_rules_audit_path()

    if args.check:
        if not audit_path.is_file():
            print(f"ERROR: {audit_path} does not exist. Run with --write first.", file=sys.stderr)
            return 1
        existing = audit_path.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"ERROR: {audit_path} is out of sync with data/rules/*.yaml. "
                "Run `uv run cosmreg audit-rules --write`.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {audit_path} is synchronized ({len(store.ordered_rules)} rules audited).")
        return 0

    audit_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote {audit_path} ({len(store.ordered_rules)} rules).")
    return 0


def _validate_scenarios(
    scenarios: list[Scenario],
    engine: RuleEngine,
    *,
    is_gate2: bool = False,
    is_gate2_5: bool = False,
) -> list[str]:
    errors: list[str] = []
    for s in scenarios:
        gt = engine.evaluate(s.resolved_state)
        if gt.overall_verdict != s.expected_summary.overall_verdict:
            errors.append(
                f"{s.scenario_id}: verdict {gt.overall_verdict} != {s.expected_summary.overall_verdict}"
            )
        if gt.market_verdicts != s.expected_summary.market_verdicts:
            errors.append(
                f"{s.scenario_id}: market_verdicts {gt.market_verdicts} != {s.expected_summary.market_verdicts}"
            )
        if len(gt.violations) != s.expected_summary.expected_violation_count:
            errors.append(
                f"{s.scenario_id}: violation count {len(gt.violations)} != {s.expected_summary.expected_violation_count}"
            )
        if s.expected_summary.expected_rule_ids:
            actual_ids = sorted({v.rule_id for v in gt.violations})
            expected_ids = sorted(set(s.expected_summary.expected_rule_ids))
            if actual_ids != expected_ids:
                errors.append(f"{s.scenario_id}: rule_ids {actual_ids} != {expected_ids}")

        active_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status == "ACTIVE"
        )
        superseded_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status != "ACTIVE"
        )
        for token in s.text_integrity_checks.required_in_active_docs:
            if token not in active_corpus:
                errors.append(f"{s.scenario_id}: missing active text token {token!r}")
        for token in s.text_integrity_checks.required_only_in_superseded_docs:
            if token not in superseded_corpus:
                errors.append(f"{s.scenario_id}: missing superseded text token {token!r}")
            if token in active_corpus:
                errors.append(f"{s.scenario_id}: superseded-only token {token!r} leaked into active docs")

        if is_gate2 or is_gate2_5:
            diff = "hard" if is_gate2_5 else "auto"
            ws = QMSWorkspace.from_scenario(s, engine.store, difficulty=diff)
            lo, hi = (60, 80) if is_gate2_5 else (15, 25)
            if not (lo <= len(ws.documents) <= hi):
                errors.append(
                    f"{s.scenario_id}: expected {lo}-{hi} mounted QMS files, got {len(ws.documents)}"
                )
            full_qms_corpus = "\n".join(f"{d.title}\n{d.content}" for d in ws.documents)
            for forbidden in s.text_integrity_checks.forbidden_anywhere_in_qms:
                if forbidden.lower() in full_qms_corpus.lower():
                    errors.append(
                        f"{s.scenario_id}: forbidden token {forbidden!r} found inside QMS workspace"
                    )
    return errors


def _cmd_verify_dataset(args: argparse.Namespace) -> int:
    store = load_rule_store()
    engine = RuleEngine(store)

    errors: list[str] = []
    g1_count = 0
    g2_count = 0
    g25_count = 0

    if args.tier in (None, 1, 2, 3):
        g1 = load_scenarios(tier=args.tier)
        g1_count = len(g1)
        errors.extend(_validate_scenarios(g1, engine, is_gate2=False))

    if args.tier in (None, 4):
        g2 = load_gate2_scenarios()
        g2_count = len(g2)
        errors.extend(_validate_scenarios(g2, engine, is_gate2=True))

    if args.tier in (None, 5):
        g25 = load_gate2_5_scenarios()
        g25_count = len(g25)
        errors.extend(_validate_scenarios(g25, engine, is_gate2_5=True))

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"OK: Verified {g1_count} Gate 1 + {g2_count} Gate 2 + {g25_count} Gate 2.5 scenarios "
        f"against {len(store.ordered_rules)} statutory rules (0 mismatches, 0 drift errors)."
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else None

    if args.all_baselines:
        runs = []
        for baseline in BASELINE_NAMES:
            payload, _, _ = evaluate_model(
                provider="mock",
                model=baseline,
                tier=args.tier,
                open_book=args.open_book,
                out_dir=out_dir,
            )
            runs.append(payload)
        md = render_markdown_report(runs)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            summary_md = out_dir / "baselines_leaderboard.md"
            summary_json = out_dir / "baselines_leaderboard.json"
            summary_md.write_text(md, encoding="utf-8")
            summary_json.write_text(json.dumps(runs, indent=2), encoding="utf-8")
            print(f"Wrote combined leaderboard to {summary_md}")
        print(md)
        return 0

    if not args.provider or not args.model:
        print("ERROR: --provider and --model are required unless --all-baselines is set.", file=sys.stderr)
        return 2

    payload, json_path, md_path = evaluate_model(
        provider=args.provider,
        model=args.model,
        tier=args.tier,
        open_book=args.open_book,
        reasoning_effort=args.reasoning_effort,
        concurrency=args.concurrency,
        out_dir=out_dir,
    )
    m = payload["metrics"]
    effort_str = f" ({args.reasoning_effort})" if args.reasoning_effort else ""
    print(
        f"Completed {payload['provider']}/{payload['model']}{effort_str}: "
        f"pass_rate={m['pass_rate'] * 100:.1f}% ({m['passed_count']}/{m['total_scenarios']}), "
        f"mean_reward={m['mean_reward']:+.3f}"
    )
    if json_path and md_path:
        print(f"JSON log: {json_path}")
        print(f"Markdown report: {md_path}")
    return 0


def _cmd_eval_gate2(args: argparse.Namespace) -> int:
    suite = args.suite
    is_g3 = args.generated_count is not None and args.generated_count > 0
    is_v01 = (not is_g3) and (suite == "v0_1_public")
    is_g25 = (not is_g3) and (suite == "gate2_5")
    default_out = (
        "results/gate3"
        if is_g3
        else ("results/v0_1_public" if is_v01 else ("results/gate2_5" if is_g25 else "results/gate2"))
    )
    out_dir = Path(args.out_dir) if args.out_dir else Path(default_out)
    use_g25_budget = is_g25 or is_v01
    max_turns = (
        args.max_turns
        if args.max_turns is not None
        else (None if is_g3 else (DEFAULT_GATE2_5_MAX_TURNS if use_g25_budget else DEFAULT_GATE2_MAX_TURNS))
    )
    max_tool_calls = (
        args.max_tool_calls
        if args.max_tool_calls is not None
        else (
            None
            if is_g3
            else (DEFAULT_GATE2_5_MAX_TOOL_CALLS if use_g25_budget else DEFAULT_GATE2_MAX_TOOL_CALLS)
        )
    )

    if args.all_baselines:
        runs = []
        for baseline in GATE2_BASELINE_NAMES:
            payload, _, _ = evaluate_gate2_model(
                provider="mock",
                model=baseline,
                suite=suite,
                max_turns=max_turns,
                max_tool_calls=max_tool_calls,
                regulation_mode=args.regulation_mode,
                max_schema_retries=args.max_schema_retries,
                out_dir=out_dir,
                generated_count=args.generated_count,
                difficulty=args.difficulty,
                split=args.split,
                seed_start=args.seed_start,
            )
            runs.append(payload)
        md = render_gate2_markdown_report(runs)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = (
            f"gate3_{args.split}_{args.difficulty}"
            if is_g3
            else ("v0_1_public" if is_v01 else ("gate2_5" if is_g25 else "gate2"))
        )
        summary_md = out_dir / f"{prefix}_baselines_leaderboard.md"
        summary_json = out_dir / f"{prefix}_baselines_leaderboard.json"
        summary_md.write_text(md, encoding="utf-8")
        summary_json.write_text(json.dumps(runs, indent=2), encoding="utf-8")
        print(f"Wrote {prefix} baselines leaderboard to {summary_md}")
        print(md)
        return 0

    if not args.provider or not args.model:
        print("ERROR: --provider and --model are required unless --all-baselines is set.", file=sys.stderr)
        return 2

    if args.provider != "mock" and not getattr(args, "allow_dirty", False):
        from cosmreg.harness import get_git_metadata

        git_commit, git_dirty = get_git_metadata()
        if git_dirty is True:
            print(
                f"ERROR: Refusing live evaluation on a dirty git working tree "
                f"(HEAD={git_commit}, git_dirty=True). Commit changes first or pass --allow-dirty.",
                file=sys.stderr,
            )
            return 2

    payload, json_path, md_path = evaluate_gate2_model(
        provider=args.provider,
        model=args.model,
        suite=suite,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        regulation_mode=args.regulation_mode,
        max_schema_retries=args.max_schema_retries,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        out_dir=out_dir,
        generated_count=args.generated_count,
        difficulty=args.difficulty,
        split=args.split,
        seed_start=args.seed_start,
    )
    m = payload["metrics"]
    effort_str = f" ({args.reasoning_effort})" if args.reasoning_effort else ""
    label = (
        f"Gate 3 ({args.split}/{args.difficulty})"
        if is_g3
        else ("v0.1 Public (30)" if is_v01 else ("Gate 2.5" if is_g25 else "Gate 2"))
    )
    audit_given_valid = m.get("audit_pass_rate_given_valid_json")
    audit_valid_str = f"{audit_given_valid * 100:.1f}%" if audit_given_valid is not None else "—"
    print(
        f"Completed {label} [{args.regulation_mode}, retries={args.max_schema_retries}] "
        f"{payload['provider']}/{payload['model']}{effort_str}: "
        f"pass_rate={m['pass_rate'] * 100:.1f}% ({m['passed_count']}/{m['total_scenarios']}), "
        f"valid_json={m['valid_json_rate'] * 100:.1f}%, "
        f"audit_pass|valid={audit_valid_str}, "
        f"schema_retries={m['total_schema_retries']}, "
        f"mean_reward={m['mean_reward']:+.3f}, mean_turns={m['mean_turns']:.1f}, "
        f"mean_calls={m['mean_tool_calls']:.1f}"
    )
    if json_path and md_path:
        print(f"JSON trajectory log: {json_path}")
        print(f"Markdown report: {md_path}")
    return 0


def _cmd_generate_dataset(args: argparse.Namespace) -> int:
    from cosmreg.rl.export import export_rl_dataset_jsonl

    summary = export_rl_dataset_jsonl(
        Path(args.out),
        split=args.split,
        difficulty=args.difficulty,
        count=args.count,
        start_index=args.start_index,
    )
    print(
        f"Generated {summary['count']} RL episodes (split={summary['split']}, "
        f"difficulty={summary['difficulty']}) -> {summary['out_path']} | "
        f"verdicts={summary['verdict_counts']}"
    )
    return 0


def _cmd_export_sft(args: argparse.Namespace) -> int:
    from cosmreg.rl.export import export_sft_jsonl

    summary = export_sft_jsonl(
        Path(args.out),
        split=args.split,
        difficulty=args.difficulty,
        count=args.count,
        start_index=args.start_index,
        fmt=args.format,
    )
    print(
        f"Exported {summary['count']} verified +1.0 causal SFT trajectories "
        f"(split={summary['split']}, difficulty={summary['difficulty']}, format={summary['format']}) "
        f"-> {summary['out_path']} | mean_turns={summary['mean_turns']}, "
        f"mean_calls={summary['mean_tool_calls']}"
    )
    return 0


def _cmd_verify_generator(args: argparse.Namespace) -> int:
    import hashlib
    from collections import Counter

    from cosmreg.env import CosmRegEnv
    from cosmreg.generator import (
        ALL_DIFFICULTIES,
        ALL_OOD_FAMILIES,
        CosmRegScenarioGenerator,
        SplitManager,
        check_ood_leakage,
    )
    from cosmreg.harness import _run_mock_agent
    from cosmreg.rl.export import collect_oracle_trajectory

    engine = RuleEngine()
    gen_a = CosmRegScenarioGenerator(rule_engine=engine)
    gen_b = CosmRegScenarioGenerator(rule_engine=engine)

    difficulties = ALL_DIFFICULTIES if args.difficulty == "all" else (args.difficulty,)
    per_diff = max(1, args.count // len(difficulties))
    remainder = args.count - per_diff * len(difficulties)

    total_checked = 0
    for d_idx, diff in enumerate(difficulties):
        n_ep = per_diff + (1 if d_idx < remainder else 0)
        env = CosmRegEnv.gate3(difficulty=diff, split="train", rule_engine=engine)
        verdicts: Counter[str] = Counter()

        for i in range(n_ep):
            seed = SplitManager.resolve_seed("train", i)
            s_a, plan_a = gen_a.generate_with_plan(seed, difficulty=diff, split="train")
            if i < 5:
                s_b, _ = gen_b.generate_with_plan(seed, difficulty=diff, split="train")
                h_a = hashlib.sha256(s_a.model_dump_json().encode("utf-8")).hexdigest()
                h_b = hashlib.sha256(s_b.model_dump_json().encode("utf-8")).hexdigest()
                if h_a != h_b:
                    print(
                        f"ERROR: Determinism mismatch for seed={seed} difficulty={diff}",
                        file=sys.stderr,
                    )
                    return 1

            # Verify strict causal oracle trajectory reaches +1.000
            collect_oracle_trajectory(env, s_a, plan=plan_a)
            verdicts[s_a.expected_summary.overall_verdict.value] += 1
            total_checked += 1

            # Spot-check anti-hack baselines on first 6 episodes per difficulty
            if i < 6:
                for bad_agent in ("lazy_abstainer", "tool_spammer", "no_retrieval_guesser"):
                    env._scenarios_by_id[s_a.scenario_id] = s_a
                    env.reset(scenario_id=s_a.scenario_id)
                    step_info, _ = _run_mock_agent(bad_agent, env, s_a)
                    ver = step_info["verification"]
                    if bad_agent == "tool_spammer" and ver.passed:
                        print(f"ERROR: tool_spammer passed on {s_a.scenario_id}", file=sys.stderr)
                        return 1
                    if bad_agent == "lazy_abstainer" and ver.passed:
                        print(f"ERROR: lazy_abstainer passed on {s_a.scenario_id}", file=sys.stderr)
                        return 1
                    if bad_agent == "no_retrieval_guesser" and ver.passed and not s_a.is_compliant_decoy:
                        print(
                            f"ERROR: no_retrieval_guesser passed non-compliant {s_a.scenario_id}",
                            file=sys.stderr,
                        )
                        return 1

        print(
            f"  [{diff}] verified {n_ep}/{n_ep} episodes (causal oracle 100%/+1.000, "
            f"verdicts={dict(verdicts)})"
        )

    if args.check_ood:
        # 100 train + 30 val zero-leakage audit
        for split_name, n_check in (("train", 100), ("val", 30)):
            for i in range(n_check):
                seed = SplitManager.resolve_seed(split_name, i)
                s, _ = gen_a.generate_with_plan(seed, difficulty="small_rl", split=split_name)
                leaks = check_ood_leakage(s)
                if leaks:
                    print(
                        f"ERROR: OOD leakage in {split_name} seed={seed}: {leaks}",
                        file=sys.stderr,
                    )
                    return 1

        # Verify all 4 OOD holdout families have BOTH violations and compliant decoys in ood_test
        for ood_diff in ("lot_indexed_hard", "messy_compound"):
            ood_env = CosmRegEnv.gate3(difficulty=ood_diff, split="ood_test", rule_engine=engine)
            ood_matrix: Counter[tuple[str, str]] = Counter()
            for i in range(32):
                seed = SplitManager.resolve_seed("ood_test", i)
                s, p = gen_a.generate_with_plan(seed, difficulty=ood_diff, split="ood_test")
                collect_oracle_trajectory(ood_env, s, plan=p)
                ood_matrix[(str(p.ood_family), s.expected_summary.overall_verdict.value)] += 1

            for fam in ALL_OOD_FAMILIES:
                if ood_matrix[(fam, "NON_COMPLIANT")] == 0 or ood_matrix[(fam, "COMPLIANT")] == 0:
                    print(
                        f"ERROR: OOD family {fam} ({ood_diff}) missing violation or compliant decoy coverage: "
                        f"{dict(ood_matrix)}",
                        file=sys.stderr,
                    )
                    return 1
        print(
            "  [ood_check] 0 leaks across 100 train + 30 val episodes; "
            "32 ood_test episodes verified across all 4 holdout families on lot_indexed_hard & messy_compound."
        )

    print(
        f"OK: Verified {total_checked} Gate 3 procedural episodes "
        "(determinism, RuleEngine parity, text integrity, causal oracle +1.000, anti-hack)."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cosmreg",
        description="CosmReg-Gym (Gate 1, Gate 2, Gate 2.5 & Gate 3) — Deterministic Dermatology Compliance Eval & RL Verifier",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit-rules", help="Generate or verify RULES_AUDIT.md")
    group = p_audit.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Regenerate RULES_AUDIT.md")
    group.add_argument("--check", action="store_true", help="Fail if RULES_AUDIT.md is out of sync")
    p_audit.add_argument("--output", default=None, help="Optional custom output path")
    p_audit.set_defaults(func=_cmd_audit_rules)

    p_verify = sub.add_parser(
        "verify-dataset", help="Verify Gate 1, Gate 2 & Gate 2.5 scenario schemas, rule-engine equivalence, and text sync"
    )
    p_verify.add_argument("--tier", type=int, choices=[1, 2, 3, 4, 5], default=None)
    p_verify.set_defaults(func=_cmd_verify_dataset)

    p_eval = sub.add_parser("eval", help="Run Gate 1 single-turn evaluation")
    p_eval.add_argument("--provider", choices=["mock", "openai", "anthropic", "gemini"], default=None)
    p_eval.add_argument("--model", default=None, help="Model name or mock baseline name")
    p_eval.add_argument(
        "--all-baselines",
        action="store_true",
        help="Run all deterministic zero-cost Gate 1 baselines (oracle, regex_only, approve_all, flag_all)",
    )
    p_eval.add_argument("--tier", type=int, choices=[1, 2, 3], default=None)
    p_eval.add_argument("--open-book", action="store_true", help="Include statutory thresholds in prompt")
    p_eval.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Optional reasoning/thinking effort level for supported frontier models",
    )
    p_eval.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent scenario requests for live API evaluations",
    )
    p_eval.add_argument("--out-dir", default="results", help="Output directory for JSON/MD reports")
    p_eval.set_defaults(func=_cmd_eval)

    p_g2 = sub.add_parser("eval-gate2", help="Run Gate 2 or Gate 2.5 stateful multi-turn QMS evaluation")
    p_g2.add_argument(
        "--suite",
        choices=["gate2", "gate2_5", "v0_1_public"],
        default="gate2",
        help="Scenario suite: 'gate2' (15 cases), 'gate2_5' (10 lot-indexed cases), or 'v0_1_public' (30-episode frozen public suite: 10 curated + 20 OOD)",
    )
    p_g2.add_argument("--provider", choices=["mock", "openai", "anthropic", "gemini"], default=None)
    p_g2.add_argument("--model", default=None, help="Model name or Gate 2 mock baseline name")
    p_g2.add_argument(
        "--all-baselines",
        action="store_true",
        help="Run all deterministic Gate 2 baselines (oracle_tool_agent, lazy_abstainer, tool_spammer, no_retrieval_guesser)",
    )
    p_g2.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Optional reasoning/thinking effort level for supported frontier models",
    )
    p_g2.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum LLM assistant turns per episode (defaults: 18 for gate2, 22 for gate2_5)",
    )
    p_g2.add_argument(
        "--max-tool-calls",
        type=int,
        default=None,
        help="Safety cap on total tool calls per episode (defaults: 30 for gate2, 45 for gate2_5)",
    )
    p_g2.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent episodes for live API evaluations",
    )
    p_g2.add_argument(
        "--generated-count",
        type=int,
        default=None,
        help="Optional Gate 3 mode: evaluate N seeded procedural episodes instead of a static suite",
    )
    p_g2.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="small_rl",
        help="Gate 3 difficulty preset when --generated-count is set",
    )
    p_g2.add_argument(
        "--split",
        choices=["train", "val", "ood_test", "ood_heldout_only"],
        default="val",
        help="Gate 3 split partition when --generated-count is set",
    )
    p_g2.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Optional starting seed when --generated-count is set (defaults to split start seed)",
    )
    p_g2.add_argument(
        "--regulation-mode",
        choices=["raw_statute", "open_book_summary"],
        default="raw_statute",
        help="Lookup regulation rendering mode: 'raw_statute' (verbatim legal text, default) or 'open_book_summary' (v0.1 legacy)",
    )
    p_g2.add_argument(
        "--max-schema-retries",
        type=int,
        default=1,
        help="Maximum Pydantic validation retries allowed on submit_audit before terminating (default: 1; 0 = strict v0.1 one-shot)",
    )
    p_g2.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Uniform maximum output tokens per turn across Anthropic, OpenAI, and Gemini (default: 16384)",
    )
    p_g2.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow live evaluations on a dirty git working tree (git_dirty=True). Off by default for clean commit provenance.",
    )
    p_g2.add_argument("--out-dir", default=None, help="Output directory for JSON/MD reports")
    p_g2.set_defaults(func=_cmd_eval_gate2)

    p_gen = sub.add_parser(
        "generate-dataset",
        help="Generate deterministic Gate 3 RL prompt/seed JSONL dataset",
    )
    p_gen.add_argument(
        "--split", choices=["train", "val", "ood_test", "ood_heldout_only"], default="train"
    )
    p_gen.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="small_rl",
    )
    p_gen.add_argument("--count", type=int, default=50)
    p_gen.add_argument("--start-index", type=int, default=0)
    p_gen.add_argument("--out", required=True, help="Output JSONL path")
    p_gen.set_defaults(func=_cmd_generate_dataset)

    p_sft = sub.add_parser(
        "export-sft",
        help="Export strictly causal, verified +1.0 oracle trajectories to OpenAI or ChatML SFT JSONL",
    )
    p_sft.add_argument(
        "--split", choices=["train", "val", "ood_test", "ood_heldout_only"], default="train"
    )
    p_sft.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="small_rl",
    )
    p_sft.add_argument("--count", type=int, default=20)
    p_sft.add_argument("--start-index", type=int, default=0)
    p_sft.add_argument("--format", choices=["openai", "chatml"], default="openai")
    p_sft.add_argument("--out", required=True, help="Output JSONL path")
    p_sft.set_defaults(func=_cmd_export_sft)

    p_vgen = sub.add_parser(
        "verify-generator",
        help="Run Gate 3 procedural generator determinism, integrity, OOD isolation, and causality stress checks",
    )
    p_vgen.add_argument("--count", type=int, default=60)
    p_vgen.add_argument(
        "--difficulty",
        choices=["all", "small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="all",
    )
    p_vgen.add_argument(
        "--check-ood",
        action="store_true",
        help="Also verify 0 OOD leakage across 100 train + 30 val episodes and full OOD holdout coverage",
    )
    p_vgen.set_defaults(func=_cmd_verify_generator)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
