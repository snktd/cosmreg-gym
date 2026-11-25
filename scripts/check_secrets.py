#!/usr/bin/env python3
"""Multi-layer secret & hardcoded-path scanner for CosmReg-Gym release gating.

Never prints matched secret text; reports only ``<location>:<line>: <rule_name>``.
Supports scanning the working tree, git staged files, git history, explicit paths,
and built ``.whl`` archives (member list + contents).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

_VM_PATH_LITERAL = "/" + "home/" + "antigravity/"

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "dist",
        "build",
        "results",
        "scratch",
    }
)

_FORBIDDEN_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)\.env(?!\.example$)(\..+)?$"),
    re.compile(r"(^|/)[^/]+\.env$"),
    re.compile(r"(^|/)secrets\.[^/]+$"),
    re.compile(r"(^|/)configs/endpoints\.toml$"),
)

_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("prime_intellect_token", re.compile(r"\bpit_[A-Za-z0-9_\-]{16,}\b")),
    ("authorization_bearer_literal", re.compile(r"Authorization\s*:\s*Bearer\s+[A-Za-z0-9._\-]{12,}")),
    (
        "api_key_header_literal",
        re.compile(
            r"(?:x-api-key|x-goog-api-key)\s*[:=]\s*['\"]?(?:sk-|AIza|[A-Za-z0-9_\-]{18,})",
            re.IGNORECASE,
        ),
    ),
    ("gemini_query_key_leak", re.compile(r"[?&]key=AIza[0-9A-Za-z_\-]{10,}")),
    ("hardcoded_vm_home_path", re.compile(re.escape(_VM_PATH_LITERAL))),
)


@dataclass(frozen=True)
class Finding:
    location: str
    line: int
    rule: str

    def format(self) -> str:
        return f"{self.location}:{self.line}: {self.rule}"


def _is_forbidden_filename(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return any(p.search(norm) for p in _FORBIDDEN_FILE_PATTERNS)


def scan_text(text: str, location: str) -> list[Finding]:
    """Scan UTF-8 text line by line; return findings without ever exposing secret values."""
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in _SECRET_RULES:
            if pattern.search(line):
                findings.append(Finding(location=location, line=line_no, rule=rule_name))
    return findings


def scan_file(path: Path, display_name: str | None = None) -> list[Finding]:
    label = display_name or str(path)
    findings: list[Finding] = []
    if _is_forbidden_filename(label):
        findings.append(Finding(location=label, line=0, rule="forbidden_secret_filename"))
    try:
        raw = path.read_bytes()
    except OSError:
        return findings
    if b"\x00" in raw[:4096]:
        return findings
    text = raw.decode("utf-8", errors="replace")
    findings.extend(scan_text(text, label))
    return findings


def scan_working_tree(repo_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if any(part in _SKIP_DIR_NAMES for part in rel.parts):
            continue
        if path.suffix in (".whl", ".pyc", ".png", ".jpg", ".pdf", ".gz", ".zip"):
            continue
        findings.extend(scan_file(path, display_name=str(rel)))
    return findings


def scan_wheel(wheel_path: Path) -> list[Finding]:
    findings: list[Finding] = []
    if not wheel_path.is_file():
        return [Finding(location=str(wheel_path), line=0, rule="wheel_not_found")]
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if _is_forbidden_filename(member):
                findings.append(
                    Finding(location=f"{wheel_path.name}!{member}", line=0, rule="forbidden_wheel_file")
                )
            if member.startswith("results/") or "/results/" in member:
                findings.append(
                    Finding(location=f"{wheel_path.name}!{member}", line=0, rule="results_leaked_in_wheel")
                )
            if member.endswith("/"):
                continue
            raw = zf.read(member)
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
            findings.extend(scan_text(text, f"{wheel_path.name}!{member}"))
    return findings


def _is_git_repo(repo_root: Path) -> bool:
    return (repo_root / ".git").exists()


def scan_git_staged(repo_root: Path) -> list[Finding]:
    if not _is_git_repo(repo_root):
        return []
    findings: list[Finding] = []
    ls = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    for rel in ls.stdout.splitlines():
        if not rel.strip():
            continue
        p = repo_root / rel
        if p.is_file():
            findings.extend(scan_file(p, display_name=f"tracked:{rel}"))

    diff = subprocess.run(
        ["git", "diff", "--cached", "--no-color"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.stdout:
        findings.extend(scan_text(diff.stdout, "git:staged_diff"))
    return findings


def scan_git_history(repo_root: Path) -> list[Finding]:
    if not _is_git_repo(repo_root):
        return []
    findings: list[Finding] = []
    log = subprocess.run(
        ["git", "log", "--all", "-p", "--no-color"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if log.stdout:
        findings.extend(scan_text(log.stdout, "git:history"))

    if shutil.which("gitleaks"):
        gl = subprocess.run(
            ["gitleaks", "detect", "--source", str(repo_root), "--no-banner", "--redact"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if gl.returncode != 0:
            findings.append(Finding(location="gitleaks", line=0, rule="gitleaks_detected_secret"))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_secrets.py",
        description="Deterministic multi-layer secret & path scanner for CosmReg-Gym.",
    )
    parser.add_argument("--repo-root", default=".", help="Repository root directory")
    parser.add_argument("--working-tree", action="store_true", help="Scan trackable working tree files")
    parser.add_argument("--staged", action="store_true", help="Scan git tracked files and staged diff")
    parser.add_argument("--history", action="store_true", help="Scan full git commit history (plus gitleaks if installed)")
    parser.add_argument("--wheel", action="append", default=[], help="Path to built .whl archive(s) to scan")
    parser.add_argument("--paths", nargs="*", default=[], help="Explicit files or directories to scan")
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve()
    if not any([args.working_tree, args.staged, args.history, args.wheel, args.paths]):
        args.working_tree = True

    all_findings: list[Finding] = []
    if args.working_tree:
        all_findings.extend(scan_working_tree(root))
    if args.staged:
        all_findings.extend(scan_git_staged(root))
    if args.history:
        all_findings.extend(scan_git_history(root))
    for w in args.wheel:
        all_findings.extend(scan_wheel(Path(w)))
    for raw_p in args.paths:
        p = Path(raw_p)
        if p.is_file():
            all_findings.extend(scan_file(p))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    all_findings.extend(scan_file(child))

    if all_findings:
        print(f"SECRET SCAN FAILED: {len(all_findings)} finding(s):", file=sys.stderr)
        for f in all_findings:
            print(f"  - {f.format()}", file=sys.stderr)
        return 1

    print("OK: Secret scan passed with 0 findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
