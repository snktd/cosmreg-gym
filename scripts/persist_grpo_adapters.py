#!/usr/bin/env python3
"""Atomic, FUSE-safe LoRA broadcast adapter persistence with size + SHA-256 verification.

Designed for CosmReg-Gym Stage 3 Phase D where `RUN_DIR` lives in RAM (`/dev/shm`) to avoid
slow 18 GB DCP checkpoint writes over RunPod FUSE (`/workspace`). Persists ONLY compact PEFT
LoRA broadcast adapters (~173 MB each) from `<run_dir>/broadcasts/step_<N>/` to `/workspace`,
never touching or copying `<run_dir>/checkpoints/` (18 GB DCP dirs).

Stdlib-only (no external dependencies) so it works reliably from system `python3` inside:
  1. Live watcher loop (`watch`): persists target steps (e.g., 10, 20, 30) as soon as each
     `broadcasts/step_<N>/.finished` marker appears (before `WeightSender._clean` prunes it).
  2. Watchdog timeout handler (`save-newest --trigger watchdog`): persists any unsaved target
     steps plus the highest available broadcast step right before `runpodctl stop pod`.
  3. Crash / abnormal-exit cleanup handler (`save-newest --trigger crash`): persists any
     unsaved target steps plus the highest available broadcast step before pod stop.
  4. Post-run verification (`verify`): verifies every persisted adapter directory matches its
     recorded `adapter_manifest.json` byte sizes and SHA-256 digests on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_COPY_BUF_BYTES = 8 * 1024 * 1024
_REQUIRED_ADAPTER_FILES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_config.json",
)
# Only copy PEFT adapter files & small JSON/txt configs; never copy DCP shards or markers.
_ALLOWED_SUFFIXES: tuple[str, ...] = (".safetensors", ".json", ".txt")
_SKIP_NAMES: frozenset[str] = frozenset({".finished", "STABLE"})


def parse_step_list(raw: str | Sequence[int] | None) -> list[int]:
    """Parse a comma-separated string or int sequence into sorted unique positive step ints."""
    if raw is None:
        return []
    if not isinstance(raw, str):
        return sorted({int(x) for x in raw if int(x) > 0})
    steps: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val > 0:
            steps.add(val)
    return sorted(steps)


def _sha256_and_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_COPY_BUF_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.part"
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _load_manifest(dest_dir: Path) -> dict[str, Any]:
    manifest_path = dest_dir / "adapter_manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("adapters"), dict):
                return loaded
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "schema_version": 1,
        "dest_dir": str(dest_dir),
        "adapters": {},
        "newest_saved_step": None,
        "updated_utc": None,
    }


def _select_adapter_files(src_step_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(src_step_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in _SKIP_NAMES or p.name.startswith("."):
            continue
        if p.name.endswith((".part", ".tmp", ".distcp", ".pt", ".bin")):
            continue
        if p.suffix.lower() not in _ALLOWED_SUFFIXES:
            continue
        files.append(p)
    return files


def discover_broadcast_steps(
    run_dir: Path,
    *,
    require_finished: bool = True,
) -> list[tuple[int, Path, bool]]:
    """Return sorted ``(step, path, has_finished)`` entries under ``<run_dir>/broadcasts/step_*``.

    Strictly inspects ONLY ``broadcasts/`` (never ``checkpoints/``).
    """
    bcast_root = run_dir / "broadcasts"
    if not bcast_root.is_dir():
        return []
    found: list[tuple[int, Path, bool]] = []
    for entry in bcast_root.iterdir():
        if not entry.is_dir():
            continue
        m = _STEP_DIR_RE.match(entry.name)
        if not m:
            continue
        step = int(m.group(1))
        if step <= 0:
            continue
        has_finished = (entry / ".finished").is_file() or (entry / "STABLE").is_file()
        if require_finished and not has_finished:
            continue
        req_ok = all(
            (entry / req).is_file() and (entry / req).stat().st_size > 0
            for req in _REQUIRED_ADAPTER_FILES
        )
        if not req_ok:
            continue
        found.append((step, entry, has_finished))
    found.sort(key=lambda item: item[0])
    return found


def is_adapter_already_verified(dest_dir: Path, step: int) -> bool:
    """Return True iff ``dest_dir/step_<step>`` exists and matches its manifest size + SHA-256."""
    manifest = _load_manifest(dest_dir)
    rec = (manifest.get("adapters") or {}).get(str(step))
    if not isinstance(rec, dict) or rec.get("verified") is not True:
        return False
    step_dest = dest_dir / f"step_{step}"
    files_meta = rec.get("files")
    if not step_dest.is_dir() or not isinstance(files_meta, dict) or not files_meta:
        return False
    for req in _REQUIRED_ADAPTER_FILES:
        if req not in files_meta:
            return False
    for fname, meta in files_meta.items():
        fp = step_dest / fname
        if not fp.is_file():
            return False
        actual_sha, actual_sz = _sha256_and_size(fp)
        if actual_sz != int(meta["bytes"]) or actual_sha != str(meta["sha256"]):
            return False
    return True


def copy_and_verify_adapter(
    src_step_dir: Path,
    dest_dir: Path,
    *,
    step: int,
    trigger: str,
    finished_marker_present: bool,
) -> dict[str, Any]:
    """Atomically copy one broadcast LoRA adapter to ``dest_dir/step_<step>`` and verify size + SHA-256."""
    if not src_step_dir.is_dir():
        raise FileNotFoundError(f"Broadcast step dir not found: {src_step_dir}")
    # Defensive invariant: never allow copying from a checkpoints/ directory.
    if "checkpoints" in src_step_dir.parts:
        raise ValueError(
            f"Refusing to copy from checkpoints directory (18 GB DCP): {src_step_dir}"
        )

    files = _select_adapter_files(src_step_dir)
    present_names = {p.name for p in files}
    missing_req = [req for req in _REQUIRED_ADAPTER_FILES if req not in present_names]
    if missing_req:
        raise FileNotFoundError(
            f"Broadcast adapter {src_step_dir} missing required files: {missing_req}"
        )

    step_dest = dest_dir / f"step_{step}"
    step_dest.mkdir(parents=True, exist_ok=True)

    file_records: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for src_file in files:
        src_sha, src_size = _sha256_and_size(src_file)
        if src_size <= 0:
            raise ValueError(f"Refusing to persist empty adapter file: {src_file}")

        dst_file = step_dest / src_file.name
        tmp_file = step_dest / f".{src_file.name}.{os.getpid()}.part"
        try:
            with (
                src_file.open("rb", buffering=_COPY_BUF_BYTES) as fin,
                tmp_file.open("wb", buffering=_COPY_BUF_BYTES) as fout,
            ):
                shutil.copyfileobj(fin, fout, length=_COPY_BUF_BYTES)
                fout.flush()
                os.fsync(fout.fileno())
            os.replace(tmp_file, dst_file)
        finally:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)

        # Re-read destination from disk (e.g. FUSE /workspace) to verify exact byte size + SHA-256
        dst_sha, dst_size = _sha256_and_size(dst_file)
        if dst_size != src_size:
            raise OSError(
                f"Adapter copy size mismatch for step_{step}/{src_file.name}: "
                f"dst={dst_size} != src={src_size}"
            )
        if dst_sha != src_sha:
            raise OSError(
                f"Adapter copy SHA-256 mismatch for step_{step}/{src_file.name}: "
                f"dst={dst_sha} != src={src_sha}"
            )
        file_records[src_file.name] = {
            "bytes": dst_size,
            "sha256": dst_sha,
            "verified": True,
        }
        total_bytes += dst_size

    now_utc = datetime.now(UTC).isoformat()
    record: dict[str, Any] = {
        "step": int(step),
        "source_dir": str(src_step_dir),
        "dest_dir": str(step_dest),
        "trigger": trigger,
        "finished_marker_present": bool(finished_marker_present),
        "total_bytes": total_bytes,
        "files": file_records,
        "verified": True,
        "saved_utc": now_utc,
    }
    _atomic_write_json(step_dest / "adapter_checksums.json", record)

    manifest = _load_manifest(dest_dir)
    manifest["dest_dir"] = str(dest_dir)
    manifest["adapters"][str(step)] = record
    saved_steps = sorted(int(k) for k in manifest["adapters"])
    manifest["newest_saved_step"] = saved_steps[-1] if saved_steps else None
    manifest["updated_utc"] = now_utc
    _atomic_write_json(dest_dir / "adapter_manifest.json", manifest)

    # Also record a compact pointer to the newest saved adapter
    if manifest["newest_saved_step"] is not None:
        newest_rec = manifest["adapters"][str(manifest["newest_saved_step"])]
        _atomic_write_json(dest_dir / "latest_adapter.json", newest_rec)

    return record


def save_ready_target_steps(
    run_dir: Path,
    dest_dir: Path,
    *,
    target_steps: Sequence[int],
    trigger: str = "watcher",
) -> list[dict[str, Any]]:
    """Persist any ready (`.finished`) target steps not yet verified in ``dest_dir``."""
    targets = {int(s) for s in target_steps if int(s) > 0}
    if not targets:
        return []
    saved: list[dict[str, Any]] = []
    for step, src_dir, has_fin in discover_broadcast_steps(run_dir, require_finished=True):
        if step not in targets:
            continue
        if is_adapter_already_verified(dest_dir, step):
            continue
        rec = copy_and_verify_adapter(
            src_dir,
            dest_dir,
            step=step,
            trigger=trigger,
            finished_marker_present=has_fin,
        )
        saved.append(rec)
    return saved


def save_newest_available_adapter(
    run_dir: Path,
    dest_dir: Path,
    *,
    target_steps: Sequence[int] = (),
    trigger: str = "watchdog",
) -> dict[str, Any]:
    """Persist any unsaved ready target steps AND the newest available broadcast adapter.

    Used on watchdog timeout, crash/abnormal exit, and final post-run sweep.
    Prefers the highest step with `.finished`; falls back to highest step with complete non-empty
    `adapter_model.safetensors` + `adapter_config.json` if a crash occurred before `.finished`.
    Strictly ignores `checkpoints/`.
    """
    saved_targets = save_ready_target_steps(
        run_dir,
        dest_dir,
        target_steps=target_steps,
        trigger=f"{trigger}_target",
    )

    finished_steps = discover_broadcast_steps(run_dir, require_finished=True)
    candidates = finished_steps or discover_broadcast_steps(run_dir, require_finished=False)

    newest_record: dict[str, Any] | None = None
    newest_skipped_existing = False
    if candidates:
        newest_step, newest_src, has_fin = candidates[-1]
        if is_adapter_already_verified(dest_dir, newest_step):
            newest_skipped_existing = True
            manifest = _load_manifest(dest_dir)
            newest_record = manifest["adapters"].get(str(newest_step))
        else:
            newest_record = copy_and_verify_adapter(
                newest_src,
                dest_dir,
                step=newest_step,
                trigger=trigger,
                finished_marker_present=has_fin,
            )

    manifest = _load_manifest(dest_dir)
    return {
        "trigger": trigger,
        "run_dir": str(run_dir),
        "dest_dir": str(dest_dir),
        "saved_targets_now": [r["step"] for r in saved_targets],
        "newest_step": newest_record["step"] if isinstance(newest_record, dict) else None,
        "newest_already_verified": newest_skipped_existing,
        "all_verified_steps": sorted(int(k) for k in (manifest.get("adapters") or {})),
    }


def verify_persisted_adapters(
    dest_dir: Path,
    *,
    required_steps: Sequence[int] = (),
) -> dict[str, Any]:
    """Verify every adapter recorded in `adapter_manifest.json` on disk (size + SHA-256)."""
    manifest_path = dest_dir / "adapter_manifest.json"
    if not manifest_path.is_file():
        return {
            "passed": False,
            "error": f"Missing manifest: {manifest_path}",
            "verified_steps": [],
            "missing_required_steps": sorted(int(s) for s in required_steps),
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    adapters = manifest.get("adapters") or {}
    verified_steps: list[int] = []
    errors: list[str] = []

    for step_key, rec in sorted(adapters.items(), key=lambda kv: int(kv[0])):
        step = int(step_key)
        step_dir = dest_dir / f"step_{step}"
        if not step_dir.is_dir():
            errors.append(f"Missing directory: {step_dir}")
            continue
        files_meta = rec.get("files") or {}
        step_ok = True
        for req in _REQUIRED_ADAPTER_FILES:
            if req not in files_meta:
                errors.append(f"step_{step}: missing required file {req} in manifest")
                step_ok = False
        for fname, meta in files_meta.items():
            fp = step_dir / fname
            if not fp.is_file():
                errors.append(f"step_{step}: missing file on disk: {fp}")
                step_ok = False
                continue
            actual_sha, actual_sz = _sha256_and_size(fp)
            if actual_sz != int(meta["bytes"]):
                errors.append(
                    f"step_{step}/{fname}: size mismatch {actual_sz} != {meta['bytes']}"
                )
                step_ok = False
            if actual_sha != str(meta["sha256"]):
                errors.append(
                    f"step_{step}/{fname}: sha256 mismatch {actual_sha} != {meta['sha256']}"
                )
                step_ok = False
        if step_ok:
            verified_steps.append(step)

    missing_required = sorted({int(s) for s in required_steps} - set(verified_steps))
    if missing_required:
        errors.append(f"Missing required verified steps: {missing_required}")

    return {
        "passed": len(errors) == 0 and len(verified_steps) > 0,
        "dest_dir": str(dest_dir),
        "verified_steps": verified_steps,
        "missing_required_steps": missing_required,
        "errors": errors,
    }


def watch_and_persist_targets(
    run_dir: Path,
    dest_dir: Path,
    *,
    target_steps: Sequence[int],
    poll_interval_s: float = 1.0,
    max_wait_s: float | None = None,
) -> dict[str, Any]:
    """Poll `<run_dir>/broadcasts/step_*` and persist each target step immediately upon `.finished`."""
    targets = parse_step_list(target_steps)
    target_set = set(targets)
    done: set[int] = {s for s in targets if is_adapter_already_verified(dest_dir, s)}
    t0 = time.monotonic()

    while target_set and not target_set.issubset(done):
        try:
            newly_saved = save_ready_target_steps(
                run_dir,
                dest_dir,
                target_steps=sorted(target_set - done),
                trigger="watcher_target",
            )
            for rec in newly_saved:
                step = int(rec["step"])
                done.add(step)
                model_meta = rec["files"]["adapter_model.safetensors"]
                print(
                    f"[ADAPTER-WATCH] Saved & verified step_{step} -> {rec['dest_dir']} "
                    f"(adapter_model.safetensors={model_meta['bytes']:,} bytes, "
                    f"sha256={model_meta['sha256'][:16]}...)",
                    flush=True,
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[ADAPTER-WATCH] WARNING transient save error: {exc}", file=sys.stderr, flush=True)

        if target_set.issubset(done):
            break
        if max_wait_s is not None and (time.monotonic() - t0) >= max_wait_s:
            break
        time.sleep(max(0.05, poll_interval_s))

    return {
        "target_steps": targets,
        "verified_target_steps": sorted(done),
        "all_targets_saved": target_set.issubset(done),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Persist compact GRPO LoRA broadcast adapters from /dev/shm to /workspace with SHA-256 verification."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_watch = sub.add_parser("watch", help="Watch broadcasts/ and save target steps as soon as .finished appears.")
    p_watch.add_argument("--run-dir", type=Path, required=True)
    p_watch.add_argument("--dest-dir", type=Path, required=True)
    p_watch.add_argument("--target-steps", type=str, required=True, help="Comma-separated steps, e.g. 10,20,30")
    p_watch.add_argument("--poll-interval", type=float, default=1.0)
    p_watch.add_argument("--max-wait-seconds", type=float, default=None)

    p_newest = sub.add_parser(
        "save-newest",
        help="Persist any unsaved target steps + newest available broadcast adapter (watchdog/crash/final path).",
    )
    p_newest.add_argument("--run-dir", type=Path, required=True)
    p_newest.add_argument("--dest-dir", type=Path, required=True)
    p_newest.add_argument("--target-steps", type=str, default="")
    p_newest.add_argument("--trigger", type=str, default="final")

    p_ver = sub.add_parser("verify", help="Verify persisted adapters on disk against adapter_manifest.json.")
    p_ver.add_argument("--dest-dir", type=Path, required=True)
    p_ver.add_argument("--required-steps", type=str, default="")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "watch":
        res = watch_and_persist_targets(
            args.run_dir,
            args.dest_dir,
            target_steps=parse_step_list(args.target_steps),
            poll_interval_s=args.poll_interval,
            max_wait_s=args.max_wait_seconds,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["all_targets_saved"] else 1
    if args.cmd == "save-newest":
        res = save_newest_available_adapter(
            args.run_dir,
            args.dest_dir,
            target_steps=parse_step_list(args.target_steps),
            trigger=args.trigger,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_persisted_adapters(
            args.dest_dir,
            required_steps=parse_step_list(args.required_steps),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
