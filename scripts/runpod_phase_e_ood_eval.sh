#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase E) — Final Report-Only `ood_test` Evaluation Runner (1x H100 80GB)
#
# Based on `scripts/runpod_phase_d_pilot_eval.sh`, on branch `stage3-phase34`:
#   - REPORT-ONLY: no pass/fail gate; no training, tuning, checkpoint selection, or reruns.
#   - Evaluates `ood_test` seeds `200000..200119` (`120 x 4 = 480` rollouts per model; `1,440` total)
#     on three models with evaluation settings identical to the Phase D pilot eval:
#       1. Server 1 (`vllm==0.35.0` with `--enable-lora` on `/workspace/merged/sft_v3_step160_bf16`,
#          unmerged GRPO step 30 LoRA adapter):
#            a) `sft_v3_step160`
#            b) `grpo_step30` (`grpo_step30_lora`)
#          Stop Server 1 cleanly and release GPU memory.
#       2. Server 2 (base LAST, on its own standalone `vllm==0.35.0` server):
#            c) `Qwen/Qwen3.5-9B` pinned to exact Phase B baseline revision
#               `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (`checkpoint_label=base`).
#          Stop Server 2 cleanly.
#   - Preflight fails in < 60s BEFORE any install if GitHub login, HF base-model download access,
#     GPU/driver/CUDA, disk space, merged v3 model/parity, or GRPO step 30 adapter SHA-256 is wrong.
#   - Keeps time cap (`MAX_RUNTIME_SECONDS=12600`, 3.5h), recursive process-group watchdog calling
#     `runpodctl stop pod` directly, `AUTO_STOP_POD=1`, single-instance `flock` lock, resumable
#     `.checkpoint.jsonl` partial results on `/workspace`, fixed `_find_json` (`|| true`),
#     pre-committed report-only Markdown+JSON report (`scripts/eval_phase_e_ood_report.py`),
#     auto-shards any compressed trajectory >= 9.5 MB into `< 10 MB` `.json.gz` parts,
#     and asserts every staged upload file in `${UPLOAD_DIR}` is strictly `< 10 MB`.
#
# DO NOT LAUNCH until reviewed and explicitly approved.

set -euo pipefail

T_SCRIPT_START="$(date +%s)"

# Pinned revisions & invariants
REPO_COMMIT="${REPO_COMMIT:-}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
EXPECTED_COSMREG_VERSION="${EXPECTED_COSMREG_VERSION:-0.2.5}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

# Base Qwen/Qwen3.5-9B exact Phase B baseline revision
BASE_MODEL_REPO="${BASE_MODEL_REPO:-Qwen/Qwen3.5-9B}"
BASE_MODEL_REVISION="${BASE_MODEL_REVISION:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
BASE_HF_SERVED_NAME="${BASE_HF_SERVED_NAME:-Qwen/Qwen3.5-9B}"
HF_PREFLIGHT_URL="${HF_PREFLIGHT_URL:-https://huggingface.co/${BASE_MODEL_REPO}/resolve/${BASE_MODEL_REVISION}/config.json}"

# Target evaluation split (production default: ood_test 200000..200119, k=4)
EVAL_SPLIT="${EVAL_SPLIT:-ood_test}"
EVAL_SEED_START="${EVAL_SEED_START:-200000}"
EVAL_COUNT="${EVAL_COUNT:-120}"
ROLLOUTS="${ROLLOUTS:-4}"

# Workspace & model/adapter paths
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
ROOT_DISK_PATH="${ROOT_DISK_PATH:-/root}"
SHM_DISK_PATH="${SHM_DISK_PATH:-/dev/shm}"
MODEL_DIR="${MODEL_DIR:-${WORKSPACE_ROOT}/merged/sft_v3_step160_bf16}"
ADAPTER_ROOT="${ADAPTER_ROOT:-${WORKSPACE_ROOT}/adapters/cosmreg-v025-grpo-qwen35-9b-lora-pilot30}"
ADAPTER_STEP="${ADAPTER_STEP:-30}"
ADAPTER_DIR="${ADAPTER_DIR:-${ADAPTER_ROOT}/step_${ADAPTER_STEP}}"
EXPECTED_ADAPTER_SHA256="${EXPECTED_ADAPTER_SHA256:-44e1d860ac70f0ad6e0f3572b8e3c24d49551dcf720131b39f81f275c2b1007e}"
EXPECTED_ADAPTER_BYTES="${EXPECTED_ADAPTER_BYTES:-346293744}"

V3_SERVED_NAME="${V3_SERVED_NAME:-sft_v3_step160}"
LORA_SERVED_NAME="${LORA_SERVED_NAME:-grpo_step${ADAPTER_STEP}}"

OUT_ROOT="${OUT_ROOT:-${WORKSPACE_ROOT}/results/stage3/phase_e_ood_test_eval}"
UPLOAD_DIR="${UPLOAD_DIR:-${WORKSPACE_ROOT}/phase_e_ood_test_upload}"
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG_1="${VLLM_LOG_1:-/tmp/vllm_phase_e_server1_v3_grpo.log}"
VLLM_LOG_2="${VLLM_LOG_2:-/tmp/vllm_phase_e_server2_base.log}"
LOCK_FILE="${LOCK_FILE:-/tmp/phase_e_ood_eval.lock}"

# Eval settings — strictly identical to Phase D pilot eval
CONCURRENCY="${CONCURRENCY:-16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
MAX_TURNS="${MAX_TURNS:-28}"
MAX_TOOL_CALLS="${MAX_TOOL_CALLS:-55}"

# Budget, preflight & safety caps
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-12600}"   # 3.5h hard cap (~$14-$15.40 on 1x H100; ~1h buffer over ~2.15-2.5h expected)
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
STAGE_MODEL_LOCAL="${STAGE_MODEL_LOCAL:-1}"
PREFLIGHT_NET_TIMEOUT_S="${PREFLIGHT_NET_TIMEOUT_S:-20}"
GITHUB_AUTH_PREFLIGHT_URL="${GITHUB_AUTH_PREFLIGHT_URL:-https://api.github.com/user}"
REQUIRE_GITHUB_AUTH="${REQUIRE_GITHUB_AUTH:-0}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
MIN_CUDA_MAJOR="${MIN_CUDA_MAJOR:-13}"
REQUIRE_H100="${REQUIRE_H100:-1}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-40}"
MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-20}"
MIN_SHM_FREE_GB="${MIN_SHM_FREE_GB:-25}"
MAX_UPLOAD_FILE_BYTES="${MAX_UPLOAD_FILE_BYTES:-10000000}"  # strict < 10 MB per file
STAGE_MAX_BYTES="${STAGE_MAX_BYTES:-9500000}"               # auto-shard threshold (< 10 MB with headroom)

# Operational / test knobs (production defaults keep full RunPod behavior)
VLLM_READY_TIMEOUT_S="${VLLM_READY_TIMEOUT_S:-900}"
VLLM_POLL_INTERVAL_S="${VLLM_POLL_INTERVAL_S:-5}"
WATCHDOG_KILL_GRACE_SECONDS="${WATCHDOG_KILL_GRACE_SECONDS:-5}"
SKIP_COSMREG_SYNC="${SKIP_COSMREG_SYNC:-0}"
EVAL_PYTHON="${EVAL_PYTHON:-}"
ALLOW_DIRTY_EVAL="${ALLOW_DIRTY_EVAL:-0}"
N_BOOTSTRAP="${N_BOOTSTRAP:-10000}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv_phase_e_ood"
export UV_LINK_MODE="copy"
export XDG_CACHE_HOME="/root/.cache"
export HF_HOME

VLLM_PID=""
WATCHDOG_PID=""
CLEANUP_RAN=0
LOCAL_STAGED_MODEL_DIR=""
LOCAL_STAGED_ADAPTER_DIR=""

_find_json() {
  local dir="$1"
  ls "${dir}"/*.json.gz "${dir}"/*.json 2>/dev/null | head -n 1 || true
}

stop_vllm_server() {
  if [[ -z "${VLLM_PID}" ]]; then
    return 0
  fi
  local pid="${VLLM_PID}"
  VLLM_PID=""
  _kill_vllm_tree() {
    local sig="$1"
    local parent="$2"
    local child
    for child in $(ps -o pid= --ppid "${parent}" 2>/dev/null || true); do
      _kill_vllm_tree "${sig}" "${child}"
      kill "-${sig}" "${child}" 2>/dev/null || true
    done
  }
  if kill -0 "${pid}" 2>/dev/null; then
    _kill_vllm_tree TERM "${pid}"
    kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "${pid}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "${pid}" 2>/dev/null; then
      _kill_vllm_tree KILL "${pid}"
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    wait "${pid}" 2>/dev/null || true
  fi
  # Ensure TCP port is released before launching Server 2
  for _ in $(seq 1 15); do
    if ! curl -sf --max-time 1 "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
}

snapshot_partial_progress() {
  local trigger="${1:-exit}"
  mkdir -p "${UPLOAD_DIR}" 2>/dev/null || true
  python3 - "${OUT_ROOT}" "${UPLOAD_DIR}/partial_progress.json" "${trigger}" "${EVAL_SPLIT}" "${EVAL_SEED_START}" "${EVAL_COUNT}" "${ROLLOUTS}" "${T_SCRIPT_START}" <<'PYEOF' 2>/dev/null || true
import json, sys, time
from pathlib import Path

out_root = Path(sys.argv[1])
dst = Path(sys.argv[2])
trigger, split, seed_start, count, rollouts, t_start = (
    sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
)
target_rollouts = count * rollouts
models = {}
for sub in ("v3_ood_k4", "grpo_step30_ood_k4", "base_ood_k4"):
    d = out_root / sub
    ckpt_lines = 0
    ckpt_files = sorted(d.glob("*.checkpoint.jsonl")) if d.is_dir() else []
    if ckpt_files:
        ckpt_lines = sum(1 for ln in ckpt_files[-1].read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    final_files = sorted(p.name for p in d.glob("*.json") if not p.name.endswith(".checkpoint.jsonl")) if d.is_dir() else []
    models[sub] = {
        "checkpoint_rollouts_saved": ckpt_lines,
        "target_rollouts": target_rollouts,
        "final_json_present": bool(final_files),
        "final_json_files": final_files,
    }
payload = {
    "trigger": trigger,
    "split": split,
    "seed_start": seed_start,
    "count": count,
    "rollouts_per_seed": rollouts,
    "elapsed_seconds": max(0, int(time.time()) - t_start),
    "out_root": str(out_root),
    "models": models,
}
dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PYEOF
  if [[ -f "${VLLM_LOG_1}" ]]; then
    gzip -9 -c "${VLLM_LOG_1}" > "${UPLOAD_DIR}/vllm_server1_v3_grpo.log.gz" 2>/dev/null || true
  fi
  if [[ -f "${VLLM_LOG_2}" ]]; then
    gzip -9 -c "${VLLM_LOG_2}" > "${UPLOAD_DIR}/vllm_server2_base.log.gz" 2>/dev/null || true
  fi
}

cleanup() {
  local exit_code=$?
  if [[ "${CLEANUP_RAN}" == "1" ]]; then
    return
  fi
  CLEANUP_RAN=1
  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    local wchild
    for wchild in $(ps -o pid= --ppid "${WATCHDOG_PID}" 2>/dev/null || true); do
      kill -TERM "${wchild}" 2>/dev/null || true
    done
    kill -TERM "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  stop_vllm_server
  if [[ -d "${WORKSPACE_ROOT}" ]]; then
    snapshot_partial_progress "exit_${exit_code}"
  fi
  sync || true
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
    echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (NOT terminated). Terminate after downloading ${UPLOAD_DIR}."
  fi
  exit "${exit_code}"
}

start_watchdog() {
  if [[ "${MAX_RUNTIME_SECONDS}" -le 0 ]]; then
    return 0
  fi
  MAIN_PID="$$"
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    exec 9>&- 2>/dev/null || true
    SLEEP_PID=""
    trap '[[ -n "${SLEEP_PID}" ]] && kill -TERM "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
    sleep "${MAX_RUNTIME_SECONDS}" &
    SLEEP_PID=$!
    wait "${SLEEP_PID}" || exit 0
    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "ERROR: Phase E eval watchdog (${MAX_RUNTIME_SECONDS}s) exceeded! Killing descendants/process group, preserving resumable partial results, and stopping pod..." >&2

    _kill_descendants() {
      local sig="$1"
      local parent="$2"
      local child
      for child in $(ps -o pid= --ppid "${parent}" 2>/dev/null || true); do
        [[ "${child}" == "${WD_PID}" ]] && continue
        _kill_descendants "${sig}" "${child}"
        kill "-${sig}" "${child}" 2>/dev/null || true
      done
    }

    _kill_descendants TERM "${MAIN_PID}"
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -TERM -"${MAIN_PGID}" 2>/dev/null || true
    fi
    kill -TERM "${MAIN_PID}" 2>/dev/null || true
    sleep "${WATCHDOG_KILL_GRACE_SECONDS}"
    _kill_descendants KILL "${MAIN_PID}"

    if [[ -d "${WORKSPACE_ROOT}" ]]; then
      snapshot_partial_progress "watchdog_timeout"
    fi
    sync || true

    if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      echo "WATCHDOG: Calling runpodctl stop pod ${RUNPOD_POD_ID} directly..." >&2
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
    fi
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -KILL -"${MAIN_PGID}" 2>/dev/null || true
    fi
  ) &
  WATCHDOG_PID=$!
}

if [[ "${RUNPOD_PHASE_E_LIB_ONLY:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
fi

trap 'echo "Received termination signal; triggering cleanup..." >&2; exit 124' TERM INT
trap cleanup EXIT

# Single-instance lock (duplicate launch exits without stopping pod)
if command -v flock >/dev/null 2>&1; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "ERROR: Another instance of runpod_phase_e_ood_eval.sh is already running (lock: ${LOCK_FILE}). Exiting duplicate without stopping pod." >&2
    AUTO_STOP_POD=0
    exit 1
  fi
fi

start_watchdog

echo "=== CosmReg-Gym Stage 3 Phase E — Final REPORT-ONLY ${EVAL_SPLIT} Evaluation ==="
echo "REPO_COMMIT=${REPO_COMMIT:-<UNSET>} | SPLIT=${EVAL_SPLIT} (${EVAL_SEED_START}..$((EVAL_SEED_START + EVAL_COUNT - 1)) x ${ROLLOUTS})"
echo "Server 1 (LoRA): ${V3_SERVED_NAME} + ${LORA_SERVED_NAME} (from ${ADAPTER_DIR}) | Server 2 (standalone, LAST): ${BASE_MODEL_REPO}@${BASE_MODEL_REVISION}"
echo "MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD} | OUT_ROOT=${OUT_ROOT} | UPLOAD_DIR=${UPLOAD_DIR}"

# ---------------------------------------------------------------------------
# [0/6] Fast Preflight (<60s): MUST fail BEFORE any install if anything is wrong
# ---------------------------------------------------------------------------
T_PRE_START="$(date +%s)"
echo "[0/6] Running fast preflight (<60s: commit SHA, Python, GitHub login, HF base revision download, GPU, disk, v3 model, GRPO adapter SHA-256)..."
PREFLIGHT_FAIL=0

# 0a. Exact pinned commit SHA
if [[ -z "${REPO_COMMIT}" || ! "${REPO_COMMIT}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
  echo "PREFLIGHT FAIL: REPO_COMMIT='${REPO_COMMIT}' must be set to an exact 7-40 hex commit SHA." >&2
  PREFLIGHT_FAIL=1
else
  echo "  Pinned commit SHA: ${REPO_COMMIT}"
fi

# 0b. Python >= 3.11 (datetime.UTC)
if ! python3 -c 'from datetime import UTC' >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: python3 does not support datetime.UTC (Python >= 3.11 required)." >&2
  PREFLIGHT_FAIL=1
fi

# 0c. GitHub login / token & repo + commit accessibility (bounded timeout)
GH_PREFLIGHT_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
if [[ -n "${GH_PREFLIGHT_TOKEN}" ]]; then
  if ! curl -fsSL --max-time "${PREFLIGHT_NET_TIMEOUT_S}" \
      -H "Authorization: Bearer ${GH_PREFLIGHT_TOKEN}" \
      -H "Accept: application/vnd.github+json" \
      "${GITHUB_AUTH_PREFLIGHT_URL}" 2>/dev/null \
      | python3 -c "import json, sys; d = json.load(sys.stdin); assert isinstance(d, dict) and d.get('login')" >/dev/null 2>&1; then
    echo "PREFLIGHT FAIL: GitHub login/token check failed against '${GITHUB_AUTH_PREFLIGHT_URL}' (invalid or expired GITHUB_TOKEN/GH_TOKEN)." >&2
    PREFLIGHT_FAIL=1
  else
    echo "  GitHub token auth OK (${GITHUB_AUTH_PREFLIGHT_URL})"
  fi
elif [[ "${REQUIRE_GITHUB_AUTH}" == "1" ]]; then
  if ! command -v gh >/dev/null 2>&1 || ! timeout "${PREFLIGHT_NET_TIMEOUT_S}" gh auth status >/dev/null 2>&1; then
    echo "PREFLIGHT FAIL: GitHub login required (set GITHUB_TOKEN/GH_TOKEN or run gh auth login)." >&2
    PREFLIGHT_FAIL=1
  else
    echo "  GitHub CLI auth OK"
  fi
fi

if ! GIT_TERMINAL_PROMPT=0 timeout "${PREFLIGHT_NET_TIMEOUT_S}" git ls-remote --exit-code "${COSMREG_REPO}" "refs/heads/${REPO_BRANCH}" >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: GitHub access check failed for '${COSMREG_REPO}' branch '${REPO_BRANCH}' (configure GitHub PAT / check network)." >&2
  PREFLIGHT_FAIL=1
else
  echo "  GitHub repo access OK: ${COSMREG_REPO} (${REPO_BRANCH})"
  if [[ "${REPO_COMMIT}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
    if [[ "${COSMREG_REPO}" == https://github.com/* ]]; then
      GH_SLUG="${COSMREG_REPO#https://github.com/}"
      GH_SLUG="${GH_SLUG%.git}"
      GH_RAW_ARGS=(-fsSL --max-time "${PREFLIGHT_NET_TIMEOUT_S}")
      if [[ -n "${GH_PREFLIGHT_TOKEN}" ]]; then
        GH_RAW_ARGS+=(-H "Authorization: token ${GH_PREFLIGHT_TOKEN}")
      fi
      if ! curl "${GH_RAW_ARGS[@]}" "https://raw.githubusercontent.com/${GH_SLUG}/${REPO_COMMIT}/pyproject.toml" >/dev/null 2>&1; then
        echo "PREFLIGHT FAIL: Pinned commit '${REPO_COMMIT}' not reachable on GitHub (${GH_SLUG}); verify push/PAT." >&2
        PREFLIGHT_FAIL=1
      else
        echo "  GitHub pinned commit reachable: ${GH_SLUG}@${REPO_COMMIT}"
      fi
    elif [[ "${COSMREG_REPO}" == file://* ]]; then
      LOCAL_REMOTE_DIR="${COSMREG_REPO#file://}"
      if ! git --git-dir="${LOCAL_REMOTE_DIR}" cat-file -e "${REPO_COMMIT}^{commit}" 2>/dev/null; then
        echo "PREFLIGHT FAIL: Pinned commit '${REPO_COMMIT}' not found in local remote '${LOCAL_REMOTE_DIR}'." >&2
        PREFLIGHT_FAIL=1
      fi
    fi
  fi
fi

# 0d. Hugging Face download check for exact pinned base model revision (bounded timeout)
HF_CURL_ARGS=(-fsSL --max-time "${PREFLIGHT_NET_TIMEOUT_S}")
if [[ -n "${HF_TOKEN:-}" ]]; then
  HF_CURL_ARGS+=(-H "Authorization: Bearer ${HF_TOKEN}")
else
  echo "  INFO: HF_TOKEN is unset; anonymous HF download probe will run (set HF_TOKEN to avoid shared-IP throttling)."
fi
if ! curl "${HF_CURL_ARGS[@]}" "${HF_PREFLIGHT_URL}" 2>/dev/null | python3 -c "import json, sys; d = json.load(sys.stdin); assert isinstance(d, dict) and d" >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: Hugging Face base model revision download probe failed (${HF_PREFLIGHT_URL})!" >&2
  PREFLIGHT_FAIL=1
else
  echo "  Hugging Face base revision download probe OK: ${BASE_MODEL_REPO}@${BASE_MODEL_REVISION}"
fi

# 0e. GPU visibility, driver & CUDA compatibility
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found on PATH." >&2
  PREFLIGHT_FAIL=1
else
  GPU_LINES="$(nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true)"
  GPU_COUNT="$(printf '%s\n' "${GPU_LINES}" | grep -c '[^[:space:]]' || true)"
  if [[ -z "${GPU_COUNT}" || "${GPU_COUNT}" -lt 1 ]]; then
    echo "PREFLIGHT FAIL: No GPU detected by nvidia-smi!" >&2
    PREFLIGHT_FAIL=1
  else
    echo "  Detected GPUs (${GPU_COUNT}):"
    printf '%s\n' "${GPU_LINES}" | sed 's/^/    /'
    if [[ "${REQUIRE_H100}" == "1" ]] && ! printf '%s\n' "${GPU_LINES}" | grep -qi 'H100'; then
      echo "PREFLIGHT FAIL: REQUIRE_H100=1 but no H100 GPU found in nvidia-smi output!" >&2
      PREFLIGHT_FAIL=1
    fi
    DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || true)"
    CUDA_HEADER_VER="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    DRIVER_MAJOR="${DRIVER_VER%%.*}"
    CUDA_MAJOR="${CUDA_HEADER_VER%%.*}"
    echo "  Driver: ${DRIVER_VER:-unknown} | CUDA Version: ${CUDA_HEADER_VER:-unknown}"
    if [[ -z "${DRIVER_MAJOR}" || ! "${DRIVER_MAJOR}" =~ ^[0-9]+$ || "${DRIVER_MAJOR}" -lt "${MIN_DRIVER_MAJOR}" ]]; then
      echo "PREFLIGHT FAIL: NVIDIA driver '${DRIVER_VER:-missing}' < ${MIN_DRIVER_MAJOR}." >&2
      PREFLIGHT_FAIL=1
    fi
    if [[ -z "${CUDA_MAJOR}" || ! "${CUDA_MAJOR}" =~ ^[0-9]+$ || "${CUDA_MAJOR}" -lt "${MIN_CUDA_MAJOR}" ]]; then
      echo "PREFLIGHT FAIL: CUDA Version '${CUDA_HEADER_VER:-missing}' < ${MIN_CUDA_MAJOR}.0." >&2
      PREFLIGHT_FAIL=1
    fi
  fi
fi

# 0f. Disk space on /root, /workspace, and /dev/shm
if [[ ! -d "${WORKSPACE_ROOT}" ]]; then
  echo "PREFLIGHT FAIL: WORKSPACE_ROOT '${WORKSPACE_ROOT}' does not exist!" >&2
  PREFLIGHT_FAIL=1
else
  ROOT_FREE_GB="$(df -BG --output=avail "${ROOT_DISK_PATH}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  WS_FREE_GB="$(df -BG --output=avail "${WORKSPACE_ROOT}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  SHM_FREE_GB="$(df -BG --output=avail "${SHM_DISK_PATH}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  echo "  Disk free: ${ROOT_DISK_PATH}=${ROOT_FREE_GB:-0} GiB (min ${MIN_ROOT_FREE_GB}) | ${WORKSPACE_ROOT}=${WS_FREE_GB:-0} GiB (min ${MIN_WORKSPACE_FREE_GB}) | ${SHM_DISK_PATH}=${SHM_FREE_GB:-0} GiB (min ${MIN_SHM_FREE_GB})"
  if [[ -z "${ROOT_FREE_GB}" || "${ROOT_FREE_GB}" -lt "${MIN_ROOT_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: ${ROOT_DISK_PATH} free ${ROOT_FREE_GB:-0} GiB < ${MIN_ROOT_FREE_GB} GiB!" >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${WS_FREE_GB}" || "${WS_FREE_GB}" -lt "${MIN_WORKSPACE_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: ${WORKSPACE_ROOT} free ${WS_FREE_GB:-0} GiB < ${MIN_WORKSPACE_FREE_GB} GiB!" >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ "${STAGE_MODEL_LOCAL}" == "1" && ( -z "${SHM_FREE_GB}" || "${SHM_FREE_GB}" -lt "${MIN_SHM_FREE_GB}" ) ]]; then
    echo "PREFLIGHT FAIL: ${SHM_DISK_PATH} free ${SHM_FREE_GB:-0} GiB < ${MIN_SHM_FREE_GB} GiB!" >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0g. Merged SFT v3 model + passed merge_parity_report.json
if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" || ! -f "${MODEL_DIR}/merge_parity_report.json" ]]; then
  echo "PREFLIGHT FAIL: Missing model.safetensors.index.json or merge_parity_report.json in ${MODEL_DIR}!" >&2
  PREFLIGHT_FAIL=1
else
  if ! python3 -c "
import json, sys
p = '${MODEL_DIR}/merge_parity_report.json'
r = json.loads(open(p, encoding='utf-8').read())
pg = r.get('parity_gate') or {}
if pg.get('passed') is not True:
    print(f'PREFLIGHT FAIL: {p} parity_gate.passed={pg.get(\"passed\")!r} (must be True)!', file=sys.stderr)
    sys.exit(1)
print(f'  Verified merged v3 parity report: passed=True, merged_val_loss={pg.get(\"merged_val_loss\")}')
"; then
    PREFLIGHT_FAIL=1
  fi
fi

# 0h. Trained GRPO step_30 LoRA adapter existence, exact byte size & exact SHA-256
ADAPTER_FILE="${ADAPTER_DIR}/adapter_model.safetensors"
if [[ ! -f "${ADAPTER_FILE}" || ! -f "${ADAPTER_DIR}/adapter_config.json" ]]; then
  echo "PREFLIGHT FAIL: Missing adapter_model.safetensors or adapter_config.json in ${ADAPTER_DIR}!" >&2
  PREFLIGHT_FAIL=1
else
  ACTUAL_ADAPTER_BYTES="$(stat -c%s "${ADAPTER_FILE}" 2>/dev/null || echo 0)"
  if [[ -n "${EXPECTED_ADAPTER_BYTES}" && "${ACTUAL_ADAPTER_BYTES}" != "${EXPECTED_ADAPTER_BYTES}" ]]; then
    echo "PREFLIGHT FAIL: Adapter byte size mismatch (${ACTUAL_ADAPTER_BYTES} != expected ${EXPECTED_ADAPTER_BYTES})!" >&2
    PREFLIGHT_FAIL=1
  fi
  ACTUAL_ADAPTER_SHA="$(sha256sum "${ADAPTER_FILE}" | awk '{print $1}')"
  if [[ -n "${EXPECTED_ADAPTER_SHA256}" && "${ACTUAL_ADAPTER_SHA}" != "${EXPECTED_ADAPTER_SHA256}" ]]; then
    echo "PREFLIGHT FAIL: Adapter SHA-256 mismatch (${ACTUAL_ADAPTER_SHA} != expected ${EXPECTED_ADAPTER_SHA256})!" >&2
    PREFLIGHT_FAIL=1
  else
    echo "  Verified GRPO step_${ADAPTER_STEP} adapter: bytes=${ACTUAL_ADAPTER_BYTES}, sha256=${ACTUAL_ADAPTER_SHA}"
  fi
fi

PREFLIGHT_ELAPSED_S="$(( $(date +%s) - T_PRE_START ))"
if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight FAILED in ${PREFLIGHT_ELAPSED_S}s before any install. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED in ${PREFLIGHT_ELAPSED_S}s."

mkdir -p "${OUT_ROOT}" "${UPLOAD_DIR}" "${HF_HOME}"

# ---------------------------------------------------------------------------
# [1/6] Setup cosmreg-gym @ exact REPO_COMMIT & verify manifest + cosmreg==0.2.5
# ---------------------------------------------------------------------------
echo "[1/6] Setting up cosmreg-gym (${REPO_DIR} @ ${REPO_COMMIT})..."
if [[ "${SKIP_COSMREG_SYNC}" != "1" ]] && ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}" || git -C "${REPO_DIR}" fetch origin
fi
git -C "${REPO_DIR}" fetch origin "${REPO_COMMIT}" 2>/dev/null || git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout --detach "${REPO_COMMIT}"
ACTUAL_REPO_HEAD="$(git -C "${REPO_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_REPO_HEAD}" != "${REPO_COMMIT}"* ]]; then
  echo "ERROR: cosmreg-gym HEAD '${ACTUAL_REPO_HEAD}' != pinned REPO_COMMIT '${REPO_COMMIT}'!" >&2
  exit 1
fi
echo "Verified pinned cosmreg-gym HEAD=${ACTUAL_REPO_HEAD}"

if [[ "${SKIP_COSMREG_SYNC}" != "1" ]]; then
  (cd "${REPO_DIR}" && uv sync)
  rm -rf "${UV_CACHE_DIR}"
fi

RUN_PY="${EVAL_PYTHON:-${REPO_DIR}/.venv/bin/python}"
"${RUN_PY}" -c "
import cosmreg
assert cosmreg.__version__ == '${EXPECTED_COSMREG_VERSION}', f'Expected cosmreg==${EXPECTED_COSMREG_VERSION}, got {cosmreg.__version__}'
print('Verified cosmreg benchmark version:', cosmreg.__version__)
"
if [[ -f "${ADAPTER_ROOT}/adapter_manifest.json" ]]; then
  python3 "${REPO_DIR}/scripts/persist_grpo_adapters.py" verify \
    --dest-dir "${ADAPTER_ROOT}" \
    --required-steps "${ADAPTER_STEP}"
fi

# ---------------------------------------------------------------------------
# [2/6] Ensure pinned vllm==0.35.0 & stage merged v3 + LoRA adapter locally
# ---------------------------------------------------------------------------
echo "[2/6] Ensuring pinned vllm==${VLLM_VERSION} (${VLLM_VENV}) & staging v3 + GRPO step_${ADAPTER_STEP} adapter..."
INSTALLED_VLLM=""
if [[ -x "${VLLM_VENV}/bin/python" ]]; then
  INSTALLED_VLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
fi
if [[ ! -x "${VLLM_VENV}/bin/vllm" || "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
  uv venv "${VLLM_VENV}" --python 3.12 --clear
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
  rm -rf "${UV_CACHE_DIR}"
fi

SERVED_MODEL_DIR="${MODEL_DIR}"
SERVED_ADAPTER_DIR="${ADAPTER_DIR}"
if [[ "${STAGE_MODEL_LOCAL}" == "1" ]]; then
  STAGE_BASE="${SHM_DISK_PATH}"
  LOCAL_STAGED_MODEL_DIR="${STAGE_BASE}/$(basename "${MODEL_DIR}")"
  LOCAL_STAGED_ADAPTER_DIR="${STAGE_BASE}/grpo_step${ADAPTER_STEP}_adapter"
  mkdir -p "${LOCAL_STAGED_MODEL_DIR}" "${LOCAL_STAGED_ADAPTER_DIR}"
  python3 -c "
import concurrent.futures, os, shutil
from pathlib import Path
def _stage(src_s, dst_s):
    src, dst = Path(src_s), Path(dst_s)
    files = sorted(p for p in src.iterdir() if p.is_file())
    def _cp(p):
        out = dst / p.name
        sz = p.stat().st_size
        if out.is_file() and out.stat().st_size == sz:
            return
        tmp = dst / f'.{p.name}.{os.getpid()}.part'
        try:
            with open(p, 'rb', buffering=8*1024*1024) as fin, open(tmp, 'wb', buffering=8*1024*1024) as fout:
                shutil.copyfileobj(fin, fout, length=8*1024*1024)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        assert out.stat().st_size == sz
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_cp, files))
_stage('${MODEL_DIR}', '${LOCAL_STAGED_MODEL_DIR}')
_stage('${ADAPTER_DIR}', '${LOCAL_STAGED_ADAPTER_DIR}')
print('Staged merged v3 + GRPO step_${ADAPTER_STEP} adapter cleanly.')
"
  SERVED_MODEL_DIR="${LOCAL_STAGED_MODEL_DIR}"
  SERVED_ADAPTER_DIR="${LOCAL_STAGED_ADAPTER_DIR}"
fi

# Assert exact Phase B chat_template SHA-256 on v3 merged model
V3_CHAT_TEMPLATE_SHA256="$("${VLLM_VENV}/bin/python" -c "
import hashlib
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('${SERVED_MODEL_DIR}')
sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
assert sha == '${EXPECTED_CHAT_TEMPLATE_SHA256}', f'v3 chat_template SHA mismatch: {sha}'
print(sha)
")"
echo "Verified v3 chat_template_sha256=${V3_CHAT_TEMPLATE_SHA256}"

_wait_vllm_ready() {
  local label="$1"
  local log_file="$2"
  local max_attempts=$(( (VLLM_READY_TIMEOUT_S + VLLM_POLL_INTERVAL_S - 1) / VLLM_POLL_INTERVAL_S ))
  if [[ "${max_attempts}" -lt 1 ]]; then
    max_attempts=1
  fi
  for attempt in $(seq 1 "${max_attempts}"); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM (${label}) exited unexpectedly! Last 40 log lines:" >&2
      tail -n 40 "${log_file}" >&2 || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM (${label}) READY after $((attempt * VLLM_POLL_INTERVAL_S))s!"
      return 0
    fi
    if [[ "${attempt}" -eq "${max_attempts}" ]]; then
      echo "ERROR: Timed out waiting for vLLM (${label}) after ${VLLM_READY_TIMEOUT_S}s! Last 40 log lines:" >&2
      tail -n 40 "${log_file}" >&2 || true
      exit 1
    fi
    if (( attempt % 6 == 0 )); then
      echo "  ...still starting vLLM (${label}, $((attempt * VLLM_POLL_INTERVAL_S))s elapsed; see ${log_file})"
    fi
    sleep "${VLLM_POLL_INTERVAL_S}"
  done
}

_run_one_eval() {
  local model_id="$1"
  local label="$2"
  local sub_dir="$3"
  local flags_json="$4"
  local chat_sha="$5"
  echo "=== Evaluating model=${model_id} (${label}) | split=${EVAL_SPLIT} seeds=${EVAL_SEED_START}..$((EVAL_SEED_START + EVAL_COUNT - 1)) x ${ROLLOUTS} ==="
  local extra_args=()
  if [[ "${ALLOW_DIRTY_EVAL}" == "1" ]]; then
    extra_args+=(--allow-dirty)
  fi
  (
    cd "${REPO_DIR}"
    "${RUN_PY}" scripts/eval_stage3_checkpoint.py eval \
      --provider openai \
      --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
      --model "${model_id}" \
      --checkpoint-label "${label}" \
      --split "${EVAL_SPLIT}" \
      --seed-start "${EVAL_SEED_START}" \
      --count "${EVAL_COUNT}" \
      --rollouts "${ROLLOUTS}" \
      --difficulty messy_compound \
      --regulation-mode raw_statute \
      --max-schema-retries 1 \
      --enable-thinking \
      --temperature 0.6 \
      --top-p 0.95 \
      --log-transcripts \
      --vllm-version "${VLLM_VERSION}" \
      --vllm-launch-flags "${flags_json}" \
      --chat-template-sha256 "${chat_sha}" \
      --max-tokens "${MAX_TOKENS}" \
      --max-turns "${MAX_TURNS}" \
      --max-tool-calls "${MAX_TOOL_CALLS}" \
      --concurrency "${CONCURRENCY}" \
      --resume \
      --out-dir "${OUT_ROOT}/${sub_dir}" \
      "${extra_args[@]}"
  )
}

# ---------------------------------------------------------------------------
# [3/6] Server 1: v3 merged + GRPO step 30 LoRA (enable_lora, NOT merged)
# ---------------------------------------------------------------------------
echo "[3/6] Launching Server 1 (${V3_SERVED_NAME} + ${LORA_SERVED_NAME} LoRA, unmerged)..."
VLLM_LAUNCH_FLAGS_1=(
  --host 127.0.0.1
  --port "${VLLM_PORT}"
  --served-model-name "${V3_SERVED_NAME}"
  --enable-lora
  --max-lora-rank 32
  --max-loras 2
  --lora-modules "${LORA_SERVED_NAME}=${SERVED_ADAPTER_DIR}"
  --max-model-len "${MAX_MODEL_LEN}"
  --mamba-cache-dtype float32
  --enable-prefix-caching
  --limit-mm-per-prompt '{"image": 0, "video": 0}'
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
)
VLLM_FLAGS_1_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${VLLM_LAUNCH_FLAGS_1[@]}")"

"${VLLM_VENV}/bin/vllm" serve "${SERVED_MODEL_DIR}" "${VLLM_LAUNCH_FLAGS_1[@]}" >"${VLLM_LOG_1}" 2>&1 &
VLLM_PID=$!
_wait_vllm_ready "Server 1: v3 + GRPO LoRA" "${VLLM_LOG_1}"

python3 -c "
import json, urllib.request
data = json.loads(urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/v1/models').read().decode())
ids = {m['id'] for m in data.get('data', [])}
print('Server 1 served models:', sorted(ids))
assert '${V3_SERVED_NAME}' in ids, f'Missing v3 model ${V3_SERVED_NAME} in {ids}'
assert '${LORA_SERVED_NAME}' in ids, f'Missing GRPO LoRA ${LORA_SERVED_NAME} in {ids}'
"

_run_one_eval "${V3_SERVED_NAME}" "sft_v3_step160" "v3_ood_k4" "${VLLM_FLAGS_1_JSON}" "${V3_CHAT_TEMPLATE_SHA256}"
_run_one_eval "${LORA_SERVED_NAME}" "grpo_step${ADAPTER_STEP}_lora" "grpo_step30_ood_k4" "${VLLM_FLAGS_1_JSON}" "${V3_CHAT_TEMPLATE_SHA256}"

echo "Stopping Server 1 cleanly before starting standalone Base Server 2..."
stop_vllm_server
if [[ -n "${LOCAL_STAGED_MODEL_DIR}" && "${LOCAL_STAGED_MODEL_DIR}" == "${SHM_DISK_PATH}/"* ]]; then
  rm -rf "${LOCAL_STAGED_MODEL_DIR}" "${LOCAL_STAGED_ADAPTER_DIR}" 2>/dev/null || true
fi
sleep 2

# ---------------------------------------------------------------------------
# [4/6] Server 2 (LAST, standalone): Base Qwen/Qwen3.5-9B @ exact Phase B revision
# ---------------------------------------------------------------------------
echo "[4/6] Verifying & launching standalone Server 2: ${BASE_MODEL_REPO}@${BASE_MODEL_REVISION}..."
BASE_CHAT_TEMPLATE_SHA256="$("${VLLM_VENV}/bin/python" -c "
import hashlib
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('${BASE_MODEL_REPO}', revision='${BASE_MODEL_REVISION}')
sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
assert sha == '${EXPECTED_CHAT_TEMPLATE_SHA256}', f'base chat_template SHA mismatch: {sha}'
print(sha)
")"
echo "Verified base (${BASE_MODEL_REPO}@${BASE_MODEL_REVISION}) chat_template_sha256=${BASE_CHAT_TEMPLATE_SHA256}"

VLLM_LAUNCH_FLAGS_2=(
  --host 127.0.0.1
  --port "${VLLM_PORT}"
  --revision "${BASE_MODEL_REVISION}"
  --tokenizer-revision "${BASE_MODEL_REVISION}"
  --served-model-name "${BASE_HF_SERVED_NAME}"
  --max-model-len "${MAX_MODEL_LEN}"
  --mamba-cache-dtype float32
  --enable-prefix-caching
  --limit-mm-per-prompt '{"image": 0, "video": 0}'
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
)
VLLM_FLAGS_2_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${VLLM_LAUNCH_FLAGS_2[@]}")"

"${VLLM_VENV}/bin/vllm" serve "${BASE_MODEL_REPO}" "${VLLM_LAUNCH_FLAGS_2[@]}" >"${VLLM_LOG_2}" 2>&1 &
VLLM_PID=$!
_wait_vllm_ready "Server 2: Base ${BASE_MODEL_REPO}@${BASE_MODEL_REVISION}" "${VLLM_LOG_2}"

python3 -c "
import json, urllib.request
data = json.loads(urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/v1/models').read().decode())
ids = {m['id'] for m in data.get('data', [])}
print('Server 2 served models:', sorted(ids))
assert '${BASE_HF_SERVED_NAME}' in ids, f'Missing base model ${BASE_HF_SERVED_NAME} in {ids}'
assert '${LORA_SERVED_NAME}' not in ids, f'Unexpected LoRA model on standalone base server: {ids}'
"

_run_one_eval "${BASE_HF_SERVED_NAME}" "base" "base_ood_k4" "${VLLM_FLAGS_2_JSON}" "${BASE_CHAT_TEMPLATE_SHA256}"

echo "Stopping Server 2 cleanly..."
stop_vllm_server

# ---------------------------------------------------------------------------
# [5/6] Generate Pre-Committed REPORT-ONLY Report (NO pass/fail gate)
# ---------------------------------------------------------------------------
echo "[5/6] Generating REPORT-ONLY 3-model Phase E report (Strict v0.2.4 & Fixed v0.2.5)..."
V3_JSON="$(_find_json "${OUT_ROOT}/v3_ood_k4")"
GRPO_JSON="$(_find_json "${OUT_ROOT}/grpo_step30_ood_k4")"
BASE_JSON="$(_find_json "${OUT_ROOT}/base_ood_k4")"
for pair in "v3:${V3_JSON}" "grpo:${GRPO_JSON}" "base:${BASE_JSON}"; do
  lbl="${pair%%:*}"
  fp="${pair#*:}"
  if [[ -z "${fp}" || ! -f "${fp}" ]]; then
    echo "ERROR: Missing final trajectory JSON for ${lbl} (resolved='${fp}')!" >&2
    exit 1
  fi
done

(
  cd "${REPO_DIR}"
  "${RUN_PY}" scripts/eval_phase_e_ood_report.py \
    --base-json "${BASE_JSON}" \
    --v3-json "${V3_JSON}" \
    --grpo-json "${GRPO_JSON}" \
    --split "${EVAL_SPLIT}" \
    --base-model-revision "${BASE_MODEL_REVISION}" \
    --n-bootstrap "${N_BOOTSTRAP}" \
    --out-json "${UPLOAD_DIR}/ood_test_report_only.json" \
    --out-md "${UPLOAD_DIR}/ood_test_report_only.md"
)

# ---------------------------------------------------------------------------
# [6/6] Stage Compressed Upload Artifacts & Enforce < 10 MB Per File
# ---------------------------------------------------------------------------
echo "[6/6] Staging compressed artifacts into ${UPLOAD_DIR} (auto-sharding if >= ${STAGE_MAX_BYTES} B) and enforcing < 10 MB per file..."
EFFECTIVE_STAGE_MAX_BYTES="${STAGE_MAX_BYTES}"
if [[ "${EFFECTIVE_STAGE_MAX_BYTES}" -ge "${MAX_UPLOAD_FILE_BYTES}" ]]; then
  EFFECTIVE_STAGE_MAX_BYTES="$(( MAX_UPLOAD_FILE_BYTES - 1 ))"
fi
for pair in \
  "${V3_JSON}:v3_${EVAL_SPLIT}_k${ROLLOUTS}" \
  "${GRPO_JSON}:grpo_step${ADAPTER_STEP}_${EVAL_SPLIT}_k${ROLLOUTS}" \
  "${BASE_JSON}:base_${EVAL_SPLIT}_k${ROLLOUTS}"; do
  src="${pair%%:*}"
  stem="${pair#*:}"
  (
    cd "${REPO_DIR}"
    "${RUN_PY}" scripts/eval_phase_e_ood_report.py stage-upload \
      --src "${src}" \
      --upload-dir "${UPLOAD_DIR}" \
      --stem "${stem}" \
      --max-bytes "${EFFECTIVE_STAGE_MAX_BYTES}"
  )
done
gzip -9 -c "${VLLM_LOG_1}" > "${UPLOAD_DIR}/vllm_server1_v3_grpo.log.gz" 2>/dev/null || true
gzip -9 -c "${VLLM_LOG_2}" > "${UPLOAD_DIR}/vllm_server2_base.log.gz" 2>/dev/null || true
snapshot_partial_progress "complete"

python3 - "${UPLOAD_DIR}" "${MAX_UPLOAD_FILE_BYTES}" <<'PYEOF'
import sys
from pathlib import Path

upload_dir = Path(sys.argv[1])
limit = int(sys.argv[2])
oversized = []
for p in sorted(upload_dir.iterdir()):
    if p.is_file():
        sz = p.stat().st_size
        print(f"  upload file: {p.name:42s} {sz / 1e6:6.2f} MB ({sz} B)")
        if sz >= limit:
            oversized.append((p.name, sz))
if oversized:
    print(f"ERROR: Upload files exceed {limit} bytes limit: {oversized}", file=sys.stderr)
    sys.exit(1)
print(f"Verified all upload files are strictly < {limit} bytes (< 10 MB).")
PYEOF

TOTAL_WALL_S="$(( $(date +%s) - T_SCRIPT_START ))"
echo "=== Phase E Final REPORT-ONLY ${EVAL_SPLIT} Evaluation COMPLETE in ${TOTAL_WALL_S}s (${UPLOAD_DIR}) ==="
ls -lh "${UPLOAD_DIR}"
