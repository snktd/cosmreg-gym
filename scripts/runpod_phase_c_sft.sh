#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase C) — Pinned RunPod LoRA SFT + Merge Parity + vLLM Eval Runner
#
# Key guarantees verified against PrimeIntellect-ai/prime-rl@ae84c92:
# - Preflight checks BEFORE any install/download:
#     1. nvidia-smi GPU & driver version vs. torch 2.14.0+cu130 (CUDA >= 13.0 / driver >= 580)
#     2. nvcc + gcc/g++ present (mamba-ssm builds from source during uv sync --extra train)
#     3. Free disk space on /root (>= 35 GiB) and /workspace (>= 30 GiB smoke / >= 60 GiB full)
# - Max-runtime watchdog (smoke default: 45 min / 2700s; full default: 10 hr / 36000s for ~7.4h expected)
#   that kills descendants + process group and directly calls runpodctl stop pod.
# - Step/validation ordering in prime-rl@ae84c92 (src/prime_rl/trainer/train.py:518-622):
#     * progress.step starts at 1; validation runs BEFORE that step's optimizer.step();
#       checkpoints/step_N is saved AFTER step N's optimizer.step().
#     * Therefore untrained base validation logs as "Validation | Step 1".
#     * Smoke mode (val.interval=1, ckpt.interval=1, max_steps=2):
#         - Base HF loss is hard-gated against "Validation | Step 1".
#         - Merged checkpoints/step_1 is hard-gated against "Validation | Step 2" (exact pre-step-2
#           weights == post-step-1 weights) AND against unmerged hooks (--loss-tol 0.005).
#     * Full mode (val.interval=80, ckpt.interval=80, max_steps=160):
#         - Validation | Step 80/160 reflects step 79/159 weights (pre-update), so trainer-loss
#           comparison is logged as informational only (--trainer-loss-informational); hooks-vs-merged
#           parity (--loss-tol 0.005) remains the hard gate.
# - Cleanup stops the RunPod pod (compute billing paused) and prints explicitly that the pod is
#   STOPPED, NOT terminated.
#
# Usage on a fresh RunPod 1x H100 80GB pod (CUDA 13.2 PyTorch template, Object Store at /workspace):
#   # 2-step end-to-end smoke gate (cap $3, 45-min watchdog):
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | MODE=smoke bash' > /workspace/phase_c_smoke.log 2>&1 &
#   tail -f /workspace/phase_c_smoke.log
#
#   # Full 160-step LoRA SFT + step_80 & step_160 merge parity + full val k=4 evals:
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_phase_c_sft.sh | MODE=full bash' > /workspace/phase_c_full.log 2>&1 &
#   tail -f /workspace/phase_c_full.log

set -euo pipefail

MODE="${MODE:-smoke}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?--mode requires 'smoke' or 'full'}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#--mode=}"
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1 (expected --mode smoke|full)" >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: Invalid MODE='${MODE}' (expected 'smoke' or 'full')." >&2
  exit 2
fi

# Exact pinned versions (matching Phase B & external audit requirements)
PRIME_RL_REPO="${PRIME_RL_REPO:-https://github.com/PrimeIntellect-ai/prime-rl.git}"
PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"

# Isolated directories on fast local container disk (/root); persistent outputs go under /workspace
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
RUN_ROOT="${RUN_ROOT:-/workspace/runs/stage3}"
MERGED_ROOT="${MERGED_ROOT:-/workspace/merged}"
RESULTS_ROOT="${RESULTS_ROOT:-/workspace/results/stage3}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_phase_c.log}"
CONCURRENCY="${CONCURRENCY:-12}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
TRAINER_LOSS_TOL="${TRAINER_LOSS_TOL:-0.01}"
LOSS_TOL="${LOSS_TOL:-0.005}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

# Preflight & watchdog thresholds
# Full-run measured wall-clock budget (1x H100 80GB, compile="None"):
#   ~0.17h installs + ~3.11h (160 steps @ 64 s/step + 3 vals + 2 FUSE ckpt saves)
#   + ~0.53h (2x merge & 50-row HF parity @ 16 min each)
#   + ~3.58h (2x vLLM startup + 2x 480-rollout val k=4 eval @ Phase B 1.63h/eval [mean_latency=146.59s, conc=12])
#   = ~7.4h expected (~8.0h with tail) -> 7h (25200s) would clip step_160 eval; 10h (36000s) gives safe headroom.
MIN_CUDA_MAJOR="${MIN_CUDA_MAJOR:-13}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-50}"
if [[ "${MODE}" == "smoke" ]]; then
  MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-30}"
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-2700}"   # 45 minutes hard watchdog for smoke
else
  MIN_WORKSPACE_FREE_GB="${MIN_WORKSPACE_FREE_GB:-60}"
  MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-36000}"  # 10 hours hard watchdog for full (~7.4h expected)
fi

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv"
export UV_LINK_MODE="copy"
export HF_HOME

VLLM_PID=""
VRAM_MON_PID=""
WATCHDOG_PID=""
VRAM_LOG="/tmp/phase_c_vram_peak.log"
CLEANUP_RAN=0

cleanup() {
  local exit_code=$?
  if [[ "${CLEANUP_RAN}" == "1" ]]; then
    return
  fi
  CLEANUP_RAN=1

  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill -TERM "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
    kill "${VRAM_MON_PID}" 2>/dev/null || true
    wait "${VRAM_MON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    if command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
      echo "           After retrieving your logs/results, click TERMINATE in the RunPod console to release storage."
    else
      echo "WARNING: runpodctl not found; please STOP/TERMINATE pod ${RUNPOD_POD_ID} manually!" >&2
    fi
  else
    echo "NOTE: AUTO_STOP_POD=${AUTO_STOP_POD} (RUNPOD_POD_ID='${RUNPOD_POD_ID:-unset}'). Remember to stop/terminate the pod manually."
  fi
  exit "${exit_code}"
}
trap 'echo "Received termination signal; triggering cleanup..." >&2; exit 124' TERM INT
trap cleanup EXIT

# Launch max-runtime watchdog immediately so even a hung foreground trainer/eval cannot burn idle GPU hours.
# Bash defers TERM traps until foreground commands exit, so the watchdog directly kills descendants +
# the process group and calls runpodctl stop pod itself.
if [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
  MAIN_PID="$$"
  MAIN_PGID="$(ps -o pgid= -p "${MAIN_PID}" 2>/dev/null | tr -d ' ' || true)"
  (
    sleep "${MAX_RUNTIME_SECONDS}" &
    SLEEP_PID=$!
    trap 'kill -TERM "${SLEEP_PID}" 2>/dev/null || true; exit 0' TERM INT
    wait "${SLEEP_PID}" || exit 0

    trap '' TERM INT HUP
    WD_PID="${BASHPID}"
    echo "ERROR: Max-runtime watchdog (${MAX_RUNTIME_SECONDS}s) exceeded! Killing process group and stopping pod..." >&2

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
    sleep 5
    _kill_descendants KILL "${MAIN_PID}"

    if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      echo "WATCHDOG: Calling runpodctl stop pod ${RUNPOD_POD_ID} directly..." >&2
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
      echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated." >&2
    fi

    kill -KILL "${MAIN_PID}" 2>/dev/null || true
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -KILL -"${MAIN_PGID}" 2>/dev/null || true
    fi
  ) &
  WATCHDOG_PID=$!
fi

echo "=== CosmReg-Gym Stage 3 Phase C Runner (mode=${MODE}) ==="
echo "cosmreg-gym branch=${REPO_BRANCH} | prime-rl commit=${PRIME_RL_COMMIT} | vLLM==${VLLM_VERSION}"
echo "HF_HOME=${HF_HOME} | RUN_ROOT=${RUN_ROOT} | MERGED_ROOT=${MERGED_ROOT} | MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS}s | AUTO_STOP_POD=${AUTO_STOP_POD}"

# ---------------------------------------------------------------------------
# [0/7] Preflight checks BEFORE any install, clone, or model download
# ---------------------------------------------------------------------------
echo "[0/7] Running preflight checks (driver/CUDA 13.0, nvcc, gcc/g++, free disk on /root & /workspace)..."
PREFLIGHT_FAIL=0

# 0a. nvidia-smi driver version vs. torch 2.14.0+cu130
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvidia-smi not found on PATH." >&2
  PREFLIGHT_FAIL=1
else
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 || true)"
  CUDA_HEADER_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
  echo "  GPU: ${GPU_NAME:-unknown} | Driver: ${DRIVER_VER:-unknown} | nvidia-smi CUDA Version: ${CUDA_HEADER_VER:-unknown}"
  DRIVER_MAJOR="${DRIVER_VER%%.*}"
  CUDA_MAJOR="${CUDA_HEADER_VER%%.*}"
  if [[ -z "${DRIVER_MAJOR}" || ! "${DRIVER_MAJOR}" =~ ^[0-9]+$ || "${DRIVER_MAJOR}" -lt "${MIN_DRIVER_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: NVIDIA driver '${DRIVER_VER:-missing}' is below ${MIN_DRIVER_MAJOR}.x required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${CUDA_MAJOR}" || ! "${CUDA_MAJOR}" =~ ^[0-9]+$ || "${CUDA_MAJOR}" -lt "${MIN_CUDA_MAJOR}" ]]; then
    echo "PREFLIGHT FAIL: nvidia-smi CUDA Version '${CUDA_HEADER_VER:-missing}' is below ${MIN_CUDA_MAJOR}.0 required for torch 2.14.0+cu130." >&2
    PREFLIGHT_FAIL=1
  fi
fi

# 0b. nvcc + gcc + g++ (mamba-ssm builds from source in uv sync --extra train)
if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: nvcc not found (required to build mamba-ssm from source). Use a CUDA toolkit image (e.g. CUDA 13.2 devel/PyTorch)." >&2
  PREFLIGHT_FAIL=1
else
  NVCC_VER="$(nvcc --version | tail -n 1 || true)"
  echo "  nvcc: $(command -v nvcc) (${NVCC_VER})"
fi

if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  echo "PREFLIGHT FAIL: gcc/g++ not found (required to build mamba-ssm from source)." >&2
  PREFLIGHT_FAIL=1
else
  echo "  gcc:  $(gcc --version | head -n 1)"
fi

# 0c. Free disk space on /root and /workspace
if [[ ! -d "/workspace" ]]; then
  echo "PREFLIGHT FAIL: /workspace directory does not exist (mount your RunPod volume/object store at /workspace)." >&2
  PREFLIGHT_FAIL=1
else
  ROOT_FREE_GB="$(df -BG --output=avail /root | tail -n 1 | tr -dc '0-9')"
  WS_FREE_GB="$(df -BG --output=avail /workspace | tail -n 1 | tr -dc '0-9')"
  echo "  Disk free: /root=${ROOT_FREE_GB:-0} GiB (min ${MIN_ROOT_FREE_GB} GiB) | /workspace=${WS_FREE_GB:-0} GiB (min ${MIN_WORKSPACE_FREE_GB} GiB)"
  if [[ -z "${ROOT_FREE_GB}" || "${ROOT_FREE_GB}" -lt "${MIN_ROOT_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /root has ${ROOT_FREE_GB:-0} GiB free (< ${MIN_ROOT_FREE_GB} GiB required for HF cache + isolated venvs; set RunPod Container Disk >= 60 GB)." >&2
    PREFLIGHT_FAIL=1
  fi
  if [[ -z "${WS_FREE_GB}" || "${WS_FREE_GB}" -lt "${MIN_WORKSPACE_FREE_GB}" ]]; then
    echo "PREFLIGHT FAIL: /workspace has ${WS_FREE_GB:-0} GiB free (< ${MIN_WORKSPACE_FREE_GB} GiB required for checkpoints + merged weights)." >&2
    PREFLIGHT_FAIL=1
  fi
fi

if [[ "${PREFLIGHT_FAIL}" != "0" ]]; then
  echo "ERROR: Preflight failed before installing any packages. Aborting cleanly." >&2
  exit 1
fi
echo "Preflight PASSED."

mkdir -p "${HF_HOME}" "${RUN_ROOT}" "${MERGED_ROOT}" "${RESULTS_ROOT}"

# ---------------------------------------------------------------------------
# [1/7] Ensure uv & CosmReg-Gym isolated environment (/root/cosmreg-gym)
# ---------------------------------------------------------------------------
echo "[1/7] Setting up uv & CosmReg-Gym (${REPO_DIR} @ ${REPO_BRANCH})..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
  git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  git -C "${REPO_DIR}" reset --hard "origin/${REPO_BRANCH}"
fi

(
  cd "${REPO_DIR}"
  uv sync
)
rm -rf "${UV_CACHE_DIR}"

# ---------------------------------------------------------------------------
# [2/7] Regenerate Qwen3.5 SFT + held-out val50 dataset with SHA-256 gate
# ---------------------------------------------------------------------------
echo "[2/7] Exporting & SHA-256 verifying Qwen3.5 SFT dataset..."
(
  cd "${REPO_DIR}"
  uv run python scripts/export_stage3_sft_qwen35.py \
    --out-dir data_rl/stage3/sft_qwen35_reasoning \
    --verify-expected-sha256
)

# ---------------------------------------------------------------------------
# [3/7] Install prime-rl pinned to exact commit ae84c92 in isolated venv
# ---------------------------------------------------------------------------
echo "[3/7] Setting up isolated prime-rl (${PRIME_RL_DIR} @ ${PRIME_RL_COMMIT})..."
if [[ ! -d "${PRIME_RL_DIR}/.git" ]]; then
  git clone "${PRIME_RL_REPO}" "${PRIME_RL_DIR}"
fi
git -C "${PRIME_RL_DIR}" fetch --all --tags
git -C "${PRIME_RL_DIR}" checkout "${PRIME_RL_COMMIT}"

ACTUAL_PRIME_HEAD="$(git -C "${PRIME_RL_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_PRIME_HEAD}" != "${PRIME_RL_COMMIT}"* ]]; then
  echo "ERROR: prime-rl HEAD '${ACTUAL_PRIME_HEAD}' does not match pinned commit '${PRIME_RL_COMMIT}'!" >&2
  exit 1
fi
echo "Verified prime-rl HEAD=${ACTUAL_PRIME_HEAD}"

# Rewrite SSH submodule URLs to HTTPS so fresh pods without GitHub SSH keys initialize cleanly
(
  cd "${PRIME_RL_DIR}"
  GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" \
  GIT_CONFIG_VALUE_0="git@github.com:" \
  git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
  uv sync --extra train --extra flash-attn-3 --extra flash-attn
)
rm -rf "${UV_CACHE_DIR}"

# Sanity-verify isolated prime-rl venv imports (torch, transformers, safetensors, datasets, renderers)
"${PRIME_RL_DIR}/.venv/bin/python" -c "import torch, transformers, safetensors, datasets, renderers, prime_rl; print('prime-rl venv OK:', torch.__version__, transformers.__version__)"

# ---------------------------------------------------------------------------
# [4/7] Prepare isolated vLLM==0.35.0 venv (/root/vllm-env)
# ---------------------------------------------------------------------------
echo "[4/7] Ensuring isolated vLLM==${VLLM_VERSION} venv (${VLLM_VENV})..."
if [[ ! -x "${VLLM_VENV}/bin/vllm" ]]; then
  uv venv --python 3.12 "${VLLM_VENV}"
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
else
  INSTALLED_VLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)')"
  if [[ "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
    uv pip install --python "${VLLM_VENV}/bin/python" --force-reinstall "vllm==${VLLM_VERSION}"
  fi
fi
rm -rf "${UV_CACHE_DIR}"
echo "Free disk on /root before model download: $(df -h /root | tail -n 1)"

# ---------------------------------------------------------------------------
# [5/7] Run LoRA SFT (smoke=2 steps | full=160 steps) + monitor peak VRAM
# ---------------------------------------------------------------------------
RUN_STAMP="$(date -u +%Y%m%d_%H%M%S)"
SFT_EXTRA_ARGS=()
if [[ "${MODE}" == "smoke" ]]; then
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml"
  # Unique timestamped run name prevents FileExistsError against prior /workspace smoke attempts
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-sft-qwen35-9b-lora-smoke2-${RUN_STAMP}}"
  # In smoke mode (val.interval=1, ckpt.interval=1, max_steps=2):
  #   Validation | Step 1 = untrained base weights
  #   checkpoints/step_1  = weights after 1 optimizer step == Validation | Step 2 (pre-step-2)
  STEPS_TO_VERIFY=(1)
  EVAL_COUNT=5
  EVAL_ROLLOUTS=4
else
  SFT_TOML="${REPO_DIR}/configs/stage3/sft_warmstart_qwen3_5_9b_runpod_lora.toml"
  RUN_NAME="${RUN_NAME_OVERRIDE:-cosmreg-v024-sft-qwen35-9b-lora}"
  if [[ -d "${RUN_ROOT}/${RUN_NAME}" ]]; then
    if compgen -G "${RUN_ROOT}/${RUN_NAME}/checkpoints/step_*" >/dev/null 2>&1; then
      echo "Existing full run with checkpoints found at ${RUN_ROOT}/${RUN_NAME}; resuming..."
      SFT_EXTRA_ARGS+=(--resume)
    else
      echo "Existing failed/empty run dir found at ${RUN_ROOT}/${RUN_NAME} (no checkpoints); using fresh timestamped run name."
      RUN_NAME="${RUN_NAME}-${RUN_STAMP}"
    fi
  fi
  STEPS_TO_VERIFY=(80 160)
  EVAL_COUNT=120
  EVAL_ROLLOUTS=4
fi

RUN_DIR="${RESUME_RUN_DIR:-${RUN_ROOT}/${RUN_NAME}}"
SFT_LOG="${RUN_ROOT}/${RUN_NAME}_sft.log"

# Helper to find the newest attempt_N/trainer.log written during THIS run (or any attempt if RESUME_RUN_DIR is set)
latest_trainer_log() {
  local min_epoch="${1:-0}"
  "${REPO_DIR}/.venv/bin/python" -c "
import re
from pathlib import Path
logs_dir = Path('${RUN_DIR}') / 'logs'
if not logs_dir.is_dir():
    raise SystemExit(1)
cands = []
for p in logs_dir.glob('attempt_*/trainer.log'):
    st = p.stat()
    if ${min_epoch} > 0 and st.st_mtime + 2 < ${min_epoch}:
        continue
    m = re.search(r'attempt_(\d+)$', p.parent.name)
    cands.append((int(m.group(1)) if m else 0, st.st_mtime, str(p)))
if not cands:
    raise SystemExit(1)
cands.sort()
print(cands[-1][2])
"
}

if [[ -n "${RESUME_RUN_DIR:-}" ]]; then
  echo "[5/7] RESUME_RUN_DIR set (${RUN_DIR}); skipping SFT training and resuming at merge parity + vLLM eval..."
  if [[ ! -d "${RUN_DIR}" ]]; then
    echo "ERROR: RESUME_RUN_DIR='${RUN_DIR}' does not exist!" >&2
    exit 1
  fi
  TRAINER_LOG_FILE="$(latest_trainer_log 0 2>/dev/null || true)"
else
  echo "[5/7] Launching prime-rl SFT (${SFT_TOML}, run.name=${RUN_NAME}) -> log: ${SFT_LOG}..."
  SFT_START_EPOCH="$(date +%s)"
  rm -f "${VRAM_LOG}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits >> "${VRAM_LOG}" 2>/dev/null || true
        sleep 2
      done
    ) &
    VRAM_MON_PID=$!
  fi

  SFT_RC=0
  (
    cd "${PRIME_RL_DIR}"
    export VIRTUAL_ENV="${PRIME_RL_DIR}/.venv"
    export PATH="${PRIME_RL_DIR}/.venv/bin:${PATH}"
    RESOLVED_TORCHRUN="$(command -v torchrun)"
    echo "Verified torchrun binary: ${RESOLVED_TORCHRUN}"
    if [[ "${RESOLVED_TORCHRUN}" != "${PRIME_RL_DIR}/.venv/bin/torchrun" ]]; then
      echo "ERROR: torchrun resolved to '${RESOLVED_TORCHRUN}', expected '${PRIME_RL_DIR}/.venv/bin/torchrun'!" >&2
      exit 1
    fi
    set +e
    "${PRIME_RL_DIR}/.venv/bin/sft" @ "${SFT_TOML}" --run.name "${RUN_NAME}" ${SFT_EXTRA_ARGS[@]+"${SFT_EXTRA_ARGS[@]}"} 2>&1 | tee "${SFT_LOG}"
    exit "${PIPESTATUS[0]}"
  ) || SFT_RC=$?

  if [[ -n "${VRAM_MON_PID}" ]] && kill -0 "${VRAM_MON_PID}" 2>/dev/null; then
    kill "${VRAM_MON_PID}" 2>/dev/null || true
    wait "${VRAM_MON_PID}" 2>/dev/null || true
    VRAM_MON_PID=""
  fi

  TRAINER_LOG_FILE="$(latest_trainer_log "${SFT_START_EPOCH}" 2>/dev/null || true)"
  if [[ -n "${TRAINER_LOG_FILE}" && -f "${TRAINER_LOG_FILE}" ]]; then
    echo "=== Latest prime-rl trainer.log (${TRAINER_LOG_FILE}) ==="
    if [[ "${SFT_RC}" != "0" ]]; then
      tail -n 120 "${TRAINER_LOG_FILE}" || true
    else
      grep -E "Validation \| Step|Step [0-9]+ \||Peak Mem\.|Saving checkpoint|ERROR|Traceback" "${TRAINER_LOG_FILE}" | tail -n 60 || true
    fi
  fi

  if [[ "${SFT_RC}" != "0" ]]; then
    echo "ERROR: prime-rl SFT exited with code ${SFT_RC}." >&2
    exit "${SFT_RC}"
  fi

  if [[ -f "${VRAM_LOG}" ]]; then
    "${REPO_DIR}/.venv/bin/python" -c "
from pathlib import Path
rows = [ln.strip().split(',') for ln in Path('${VRAM_LOG}').read_text().splitlines() if ',' in ln]
if rows:
    peak = max(int(r[0].strip()) for r in rows)
    tot = int(rows[0][1].strip())
    print(f'Peak GPU VRAM observed during SFT: {peak/1024:.2f} GiB / {tot/1024:.2f} GiB ({peak} MiB)')
"
  fi
fi

# Extract trainer-logged validation losses cleanly (stripping ANSI escapes).
# prime-rl@ae84c92 writes trainer logs into logs/attempt_N/trainer.log, starts at Step 1, and
# validates BEFORE that step's optimizer.step():
#   - Untrained base loss logs as "Validation | Step 1 | Loss <X>"
#   - Post-step-1 weights (checkpoints/step_1) log as "Validation | Step 2 | Loss <X>"
extract_trainer_val_loss() {
  local step_num="$1"
  "${REPO_DIR}/.venv/bin/python" -c "
import re, sys
from pathlib import Path
candidates = []
if '${TRAINER_LOG_FILE}':
    candidates.append(Path('${TRAINER_LOG_FILE}'))
candidates.append(Path('${SFT_LOG}'))
for path in candidates:
    if not path.is_file():
        continue
    text = path.read_text(encoding='utf-8', errors='replace')
    clean = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
    matches = re.findall(r'Validation\s*\|\s*Step\s+${step_num}\s*\|\s*Loss\s+([0-9]+(?:\.[0-9]+)?)', clean)
    if matches:
        print(matches[-1])
        sys.exit(0)
sys.exit(1)
"
}

VAL_LOSS_BASE="$(extract_trainer_val_loss 1)" || {
  echo "ERROR: Could not parse untrained base loss 'Validation | Step 1 | Loss <X>' from ${TRAINER_LOG_FILE:-$SFT_LOG}!" >&2
  exit 1
}
echo "Parsed trainer Step 1 (untrained base) validation loss: ${VAL_LOSS_BASE}"

# Helper to start & stop vLLM on a merged standalone HF directory
start_vllm_for_dir() {
  local model_dir="$1"
  echo "Launching vLLM==${VLLM_VERSION} for ${model_dir} (log: ${VLLM_LOG})..."
  "${VLLM_VENV}/bin/vllm" serve "${model_dir}" \
    --host 127.0.0.1 --port "${VLLM_PORT}" \
    --max-model-len 49152 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!

  local ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM READY after $((i * 5))s!"
      ready=1
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM exited unexpectedly! Last 40 log lines:" >&2
      tail -n 40 "${VLLM_LOG}" >&2 || true
      exit 1
    fi
    if (( i % 6 == 0 )); then
      echo "  ...still starting vLLM ($((i * 5))s elapsed; see ${VLLM_LOG})"
    fi
    sleep 5
  done
  if [[ "${ready}" != "1" ]]; then
    echo "ERROR: vLLM timed out after 900s! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
}

stop_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
    sleep 3
  fi
}

# ---------------------------------------------------------------------------
# [6/7] Merge & verify relative LoRA parity for ALL checkpoints BEFORE any evals
#       If step_80 or step_160 fails the relative 10% merge gate, STOP immediately
#       before spending GPU time on val evals and print merge_parity_report.json path.
# ---------------------------------------------------------------------------
for STEP in "${STEPS_TO_VERIFY[@]}"; do
  CKPT_DIR="${RUN_DIR}/checkpoints/step_${STEP}"
  MAPPING_FILE="${CKPT_DIR}/trainer/mapping.json"
  if [[ ! -f "${MAPPING_FILE}" ]]; then
    echo "ERROR: Expected LoRA mapping file not found at ${MAPPING_FILE}!" >&2
    ls -la "${CKPT_DIR}" "${CKPT_DIR}/trainer" 2>/dev/null || true
    exit 1
  fi
  echo "Verified ${MAPPING_FILE} exists."

  TRAINER_LOSS_ARGS=()
  if [[ "${MODE}" == "smoke" ]]; then
    # Smoke mode: checkpoints/step_1 matches Validation | Step 2 (pre-step-2 weights == post-step-1 weights)
    VAL_STEP_FOR_CKPT=$((STEP + 1))
    VAL_LOSS_CKPT="$(extract_trainer_val_loss "${VAL_STEP_FOR_CKPT}")" || {
      echo "ERROR: Could not parse 'Validation | Step ${VAL_STEP_FOR_CKPT} | Loss <X>' for checkpoints/step_${STEP} from ${SFT_LOG}!" >&2
      exit 1
    }
    echo "Parsed trainer Step ${VAL_STEP_FOR_CKPT} validation loss (exact match for checkpoints/step_${STEP}): ${VAL_LOSS_CKPT}"
    TRAINER_LOSS_ARGS=(
      --trainer-val-loss-step1 "${VAL_LOSS_BASE}"
      --trainer-val-loss-ckpt "${VAL_LOSS_CKPT}"
      --require-trainer-val-loss
    )
    MERGED_DIR="${MERGED_ROOT}/sft_smoke_step${STEP}_bf16"
  else
    # Full mode: Validation | Step N runs BEFORE step N's optimizer update while checkpoints/step_N is
    # saved AFTER it. Trainer-loss comparison is therefore informational only; relative 10% merge gate
    # stays the hard gate.
    VAL_LOSS_CKPT="$(extract_trainer_val_loss "${STEP}" || true)"
    TRAINER_LOSS_ARGS=(
      --trainer-val-loss-step1 "${VAL_LOSS_BASE}"
      --trainer-loss-informational
    )
    if [[ -n "${VAL_LOSS_CKPT}" ]]; then
      echo "Parsed trainer Step ${STEP} validation loss (informational; pre-update step $((STEP - 1)) weights): ${VAL_LOSS_CKPT}"
      TRAINER_LOSS_ARGS+=(--trainer-val-loss-ckpt "${VAL_LOSS_CKPT}")
    fi
    MERGED_DIR="${MERGED_ROOT}/sft_step${STEP}_bf16"
  fi

  echo "[6/7] Merging & verifying LoRA parity for step_${STEP} -> ${MERGED_DIR}..."
  rm -rf "${MERGED_DIR}"
  MERGE_RC=0
  PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/scripts" \
    "${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/merge_and_verify_lora.py" \
    --ckpt-dir "${CKPT_DIR}" \
    --base-model Qwen/Qwen3.5-9B \
    --val-jsonl "${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl" \
    --output-dir "${MERGED_DIR}" \
    --max-merge-penalty-ratio "${MAX_MERGE_PENALTY_RATIO:-0.10}" \
    --loss-tol "${LOSS_TOL}" \
    --trainer-loss-tol "${TRAINER_LOSS_TOL}" \
    --expected-transformers-version "5.22.2" \
    "${TRAINER_LOSS_ARGS[@]}" || MERGE_RC=$?

  if [[ "${MERGE_RC}" != "0" ]]; then
    echo "=========================================================================" >&2
    echo "[STOP] Relative merge parity gate FAILED at step_${STEP} (exit=${MERGE_RC})!" >&2
    echo "Stopping BEFORE any vLLM val evals. Inspect & send:" >&2
    echo "  ${MERGED_DIR}/merge_parity_report.json" >&2
    echo "=========================================================================" >&2
    exit "${MERGE_RC}"
  fi
done

# ---------------------------------------------------------------------------
# [7/7] Per-checkpoint: assert chat_template SHA + generation_config.json == base -> vLLM val eval
# ---------------------------------------------------------------------------
for STEP in "${STEPS_TO_VERIFY[@]}"; do
  if [[ "${MODE}" == "smoke" ]]; then
    MERGED_DIR="${MERGED_ROOT}/sft_smoke_step${STEP}_bf16"
    OUT_DIR="${RESULTS_ROOT}/sft_smoke_step${STEP}_val5x4"
    CKPT_LABEL="sft_smoke_step${STEP}"
  else
    MERGED_DIR="${MERGED_ROOT}/sft_step${STEP}_bf16"
    OUT_DIR="${RESULTS_ROOT}/sft_step${STEP}_val_avg4"
    CKPT_LABEL="sft_step${STEP}"
  fi
  mkdir -p "${OUT_DIR}"

  echo "[7/7] Asserting chat_template SHA-256 & generation_config.json parity with base for ${MERGED_DIR}..."
  CHAT_TPL_SHA="$(PYTHONPATH="${REPO_DIR}/scripts" "${VLLM_VENV}/bin/python" -c "
import hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer
import merge_and_verify_lora as mvl

merged_dir = Path('${MERGED_DIR}')
tok = AutoTokenizer.from_pretrained(str(merged_dir))
actual_sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
base_gen_path = mvl.resolve_base_generation_config_path('Qwen/Qwen3.5-9B')
parity = mvl.verify_serving_parity_assets(
    merged_dir=merged_dir,
    base_generation_config_path=base_gen_path,
    actual_chat_template_sha=actual_sha,
    expected_chat_template_sha='${EXPECTED_CHAT_TEMPLATE_SHA256}',
)
print('Verified serving parity assets:', json.dumps(parity), file=sys.stderr)
print(actual_sha)
")"

  echo "[7/7] Serving ${MERGED_DIR} via vLLM==${VLLM_VERSION} and evaluating val (${EVAL_COUNT} x ${EVAL_ROLLOUTS})..."
  start_vllm_for_dir "${MERGED_DIR}"

  VLLM_FLAGS_JSON="$(printf '["--host","127.0.0.1","--port","%s","--max-model-len","49152","--enable-auto-tool-choice","--tool-call-parser","qwen3_coder","--reasoning-parser","qwen3"]' "${VLLM_PORT}")"

  (
    cd "${REPO_DIR}"
    uv run python scripts/eval_stage3_checkpoint.py eval \
      --provider openai \
      --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
      --model "${MERGED_DIR}" \
      --checkpoint-label "${CKPT_LABEL}" \
      --split val \
      --difficulty messy_compound \
      --count "${EVAL_COUNT}" \
      --rollouts "${EVAL_ROLLOUTS}" \
      --enable-thinking \
      --max-tokens 8192 \
      --max-turns 28 \
      --max-tool-calls 55 \
      --concurrency "${CONCURRENCY}" \
      --vllm-version "${VLLM_VERSION}" \
      --vllm-launch-flags "${VLLM_FLAGS_JSON}" \
      --chat-template-sha256 "${CHAT_TPL_SHA}" \
      --resume \
      --out-dir "${OUT_DIR}"
  )

  # Verify recorded chat_template_sha256 in output JSON (and smoke telemetry gate in smoke mode)
  "${REPO_DIR}/.venv/bin/python" -c "
import gzip, json, sys
from pathlib import Path
cands = sorted(Path('${OUT_DIR}').glob('*.json*'))
cands = [p for p in cands if '.checkpoint.jsonl' not in p.name and (p.name.endswith('.json') or p.name.endswith('.json.gz'))]
assert cands, f'No output JSON found in ${OUT_DIR}'
p = cands[-1]
data = json.loads(gzip.open(p, 'rt', encoding='utf-8').read() if p.suffix == '.gz' else p.read_text(encoding='utf-8'))
recorded_sha = (data.get('server_metadata') or {}).get('chat_template_sha256')
if recorded_sha != '${EXPECTED_CHAT_TEMPLATE_SHA256}':
    print(f'ERROR: output JSON chat_template_sha256={recorded_sha!r} != expected=${EXPECTED_CHAT_TEMPLATE_SHA256}!', file=sys.stderr)
    sys.exit(1)
sc = data['scenarios']
turns_total = 0
turns_with_reasoning = 0
total_tool_calls = 0
total_text_only_turns = 0
total_invalid_tool_calls = 0
submissions = 0
for row in sc:
    tm_agg = row.get('trajectory_metrics') or {}
    total_tool_calls += int(tm_agg.get('total_tool_calls', 0))
    total_text_only_turns += int(tm_agg.get('text_only_turns', 0))
    total_invalid_tool_calls += int(tm_agg.get('invalid_tool_calls', 0))
    if bool(tm_agg.get('submitted', False)):
        submissions += 1
    for tm in (row.get('turn_metadata') or []):
        turns_total += 1
        if str(tm.get('reasoning') or '').strip():
            turns_with_reasoning += 1
reasoning_rate = (turns_with_reasoning / turns_total) if turns_total > 0 else 0.0
print(
    f'Eval telemetry ({p.name}): rollouts={len(sc)}/{${EVAL_COUNT} * ${EVAL_ROLLOUTS}}, '
    f'submissions={submissions}/{len(sc)}, turns={turns_total}, '
    f'non_empty_reasoning={turns_with_reasoning}/{turns_total} ({reasoning_rate * 100:.1f}%), '
    f'total_tool_calls={total_tool_calls}, text_only_turns={total_text_only_turns}, '
    f'invalid_tool_calls={total_invalid_tool_calls}, chat_template_sha256={recorded_sha}'
)
if '${MODE}' == 'smoke':
    if len(sc) != ${EVAL_COUNT} * ${EVAL_ROLLOUTS} or turns_total == 0 or reasoning_rate < 0.90 or total_tool_calls == 0:
        print('ERROR: merged vLLM smoke gate failed!', file=sys.stderr)
        sys.exit(1)
    print('SMOKE GATE PASSED: >=90% reasoning turns and parsed tool calls verified on merged BF16 model!')
"

  stop_vllm
done

echo "=== Phase C (${MODE}) COMPLETE ==="
echo "SFT log: ${SFT_LOG}"
echo "Merged dirs under: ${MERGED_ROOT}"
echo "Eval results under: ${RESULTS_ROOT}"
echo "Workspace disk usage:"
df -h /workspace || true
