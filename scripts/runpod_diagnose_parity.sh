#!/usr/bin/env bash
# Read-only ~3.5-minute GPU diagnostic for the Stage 3 Phase C smoke LoRA merge parity discrepancy.
# Auto-stops the RunPod pod immediately upon completion (or after 15-min watchdog).
#
# Usage on existing RunPod pod 9tymesjulikesq:
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/stage3-phase34/scripts/runpod_diagnose_parity.sh | bash' > /workspace/parity_diagnostic.log 2>&1 &
#   tail -f /workspace/parity_diagnostic.log

set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
PRIME_RL_DIR="${PRIME_RL_DIR:-/root/prime-rl}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
RUN_DIR="${RUN_DIR:-/workspace/runs/stage3/cosmreg-v024-sft-qwen35-9b-lora-smoke2-20261221_220841}"
MERGED_DIR="${MERGED_DIR:-/workspace/merged/sft_smoke_step1_bf16}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
HF_ROWS="${HF_ROWS:-10}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-900}"

export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export HF_HOME
export UV_CACHE_DIR="/root/.cache/uv"
export UV_LINK_MODE="copy"

WATCHDOG_PID=""
CLEANUP_RAN=0

cleanup() {
  local exit_code=$?
  if [[ "${CLEANUP_RAN}" == "1" ]]; then
    return
  fi
  CLEANUP_RAN=1

  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
    wait "${WATCHDOG_PID}" 2>/dev/null || true
  fi

  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
    echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (GPU compute billing paused), NOT terminated."
  fi
}
trap cleanup EXIT
trap 'echo "Received termination signal; running cleanup..." >&2; exit 143' TERM INT

# 15-minute hard watchdog
MAIN_PID=$$
(
  sleep "${MAX_RUNTIME_SECONDS}"
  echo "WATCHDOG: Diagnostic exceeded ${MAX_RUNTIME_SECONDS}s cap; stopping pod cleanly..." >&2
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
) &
WATCHDOG_PID=$!

echo "=== CosmReg-Gym Stage 3 Phase C LoRA Parity Diagnostic ==="
echo "RUN_DIR=${RUN_DIR}"
echo "MERGED_DIR=${MERGED_DIR}"
echo "HF_HOME=${HF_HOME} | HF_ROWS=${HF_ROWS} | WATCHDOG=${MAX_RUNTIME_SECONDS}s"

if [[ ! -x "${PRIME_RL_DIR}/.venv/bin/python" ]]; then
  echo "ERROR: ${PRIME_RL_DIR}/.venv/bin/python not found! Container disk /root was reset." >&2
  exit 1
fi

if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
  git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  git -C "${REPO_DIR}" reset --hard "origin/${REPO_BRANCH}"
fi

VAL_JSONL="${REPO_DIR}/data_rl/stage3/sft_qwen35_reasoning/validation.jsonl"
if [[ ! -f "${VAL_JSONL}" ]]; then
  echo "Regenerating validation.jsonl..."
  (
    cd "${REPO_DIR}"
    uv run python scripts/export_stage3_sft_qwen35.py \
      --out-dir data_rl/stage3/sft_qwen35_reasoning \
      --verify-expected-sha256
  )
fi

"${PRIME_RL_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/diagnose_lora_parity.py" \
  --run-dir "${RUN_DIR}" \
  --merged-dir "${MERGED_DIR}" \
  --val-jsonl "${VAL_JSONL}" \
  --hf-rows "${HF_ROWS}" \
  --out-json /workspace/runs/stage3/parity_diagnostic.json

echo "=== Diagnostic COMPLETE ==="
