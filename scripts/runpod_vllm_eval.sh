#!/usr/bin/env bash
# CosmReg-Gym Stage 3 — One-Command RunPod vLLM + Resumable Eval Launcher
#
# Usage on a RunPod 1x H100 80GB pod (with your Object Store / Network Volume mounted at /workspace):
#   curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/main/scripts/runpod_vllm_eval.sh | bash
#
# Optional overrides (pass directly before `bash`, NOT before `curl`):
#   REQUIRE_RESUME_LINES=300   # Fail fast if /workspace checkpoint ledger has fewer lines (guards mount)
#   REPO_BRANCH=stage3-phase34 # Git branch to clone/checkout (default: main)
#   VLLM_VERSION=0.35.0        # Exact pinned vLLM version (default: 0.35.0, matching Phase 3.3)
#   SPLIT=ood_test             # Single split (or set SPLITS="val ood_test ood_heldout_only")
#   COUNT=120 ROLLOUTS=4 CONCURRENCY=12 CHECKPOINT_LABEL=base
#   OUT_DIR=/workspace/results/stage3/base_avg4
#
# To run detached so closing your browser never interrupts it:
#   nohup bash -c 'curl -sSL https://raw.githubusercontent.com/snktd/cosmreg-gym/main/scripts/runpod_vllm_eval.sh | REQUIRE_RESUME_LINES=300 bash' > /workspace/eval_run.log 2>&1 &
#   tail -f /workspace/eval_run.log

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
SPLIT="${SPLIT:-ood_test}"
SPLITS="${SPLITS:-}"
DIFFICULTY="${DIFFICULTY:-messy_compound}"
COUNT="${COUNT:-120}"
ROLLOUTS="${ROLLOUTS:-4}"
CHECKPOINT_LABEL="${CHECKPOINT_LABEL:-base}"
CONCURRENCY="${CONCURRENCY:-12}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
MAX_TURNS="${MAX_TURNS:-28}"
MAX_TOOL_CALLS="${MAX_TOOL_CALLS:-55}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
OUT_DIR="${OUT_DIR:-/workspace/results/stage3/base_avg4}"
# Always keep Hugging Face cache on local container disk (/root/hf_cache) by default:
# RunPod Object Store FUSE mounts at /workspace break HF snapshot symlinks & chmod!
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_serve.log}"
REQUIRE_RESUME_LINES="${REQUIRE_RESUME_LINES:-0}"
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
REPO_BRANCH="${REPO_BRANCH:-main}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv"
export UV_LINK_MODE="copy"
export HF_HOME
export MODEL

echo "=== CosmReg-Gym RunPod Eval Launcher ==="
echo "Model: ${MODEL} | Branch: ${REPO_BRANCH} | vLLM: ==${VLLM_VERSION} | Split(s): ${SPLITS:-$SPLIT} | Count: ${COUNT} x ${ROLLOUTS} | Concurrency: ${CONCURRENCY}"
echo "Out dir: ${OUT_DIR} | HF cache: ${HF_HOME} | AUTO_STOP_POD: ${AUTO_STOP_POD}"

# Guard against accidentally running on a pod where /workspace wasn't mounted
if [[ "${REQUIRE_RESUME_LINES}" -gt 0 ]]; then
  ckpt_file="$(ls "${OUT_DIR}"/*.checkpoint.jsonl 2>/dev/null | head -n 1 || true)"
  if [[ -z "${ckpt_file}" || ! -f "${ckpt_file}" ]]; then
    echo "ERROR: REQUIRE_RESUME_LINES=${REQUIRE_RESUME_LINES} set, but no *.checkpoint.jsonl found in ${OUT_DIR}." >&2
    echo "Check that your RunPod Object Store / Network Volume is mounted at /workspace before running!" >&2
    exit 2
  fi
  line_count="$(wc -l < "${ckpt_file}")"
  if [[ "${line_count}" -lt "${REQUIRE_RESUME_LINES}" ]]; then
    echo "ERROR: Found ${ckpt_file} with only ${line_count} lines (< ${REQUIRE_RESUME_LINES}). Refusing to start." >&2
    exit 2
  fi
  echo "Verified existing checkpoint ledger: ${ckpt_file} (${line_count} lines — will resume automatically)."
fi

# 1. Install uv if missing
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Clone or update cosmreg-gym on fast local container disk (/root)
echo "[2/4] Setting up cosmreg-gym (${REPO_BRANCH}) in ${REPO_DIR}..."
if [[ -d "${REPO_DIR}/.git" ]]; then
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
  git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  git -C "${REPO_DIR}" pull --ff-only origin "${REPO_BRANCH}"
else
  git clone --branch "${REPO_BRANCH}" --single-branch https://github.com/snktd/cosmreg-gym.git "${REPO_DIR}"
fi
(cd "${REPO_DIR}" && uv sync)

# 3. Install exact pinned vLLM in dedicated venv on /root
INSTALLED_VLLM=""
if [[ -x "${VLLM_VENV}/bin/python" ]]; then
  INSTALLED_VLLM="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
fi
if [[ ! -x "${VLLM_VENV}/bin/vllm" || "${INSTALLED_VLLM}" != "${VLLM_VERSION}" ]]; then
  echo "[3/4] Installing exact pinned vllm==${VLLM_VERSION} in ${VLLM_VENV} (found='${INSTALLED_VLLM:-none}')..."
  uv venv "${VLLM_VENV}" --python 3.12 --clear
  uv pip install --python "${VLLM_VENV}/bin/python" "vllm==${VLLM_VERSION}"
  # Reclaim uv download cache (~4-6 GB) so the 40 GB container disk easily holds 18 GB Qwen3.5-9B weights
  rm -rf /root/.cache/uv
else
  echo "[3/4] Reusing existing vLLM venv at ${VLLM_VENV} (vllm==${INSTALLED_VLLM})."
fi

# 4. Start vLLM in background and clean up + auto-stop pod automatically on exit or error
VLLM_PID=""
cleanup() {
  local exit_code=$?
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_PID})..."
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  sync || true
  if [[ "${AUTO_STOP_POD}" == "1" ]] && [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID} to prevent idle billing..."
    sleep 3
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
  fi
}
trap cleanup EXIT INT TERM

VLLM_LAUNCH_FLAGS=(
  --host 127.0.0.1
  --port "${VLLM_PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
)

echo "[4/4] Launching vLLM server (logging to ${VLLM_LOG})..."
mkdir -p "${HF_HOME}" "${OUT_DIR}"
"${VLLM_VENV}/bin/vllm" serve "${MODEL}" \
  "${VLLM_LAUNCH_FLAGS[@]}" \
  >"${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM at http://127.0.0.1:${VLLM_PORT}/v1/models ..."
for attempt in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server exited unexpectedly! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM is READY after $((attempt * 5))s!"
    break
  fi
  if [[ "${attempt}" -eq 180 ]]; then
    echo "ERROR: Timed out waiting for vLLM after 15 minutes. Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if (( attempt % 6 == 0 )); then
    echo "  ...still starting vLLM ($((attempt * 5))s elapsed; see ${VLLM_LOG})"
  fi
  sleep 5
done

DETECTED_VLLM_VERSION="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)')"
CHAT_TEMPLATE_SHA256="$("${VLLM_VENV}/bin/python" -c 'import hashlib, os; from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained(os.environ["MODEL"]); ct = tok.chat_template or ""; print(hashlib.sha256(ct.encode("utf-8")).hexdigest())')"
VLLM_LAUNCH_FLAGS_JSON="$("${VLLM_VENV}/bin/python" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${VLLM_LAUNCH_FLAGS[@]}")"
echo "Server provenance: vllm_version=${DETECTED_VLLM_VERSION} | chat_template_sha256=${CHAT_TEMPLATE_SHA256}"
echo "Server launch flags: ${VLLM_LAUNCH_FLAGS_JSON}"

# Build split args cleanly
split_args=()
if [[ -n "${SPLITS}" ]]; then
  # shellcheck disable=SC2206
  split_args=(--splits ${SPLITS})
else
  split_args=(--split "${SPLIT}")
fi

echo "Running resumable Stage 3 evaluation..."
cd "${REPO_DIR}"
uv run python scripts/eval_stage3_checkpoint.py eval \
  --provider openai \
  --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --model "${MODEL}" \
  --checkpoint-label "${CHECKPOINT_LABEL}" \
  "${split_args[@]}" \
  --difficulty "${DIFFICULTY}" \
  --count "${COUNT}" \
  --rollouts "${ROLLOUTS}" \
  --enable-thinking \
  --log-transcripts \
  --vllm-version "${DETECTED_VLLM_VERSION}" \
  --vllm-launch-flags "${VLLM_LAUNCH_FLAGS_JSON}" \
  --chat-template-sha256 "${CHAT_TEMPLATE_SHA256}" \
  --max-tokens "${MAX_TOKENS}" \
  --max-turns "${MAX_TURNS}" \
  --max-tool-calls "${MAX_TOOL_CALLS}" \
  --concurrency "${CONCURRENCY}" \
  --resume \
  --out-dir "${OUT_DIR}"

echo ""
echo "=== DONE! Output files in ${OUT_DIR}: ==="
ls -lh "${OUT_DIR}"
echo "IMPORTANT: Download/verify your results and click TERMINATE on your RunPod pod to stop billing."
