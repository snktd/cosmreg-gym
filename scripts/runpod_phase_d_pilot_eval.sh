#!/usr/bin/env bash
# CosmReg-Gym Stage 3 (Phase D) — Pilot Eval Runner: v3 vs GRPO Step 30 (`vLLM --enable-lora`, NO BF16 merge)
#
# Runs on 1x H100 80GB (~$4.00-$4.40/hr) AFTER the 30-step GRPO pilot completes and is approved:
#   - Serves base `/workspace/merged/sft_v3_step160_bf16` (staged to `/dev/shm`) + GRPO step 30 LoRA
#     adapter (`/workspace/adapters/cosmreg-v025-grpo-qwen35-9b-lora-pilot30/step_30`) via a SINGLE
#     pinned `vllm==0.35.0` server with `--enable-lora --max-lora-rank 32` (NO BF16 merge!).
#   - Evaluates BOTH `sft_v3_step160` (base) AND `grpo_step30` (base + LoRA) with identical settings
#     (`k=4`, `temperature=0.6`, `top_p=0.95`, `max_tokens=8192`, `max_turns=28`, `max_tool_calls=55`,
#     `enable_thinking=True`, `raw_statute`, `max_schema_retries=1`, `--resume`) on:
#       1. `val` (`seeds 100000..100119`, 120 x 4 = 480 rollouts per model)
#       2. NEW `train` (`seeds 5000..5199`, 200 x 4 = 800 rollouts per model — never used before)
#     NO `ood_test`.
#   - Computes dual **Strict (v0.2.4)** AND **Fixed (v0.2.5)** paired 95% CIs, guardrails, and
#     per-rule recall & precision via `scripts/eval_phase_d_pilot_report.py`.
#   - Stages compact individual `<10 MB` `.json.gz` + report files into `/workspace/phase_d_pilot30_eval_upload/`
#     and auto-stops the pod (`STOPPED`, NOT terminated) with a hard process-group watchdog.
#
# DO NOT LAUNCH until the 30-step GRPO pilot completes and eval is approved.

set -euo pipefail

REPO_COMMIT="${REPO_COMMIT:-}"
REPO_BRANCH="${REPO_BRANCH:-stage3-phase34}"
COSMREG_REPO="${COSMREG_REPO:-https://github.com/snktd/cosmreg-gym.git}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
EXPECTED_COSMREG_VERSION="${EXPECTED_COSMREG_VERSION:-0.2.5}"
EXPECTED_CHAT_TEMPLATE_SHA256="${EXPECTED_CHAT_TEMPLATE_SHA256:-a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715}"

MODEL_DIR="${MODEL_DIR:-/workspace/merged/sft_v3_step160_bf16}"
ADAPTER_ROOT="${ADAPTER_ROOT:-/workspace/adapters/cosmreg-v025-grpo-qwen35-9b-lora-pilot30}"
ADAPTER_STEP="${ADAPTER_STEP:-30}"
ADAPTER_DIR="${ADAPTER_DIR:-${ADAPTER_ROOT}/step_${ADAPTER_STEP}}"
BASE_SERVED_NAME="${BASE_SERVED_NAME:-sft_v3_step160}"
LORA_SERVED_NAME="${LORA_SERVED_NAME:-grpo_step${ADAPTER_STEP}}"

OUT_ROOT="${OUT_ROOT:-/workspace/results/stage3/phase_d_pilot30_eval}"
UPLOAD_DIR="${UPLOAD_DIR:-/workspace/phase_d_pilot30_eval_upload}"
REPO_DIR="${REPO_DIR:-/root/cosmreg-gym}"
VLLM_VENV="${VLLM_VENV:-/root/vllm-env}"
HF_HOME="${HF_HOME_OVERRIDE:-/root/hf_cache}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_pilot30_eval.log}"

CONCURRENCY="${CONCURRENCY:-16}"
ROLLOUTS="${ROLLOUTS:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
MAX_TURNS="${MAX_TURNS:-28}"
MAX_TOOL_CALLS="${MAX_TOOL_CALLS:-55}"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-10800}"  # 3.0h hard cap (~$13 on 1x H100)
AUTO_STOP_POD="${AUTO_STOP_POD:-1}"
STAGE_MODEL_LOCAL="${STAGE_MODEL_LOCAL:-1}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/root/.cache/uv_pilot_eval"
export UV_LINK_MODE="copy"
export XDG_CACHE_HOME="/root/.cache"
export HF_HOME

VLLM_PID=""
WATCHDOG_PID=""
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
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  sync || true
  if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo "AUTO_STOP_POD=1 (exit=${exit_code}): stopping RunPod pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
    echo "IMPORTANT: Pod ${RUNPOD_POD_ID} has been STOPPED (NOT terminated). Terminate after downloading ${UPLOAD_DIR}."
  fi
  exit "${exit_code}"
}
trap 'exit 124' TERM INT
trap cleanup EXIT

LOCK_FILE="/tmp/phase_d_pilot30_eval.lock"
if command -v flock >/dev/null 2>&1; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "ERROR: Another instance of runpod_phase_d_pilot_eval.sh is already running. Exiting duplicate without stopping pod." >&2
    AUTO_STOP_POD=0
    exit 1
  fi
fi

# Hard process-group watchdog (stops pod directly even if foreground command hangs)
if [[ "${MAX_RUNTIME_SECONDS}" -gt 0 ]]; then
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
    echo "ERROR: Eval watchdog (${MAX_RUNTIME_SECONDS}s) exceeded! Stopping process group & pod..." >&2
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -TERM -"${MAIN_PGID}" 2>/dev/null || true
    fi
    kill -TERM "${MAIN_PID}" 2>/dev/null || true
    sleep 5
    if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "${RUNPOD_POD_ID}" || true
    fi
    if [[ -n "${MAIN_PGID}" && "${MAIN_PGID}" =~ ^[0-9]+$ && "${MAIN_PGID}" -gt 1 ]]; then
      kill -KILL -"${MAIN_PGID}" 2>/dev/null || true
    fi
  ) &
  WATCHDOG_PID=$!
fi

# [0/5] Preflight: pinned commit, base model + parity, verified step_30 LoRA adapter (no merge!)
if [[ -z "${REPO_COMMIT}" || ! "${REPO_COMMIT}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
  echo "PREFLIGHT FAIL: Set REPO_COMMIT=<exact 7-40 hex SHA>." >&2
  exit 1
fi
if [[ ! -f "${MODEL_DIR}/model.safetensors.index.json" || ! -f "${MODEL_DIR}/merge_parity_report.json" ]]; then
  echo "PREFLIGHT FAIL: Missing base v3 model or merge_parity_report.json in ${MODEL_DIR}!" >&2
  exit 1
fi
if [[ ! -f "${ADAPTER_DIR}/adapter_model.safetensors" || ! -f "${ADAPTER_DIR}/adapter_config.json" ]]; then
  echo "PREFLIGHT FAIL: Missing GRPO step_${ADAPTER_STEP} LoRA adapter in ${ADAPTER_DIR}!" >&2
  exit 1
fi
mkdir -p "${OUT_ROOT}" "${UPLOAD_DIR}" "${HF_HOME}"

# [1/5] Setup cosmreg-gym @ exact REPO_COMMIT & verify adapter SHA-256 against manifest
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -d "${REPO_DIR}/.git" ]]; then
  git clone --branch "${REPO_BRANCH}" "${COSMREG_REPO}" "${REPO_DIR}"
else
  git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
fi
git -C "${REPO_DIR}" fetch origin "${REPO_COMMIT}" 2>/dev/null || git -C "${REPO_DIR}" fetch origin
git -C "${REPO_DIR}" checkout --detach "${REPO_COMMIT}"
(cd "${REPO_DIR}" && uv sync)
rm -rf "${UV_CACHE_DIR}"

"${REPO_DIR}/.venv/bin/python" -c "
import cosmreg
assert cosmreg.__version__ == '${EXPECTED_COSMREG_VERSION}', f'Expected cosmreg==${EXPECTED_COSMREG_VERSION}, got {cosmreg.__version__}'
print('Verified cosmreg benchmark version:', cosmreg.__version__)
"
if [[ -f "${ADAPTER_ROOT}/adapter_manifest.json" ]]; then
  python3 "${REPO_DIR}/scripts/persist_grpo_adapters.py" verify \
    --dest-dir "${ADAPTER_ROOT}" \
    --required-steps "${ADAPTER_STEP}"
fi

# [2/5] Install pinned vllm==0.35.0 & stage base v3 + LoRA adapter into /dev/shm (fast load)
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
if [[ "${STAGE_MODEL_LOCAL}" == "1" && "${MODEL_DIR}" == /workspace/* ]]; then
  SHM_FREE_GB="$(df -BG --output=avail /dev/shm 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  STAGE_BASE="/root/model_stage"
  if [[ -n "${SHM_FREE_GB}" && "${SHM_FREE_GB}" -ge 25 ]]; then
    STAGE_BASE="/dev/shm"
  fi
  LOCAL_MODEL_DIR="${STAGE_BASE}/$(basename "${MODEL_DIR}")"
  LOCAL_ADAPTER_DIR="${STAGE_BASE}/grpo_step${ADAPTER_STEP}_adapter"
  mkdir -p "${LOCAL_MODEL_DIR}" "${LOCAL_ADAPTER_DIR}"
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
_stage('${MODEL_DIR}', '${LOCAL_MODEL_DIR}')
_stage('${ADAPTER_DIR}', '${LOCAL_ADAPTER_DIR}')
print('Staged base v3 + GRPO adapter cleanly.')
"
  SERVED_MODEL_DIR="${LOCAL_MODEL_DIR}"
  SERVED_ADAPTER_DIR="${LOCAL_ADAPTER_DIR}"
fi

# Assert Phase B chat_template SHA-256 on served base model
CHAT_TEMPLATE_SHA256="$("${VLLM_VENV}/bin/python" -c "
import hashlib
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('${SERVED_MODEL_DIR}')
sha = hashlib.sha256((tok.chat_template or '').encode('utf-8')).hexdigest()
assert sha == '${EXPECTED_CHAT_TEMPLATE_SHA256}', f'chat_template SHA mismatch: {sha}'
print(sha)
")"

# [3/5] Launch ONE vLLM==0.35.0 server serving base v3 + GRPO step 30 LoRA (NO BF16 merge!)
VLLM_LAUNCH_FLAGS=(
  --host 127.0.0.1
  --port "${VLLM_PORT}"
  --served-model-name "${BASE_SERVED_NAME}"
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
"${VLLM_VENV}/bin/vllm" serve "${SERVED_MODEL_DIR}" "${VLLM_LAUNCH_FLAGS[@]}" >"${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

for attempt in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited unexpectedly! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM (enable_lora) READY after $((attempt * 5))s!"
    break
  fi
  if [[ "${attempt}" -eq 180 ]]; then
    echo "ERROR: Timed out waiting for vLLM after 15 minutes! Last 40 log lines:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if (( attempt % 6 == 0 )); then
    echo "  ...still starting vLLM ($((attempt * 5))s elapsed; see ${VLLM_LOG})"
  fi
  sleep 5
done

# Confirm /v1/models exposes BOTH base v3 AND grpo_step30 LoRA adapter
python3 -c "
import json, urllib.request
data = json.loads(urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/v1/models').read().decode())
ids = {m['id'] for m in data.get('data', [])}
print('vLLM served models:', sorted(ids))
assert '${BASE_SERVED_NAME}' in ids, f'Missing base model ${BASE_SERVED_NAME} in {ids}'
assert '${LORA_SERVED_NAME}' in ids, f'Missing LoRA adapter ${LORA_SERVED_NAME} in {ids}'
"

VLLM_LAUNCH_FLAGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${VLLM_LAUNCH_FLAGS[@]}")"

# [4/5] Evaluate BOTH v3 and GRPO step 30 (k=4) on val (100000..100119) AND NEW train (5000..5199)
_run_one_eval() {
  local model_id="$1"
  local label="$2"
  local split="$3"
  local seed_start="$4"
  local count="$5"
  local sub_dir="$6"
  echo "=== Evaluating model=${model_id} (${label}) | split=${split} seeds=${seed_start}..$((seed_start + count - 1)) x ${ROLLOUTS} ==="
  (
    cd "${REPO_DIR}"
    uv run python scripts/eval_stage3_checkpoint.py eval \
      --provider openai \
      --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
      --model "${model_id}" \
      --checkpoint-label "${label}" \
      --split "${split}" \
      --seed-start "${seed_start}" \
      --count "${count}" \
      --rollouts "${ROLLOUTS}" \
      --difficulty messy_compound \
      --regulation-mode raw_statute \
      --max-schema-retries 1 \
      --enable-thinking \
      --temperature 0.6 \
      --top-p 0.95 \
      --log-transcripts \
      --vllm-version "${VLLM_VERSION}" \
      --vllm-launch-flags "${VLLM_LAUNCH_FLAGS_JSON}" \
      --chat-template-sha256 "${CHAT_TEMPLATE_SHA256}" \
      --max-tokens "${MAX_TOKENS}" \
      --max-turns "${MAX_TURNS}" \
      --max-tool-calls "${MAX_TOOL_CALLS}" \
      --concurrency "${CONCURRENCY}" \
      --resume \
      --out-dir "${OUT_ROOT}/${sub_dir}"
  )
}

_run_one_eval "${BASE_SERVED_NAME}" "sft_v3_step160" "val" 100000 120 "v3_val_k4"
_run_one_eval "${LORA_SERVED_NAME}" "grpo_step${ADAPTER_STEP}_lora" "val" 100000 120 "grpo_step${ADAPTER_STEP}_val_k4"
_run_one_eval "${BASE_SERVED_NAME}" "sft_v3_step160" "train" 5000 200 "v3_train5000_k4"
_run_one_eval "${LORA_SERVED_NAME}" "grpo_step${ADAPTER_STEP}_lora" "train" 5000 200 "grpo_step${ADAPTER_STEP}_train5000_k4"

# [5/5] Run dual Strict (v0.2.4) + Fixed (v0.2.5) paired gate report & stage <10 MB upload files
_find_json() {
  local dir="$1"
  ls "${dir}"/*.json.gz "${dir}"/*.json 2>/dev/null | head -n 1 || true
}
V3_VAL_JSON="$(_find_json "${OUT_ROOT}/v3_val_k4")"
GRPO_VAL_JSON="$(_find_json "${OUT_ROOT}/grpo_step${ADAPTER_STEP}_val_k4")"
V3_TR_JSON="$(_find_json "${OUT_ROOT}/v3_train5000_k4")"
GRPO_TR_JSON="$(_find_json "${OUT_ROOT}/grpo_step${ADAPTER_STEP}_train5000_k4")"

(
  cd "${REPO_DIR}"
  uv run python scripts/eval_phase_d_pilot_report.py \
    --v3-val "${V3_VAL_JSON}" \
    --grpo-val "${GRPO_VAL_JSON}" \
    --v3-train5000 "${V3_TR_JSON}" \
    --grpo-train5000 "${GRPO_TR_JSON}" \
    --out-json "${UPLOAD_DIR}/pilot30_strict_and_fixed_report.json" \
    --out-md "${UPLOAD_DIR}/pilot30_strict_and_fixed_report.md"
)

for pair in \
  "${V3_VAL_JSON}:v3_val_k4.json.gz" \
  "${GRPO_VAL_JSON}:grpo_step${ADAPTER_STEP}_val_k4.json.gz" \
  "${V3_TR_JSON}:v3_train5000_k4.json.gz" \
  "${GRPO_TR_JSON}:grpo_step${ADAPTER_STEP}_train5000_k4.json.gz"; do
  src="${pair%%:*}"
  dst="${UPLOAD_DIR}/${pair##*:}"
  if [[ "${src}" == *.gz ]]; then
    cp -f "${src}" "${dst}"
  else
    gzip -9 -c "${src}" > "${dst}"
  fi
done
cp -f "${VLLM_LOG}" "${UPLOAD_DIR}/vllm_pilot30_eval.log" 2>/dev/null || true

echo "=== Phase D Pilot Eval COMPLETE (${UPLOAD_DIR}) ==="
ls -lh "${UPLOAD_DIR}"
