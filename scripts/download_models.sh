#!/usr/bin/env bash
set -euo pipefail

# === Config ===
PRECISION="${1:-FP16}"  # 默认 FP16（MYRIAD 推荐）；也可传 FP32
MODELS=(
  "face-detection-adas-0001"
  "emotions-recognition-retail-0003"
)

# Project root = scripts/.. (assuming this file is in scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${PROJECT_ROOT}/models"

echo "[INFO] Project root: ${PROJECT_ROOT}"
echo "[INFO] Output dir  : ${OUT_DIR}"
echo "[INFO] Precision  : ${PRECISION}"
echo "[INFO] Models     : ${MODELS[*]}"
echo

mkdir -p "${OUT_DIR}"

# === Check OpenVINO / OMZ tools ===
if command -v omz_downloader >/dev/null 2>&1; then
  OMZ_DOWNLOADER=(omz_downloader)
else
  # fallback: run as python module (requires openvino-dev)
  OMZ_DOWNLOADER=(python -m openvino.tools.omz_downloader)
fi

# Quick sanity check: do we have openvino.tools?
python - <<'PY' >/dev/null 2>&1 || {
print("OpenVINO Python package not found in current environment.")
raise SystemExit(1)
}
import openvino  # noqa
PY

# If omz tool still not runnable, hint how to install
if ! "${OMZ_DOWNLOADER[@]}" -h >/dev/null 2>&1; then
  echo "[ERROR] Open Model Zoo tools not available."
  echo "        Install them in your venv:"
  echo "        pip install 'openvino-dev==2022.3.2'"
  exit 1
fi

# === Download models (IR) ===
"${OMZ_DOWNLOADER[@]}" \
  --name "${MODELS[@]}" \
  --precisions "${PRECISION}" \
  --output_dir "${OUT_DIR}" \
  --cache_dir "${OUT_DIR}/.cache"

echo
echo "[INFO] Download finished. Verifying files..."

# === Verify expected files exist (match your code paths) ===
for m in "${MODELS[@]}"; do
  xml="${OUT_DIR}/intel/${m}/${PRECISION}/${m}.xml"
  bin="${OUT_DIR}/intel/${m}/${PRECISION}/${m}.bin"
  if [[ ! -f "${xml}" || ! -f "${bin}" ]]; then
    echo "[ERROR] Missing: ${xml} or ${bin}"
    echo "        Check download output and your network."
    exit 1
  fi
  echo "[OK] ${m} -> ${xml}"
done

echo
echo "[DONE] Models are ready under: ${OUT_DIR}/intel/"
