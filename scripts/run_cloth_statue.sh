#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${OMNI_KIT_ROOT:-}" ]]; then
  echo "OMNI_KIT_ROOT is not set. It must be the directory containing the Omniverse Kit 'kit' executable and apps/omni.app.viewport.kit." >&2
  exit 2
fi

if [[ ! -f "${OMNI_KIT_ROOT}/kit" || ! -f "${OMNI_KIT_ROOT}/apps/omni.app.viewport.kit" ]]; then
  echo "Invalid OMNI_KIT_ROOT: ${OMNI_KIT_ROOT}" >&2
  echo "Expected files: ${OMNI_KIT_ROOT}/kit and ${OMNI_KIT_ROOT}/apps/omni.app.viewport.kit" >&2
  exit 2
fi

if [[ ! -d "${ROOT_DIR}/third_party/genesis-world/genesis" ]]; then
  echo "Bundled Genesis source is missing: ${ROOT_DIR}/third_party/genesis-world/genesis" >&2
  exit 2
fi

if [[ ! -d "${ROOT_DIR}/assets/cloth_statue" ]]; then
  echo "Demo assets are missing. Download the asset archive and extract it into the repository root." >&2
  exit 2
fi

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export PYTHONPATH="${ROOT_DIR}/src:${ROOT_DIR}/third_party/genesis-world:${PYTHONPATH:-}"

CACHE_ROOT="${GENESIS_OMNI_CACHE_ROOT:-${ROOT_DIR}/.cache/omniverse}"
PORTABLE_ROOT="${OMNI_PORTABLE_ROOT:-${CACHE_ROOT}/portable}"
OMNI_XDG_DATA_ROOT="${OMNI_XDG_DATA_HOME:-${CACHE_ROOT}/xdg-data}"
OMNI_XDG_CACHE_ROOT="${OMNI_XDG_CACHE_HOME:-${CACHE_ROOT}/xdg-cache}"
mkdir -p "${PORTABLE_ROOT}" "${OMNI_XDG_DATA_ROOT}" "${OMNI_XDG_CACHE_ROOT}"

CUDA_ARGS=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_ARGS=(--cuda-visible-devices "${CUDA_VISIBLE_DEVICES}")
fi

FRAME_ARGS=()
if [[ -n "${FRAME_LIST:-}" ]]; then
  FRAME_ARGS=(--frame-list "${FRAME_LIST}")
fi

RENDER_ARGS=()
if [[ -n "${RENDER_OVERRIDE:-}" ]]; then
  RENDER_ARGS=(--render-override "${RENDER_OVERRIDE}")
fi

python -m genesis_omniverse_bridge.cli run-cloth-statue \
  --config "${ROOT_DIR}/configs/cloth_statue_3dgs.yaml" \
  --kit-root "${OMNI_KIT_ROOT}" \
  "${CUDA_ARGS[@]}" \
  --portable-root "${PORTABLE_ROOT}" \
  --xdg-data-home "${OMNI_XDG_DATA_ROOT}" \
  --xdg-cache-home "${OMNI_XDG_CACHE_ROOT}" \
  --cache-budget-mb "${OMNI_CACHE_BUDGET_MB:-204800}" \
  "${FRAME_ARGS[@]}" \
  "${RENDER_ARGS[@]}"

echo "Cloth/statue video: ${ROOT_DIR}/outputs/cloth_statue_3dgs/omniverse_render.mp4"
