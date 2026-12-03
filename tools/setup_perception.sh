#!/usr/bin/env bash
# Idempotent setup for Mnesis Local MPS perception environment (.venv-perception)
# and cached TUM RGB-D datasets under ~/.cache/mnesis-datasets/tum/.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PERCEPTION="${REPO_ROOT}/.venv-perception"

export HF_HOME="${HF_HOME:-$HOME/.cache/mnesis-models}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/mnesis-models}"
export MNESIS_DATASETS_DIR="${MNESIS_DATASETS_DIR:-$HOME/.cache/mnesis-datasets}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

mkdir -p "$HF_HOME" "$MNESIS_DATASETS_DIR/tum"

check_free_gb() {
  local avail_kb
  avail_kb=$(df -k "$HOME" | awk 'NR==2 {print $4}')
  echo $((avail_kb / 1024 / 1024))
}

FREE_GB=$(check_free_gb)
echo "[setup_perception] Free disk space on ~: ${FREE_GB} GiB"
if [ "$FREE_GB" -lt 10 ]; then
  echo "ERROR: Free disk space (${FREE_GB} GiB) is below the 10 GiB safety floor!" >&2
  exit 1
fi

if [ ! -x "$VENV_PERCEPTION/bin/pip" ]; then
  echo "[setup_perception] Creating/seeding .venv-perception with Python 3.11..."
  uv venv --seed --allow-existing --python 3.11 "$VENV_PERCEPTION"
fi

echo "[setup_perception] Installing perception dependencies into .venv-perception..."
"$VENV_PERCEPTION/bin/pip" install \
  torch torchvision numpy opencv-python av pycolmap mediapipe rerun-sdk evo \
  projectaria-tools huggingface_hub scipy pillow pytest pytest-asyncio ruff \
  -e "${REPO_ROOT}/repos/visor-kit/clients/python[network]"

echo "[setup_perception] Verifying core imports and PyTorch MPS..."
"$VENV_PERCEPTION/bin/python" -c "import torch, torchvision, cv2, av, pycolmap, mediapipe, rerun, evo, projectaria_tools, huggingface_hub, scipy, PIL, visor_kit; print('MPS available:', torch.backends.mps.is_available())"

download_tum_seq() {
  local name="$1"
  local url="$2"
  local dest_root="$MNESIS_DATASETS_DIR/tum"
  local target_dir="${dest_root}/${name}"
  local archive="${dest_root}/${name}.tgz"

  if [ -d "$target_dir" ] && [ -f "$target_dir/rgb.txt" ]; then
    echo "[setup_perception] TUM sequence ${name} already extracted at ${target_dir}"
    return 0
  fi

  FREE_GB=$(check_free_gb)
  if [ "$FREE_GB" -lt 10 ]; then
    echo "ERROR: Aborting download of ${name}; free space ${FREE_GB} GiB < 10 GiB" >&2
    exit 1
  fi

  echo "[setup_perception] Downloading ${name} from ${url}..."
  (
    unset NO_PROXY no_proxy
    if command -v aria2c >/dev/null 2>&1; then
      aria2c -x 8 -s 8 -k 4M --continue=true --dir="$dest_root" --out="${name}.tgz" "$url"
    else
      for attempt in 1 2 3 4 5; do
        curl -fL --http1.1 -C - --connect-timeout 15 --max-time 600 -o "$archive" "$url" && break || sleep 2
      done
    fi
  )
  tar -xzf "$archive" -C "$dest_root"
  rm -f "$archive"
  echo "[setup_perception] Extracted ${name} -> ${target_dir}"
}

if [ "${SKIP_TUM:-0}" != "1" ]; then
  download_tum_seq "rgbd_dataset_freiburg1_desk" "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz"
  download_tum_seq "rgbd_dataset_freiburg2_xyz" "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz"
fi

FREE_GB=$(check_free_gb)
echo "[setup_perception] Done. Remaining free disk space on ~: ${FREE_GB} GiB"
