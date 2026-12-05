#!/usr/bin/env bash
set -euo pipefail

# Downloads the USC-SIPI Image Database volumes into data/sipi/
# Source: https://sipi.usc.edu/database/database.php

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data/sipi"

mkdir -p "${DATA_DIR}"

BASE_URL="https://sipi.usc.edu/database"
ARCHIVES=("misc.tar.gz" "textures.tar.gz" "aerials.tar.gz")

for archive in "${ARCHIVES[@]}"; do
  dest="${DATA_DIR}/${archive}"
  if [[ ! -f "${dest}" ]]; then
    echo "Downloading ${archive}..."
    curl -L --fail --progress-bar -o "${dest}" "${BASE_URL}/${archive}"
  else
    echo "Archive already exists: ${dest}"
  fi

  subdir="${DATA_DIR}/${archive%.tar.gz}"
  if [[ ! -d "${subdir}" ]]; then
    echo "Extracting ${archive} into ${subdir}..."
    mkdir -p "${subdir}"
    tar -xzf "${dest}" -C "${DATA_DIR}"
  fi
done

echo "Dataset ready under ${DATA_DIR}:"
find "${DATA_DIR}" -type f \( -iname "*.tiff" -o -iname "*.tif" -o -iname "*.png" -o -iname "*.pgm" \) | wc -l
