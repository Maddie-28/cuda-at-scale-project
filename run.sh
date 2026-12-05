#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Download USC-SIPI dataset if not already extracted under data/sipi/
if [[ ! -d "data/sipi/misc" || ! -d "data/sipi/textures" || ! -d "data/sipi/aerials" ]]; then
  echo "[run.sh] Dataset not found locally. Downloading USC-SIPI dataset..."
  ./scripts/download_data.sh
fi

# Build executable
echo "[run.sh] Building cuda_batch_processor..."
make -j"$(nproc)"

mkdir -p results

# 1. Execute full 142-image multi-stream GPU batch pipeline + CPU benchmark
echo "[run.sh] Executing batch GPU pipeline on all images..."
./bin/cuda_batch_processor \
  --input data \
  --output results \
  --mode full \
  --gauss-size 5 \
  --streams 4 \
  --max-samples 12 \
  --benchmark \
  "$@" | tee results/execution.log

# 2. Verify GPU output accuracy against single-threaded CPU reference
echo "" | tee -a results/execution.log
echo "[run.sh] Running numerical accuracy verification (--verify)..." | tee -a results/execution.log
./bin/cuda_batch_processor \
  --input data \
  --output results \
  --mode full \
  --gauss-size 5 \
  --streams 4 \
  --no-samples \
  --verify \
  --csv results/verify_metrics.csv | tee -a results/execution.log

echo "[run.sh] Done. Proof artifacts saved to results/."
