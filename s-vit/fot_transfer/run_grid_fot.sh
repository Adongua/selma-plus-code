#!/usr/bin/env bash
# Use the existing CIFAR-10 head and fixed ViTLite student on cx-1.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
work="$HOME/home/tmp"
out="${GRID_OUT:-$work/fot-grid-paired-v1}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"

if [[ "${1:-}" == status ]]; then
  exec python -m fot_transfer.grid_fot_report "$out"
fi
exec python -u -m fot_transfer.grid_fot \
  --archive "$HOME/home/datasets/cifar-10-python.tar.gz" \
  --splits "$work/cifar10-transfer-splits-v1.json" \
  --fixed-student "$work/hattention-distill-0.5-resume200-v1/epoch-0189.pt" \
  --head "$work/cifar10-transfer-head-v1/head.pt" \
  --checkpoint "$repo/mpcvit/mpcvit_checkpoints/mpcvit_tinyimagenet-0.3-kd.pth.tar" \
  --mpcvit-root "$repo/mpcvit" --device cuda --label distilled_server \
  --output "$out" "$@"
