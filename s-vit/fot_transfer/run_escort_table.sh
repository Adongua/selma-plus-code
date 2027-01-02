#!/usr/bin/env bash
# Tiny-ImageNet, three ranks. Each repeat starts a fresh worker group.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
    archive="$archive.zip"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec python -u -m fot_transfer.escort_table "$@" \
    --output "${ESCORT_TABLE_OUT:-$base/tmp/escort-b16-tiny-step-v1}" \
    --archive "$archive" --splits "${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}" \
    --checkpoint "${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}" \
    --student "${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
