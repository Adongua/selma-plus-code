#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
out="${G2_TINY_OUT:-$base/tmp/hattn-b16-feature-g2-tiny-imagenet-v1}"
splits="${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}"
data="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$data/wnids.txt" && -f "$data.zip" ]]; then
    data="$data.zip"
fi
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ "${1:-}" == prepare ]]; then
    exec python -u -m fot_transfer.tiny_imagenet --archive "$data" --splits "$splits"
fi
exec python -u -m fot_transfer.g2_cifar10_exact "$@" --dataset tiny-imagenet \
    --student "$src/train-feature" --output "$out" --archive "$data" --splits "$splits"
