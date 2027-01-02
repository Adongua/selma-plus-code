#!/usr/bin/env bash
# One process on one visible GPU. Run q values sequentially.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
out="${G2_CIFAR100_MUON_OUT:-$base/tmp/g2-vitb16-cifar100-zo-muon-v1}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}/train-feature"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
export PYTHONSAFEPATH=1
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if (( $# == 0 )); then set -- status; fi
if [[ $1 == smoke || $1 == pilot || $1 == run ]]; then
    for file in "$archive" "$src/best.pt" "$src/distill.json"; do
        [[ -r $file ]] || { echo "缺少输入文件 $file" >&2; exit 1; }
    done
fi
exec python -u -m fot_transfer.g2_cifar100_muon "$@" --archive "$archive" \
    --splits "$splits" --student "$src" --output "$out" --device "${VIT21K_DEVICE:-cuda}"
