#!/usr/bin/env bash
# Fixed public diagnostic batch. No downloads and no reuse of plaintext training caches.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
out="${G2_MPC_OUT:-$base/tmp/hattn-b16-g2-mpc-v1}"
mode=${1:-fixture}
dataset=${2:-cifar10}
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
case "$dataset" in
    cifar10)
        archive="$base/datasets/cifar-10-python.tar.gz"
        splits="${VIT21K_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}" ;;
    cifar100)
        archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
        splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}" ;;
    tiny-imagenet)
        archive="${TINY_IMAGENET_ROOT:-$base/datasets/tiny-imagenet-200}"
        if [[ -z "${TINY_IMAGENET_ROOT:-}" && ! -f "$archive/wnids.txt" && -f "$archive.zip" ]]; then
            archive="$archive.zip"
        fi
        splits="${G2_TINY_SPLITS:-$base/tmp/tiny-imagenet-transfer-splits-v1.json}" ;;
    *) echo 'expected cifar10, cifar100 or tiny-imagenet' >&2; exit 2 ;;
esac
case "$mode" in
    fixture|synthetic) device=cpu ;;
    head|full) device=cuda ;;
    *) echo 'usage: bash run_g2_mpc.sh fixture|synthetic|head|full [dataset] [--status | options]' >&2; exit 2 ;;
esac
exec python -u -m fot_transfer.g2_mpc "$mode" --dataset "$dataset" --device "$device" \
    --output "$out/$mode-$dataset" --archive "$archive" --splits "$splits" \
    --student "$src/train-feature" "$@"
