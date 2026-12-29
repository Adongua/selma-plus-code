#!/usr/bin/env bash
# Same ImageNet student as CIFAR-10. Keep the data, splits and reports separate.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
out="${G2_CIFAR100_OUT:-$base/tmp/hattn-b16-feature-g2-cifar100-v1}"
archive="${CIFAR100_ARCHIVE:-$base/datasets/cifar-100-python.tar.gz}"
splits="${CIFAR100_SPLITS:-$base/tmp/cifar100-transfer-splits-v1.json}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
stage="${1:-prepare}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
    prepare)
        exec python -u -m fot_transfer.cifar100 --archive "$archive" --splits "$splits" ;;
    diagnose|diagnose-smoke|diagnose-status)
        exec python -u -m fot_transfer.g2_cifar100_diagnose "$stage" \
            --student "$src/train-feature" --output "$out" --archive "$archive" --splits "$splits" \
            --checkpoint "${VIT21K_CHECKPOINT:-$base/models/ViT-B_16.npz}" "$@" ;;
    multiq|multiq-smoke|multiq-status)
        exec python -u -m fot_transfer.g2_cifar100_multiq "$stage" --output "$out" "$@" ;;
    blocks|blocks-smoke|blocks-status)
        exec python -u -m fot_transfer.g2_cifar100_blocks "$stage" --output "$out" "$@" ;;
    optim|optim-smoke|optim-status)
        exec python -u -m fot_transfer.g2_cifar100_optim "$stage" --output "$out" "$@" ;;
    lr-length|lr-length-smoke|lr-length-status)
        exec python -u -m fot_transfer.g2_cifar100_length "$stage" --output "$out" "$@" ;;
    logits|logits-smoke|logits-status|logits-adam|logits-adam-smoke|logits-adam-status)
        exec python -u -m fot_transfer.g2_cifar100_logits "$stage" --output "$out" "$@" ;;
    fozo|fozo-smoke|fozo-status) ;;
    *) echo "usage: bash run_g2_cifar100.sh prepare|{fozo,diagnose,multiq,blocks,optim,lr-length,logits,logits-adam}[-smoke|-status]" >&2; exit 2 ;;
esac
exec python -u -m fot_transfer.g2_fozo "$stage" --epochs 5 --run-name fozo-random-5ep-v1 "$@" \
    --dataset cifar100 --student "$src/train-feature" --output "$out" \
    --archive "$archive" --splits "$splits"
