#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
src="${HATTN_IN_OUT:-$base/tmp/hattn-b16-imagenet-subset-36-v1}"
out="${G2_CIFAR_OUT:-$base/tmp/hattn-b16-feature-g2-cifar10-v1}"
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
module=fot_transfer.g2_cifar
case "${1:-}" in
    lora|lora-smoke|lora-status|mezo-lora|mezo-lora-smoke|mezo-lora-status) module=fot_transfer.g2_lora ;;
    sft|sft-smoke|sft-status|pt|pt-smoke|pt-status|lora-adamw|lora-adamw-smoke|lora-adamw-status|mezo-pt|mezo-pt-smoke|mezo-pt-status)
        module=fot_transfer.g2_lora ;;
    mezo|mezo-smoke|mezo-status) module=fot_transfer.g2_mezo ;;
    mezo-group|mezo-group-smoke|mezo-group-status)
        module=fot_transfer.g2_mezo_group
        set -- --reference "${G2_MEZO_REFERENCE:-$base/tmp/g2-mezo-cifar10-lr3e-5-v1/mezo-full-v1/report.json}" "$@" ;;
    exact-adam|exact-adam-smoke|exact-adam-status) module=fot_transfer.g2_cifar10_exact ;;
    fot|fot-status|fot-smoke) module=fot_transfer.g2_fot ;;
    fozo|fozo-status|fozo-smoke) module=fot_transfer.g2_fozo ;;
esac
exec python -u -m "$module" "$@" --student "$src/train-feature" --output "$out" \
    --archive "$base/datasets/cifar-10-python.tar.gz" \
    --splits "${VIT21K_SPLITS:-$base/tmp/cifar10-transfer-splits-v1.json}"
