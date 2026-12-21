#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base="${VIT21K_BASE:-$HOME/home}"
case "${1:-}" in
  cifar10) out="${G2_CIFAR_OUT:-$base/tmp/hattn-b16-feature-g2-cifar10-v1}" ;;
  cifar100) out="${G2_CIFAR100_OUT:-$base/tmp/hattn-b16-feature-g2-cifar100-v1}" ;;
  tiny-imagenet) out="${G2_TINY_OUT:-$base/tmp/hattn-b16-feature-g2-tiny-imagenet-v1}" ;;
  *) echo 'expected cifar10, cifar100 or tiny-imagenet' >&2; exit 2 ;;
esac
export PYTHONPATH="$repo/s-vit:$repo/CrypTen-main/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec python -u -m fot_transfer.g2_row_probe --root "$out" "$@"
